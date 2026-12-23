#!/usr/bin/env bash
# Replay the selected validation experiments from their stored training inputs. Never runs Test or calls an API.
set -euo pipefail
: "${DATA:?dataset root}" "${MODELS:?local models}" "${R:?paired and multimodal baseline}" "${X:?previous RGB run}" "${L:?fresh output}" "${S:?new scratch directory}"
[[ ! -e $L && ! -e $S ]] || { echo "Choose fresh output and scratch directories" >&2; exit 1; }
mkdir -p "$S" "$L/lock" "$L/contrasts"
# Accept either the original experiment archive or a fresh output of run_rgb_validation.sh.
# Build links only inside our new scratch directory.
archive=$(realpath "$X")
df="$R/paired/df.json"
if [[ ! -f "$X/vit-dual/epoch-18.pt" && -f "$X/dual/epoch-18.pt" ]]; then
  X="$S/base"
  df="$archive/df.json"
  mkdir -p "$X/cap-text" "$X/cap-mix-rl" "$X/nut-multi"
  for item in features grid large; do ln -s "$archive/$item" "$X/$item"; done
  ln -s "$archive/rgb" "$X/locked-rgb"
  ln -s "$archive/dual" "$X/vit-dual"
  ln -s "$archive/decoder-scst" "$X/continue-scst"
  ln -s "$archive/probe" "$X/cap-text/probe"
  ln -s "$archive/features-head" "$X/nut-neural"
  ln -s "$archive/large-head" "$X/nut-large"
  ln -s "$archive/meals/protocol.json" "$X/nut-multi/protocol.json"
  ln -s "$archive/meals/inclusive.jsonl" "$X/nut-multi/inclusive.jsonl"
  ln -s "$archive/nutrition.json" "$X/nut-multi/inclusive.json"
  ln -s "$archive/caption.json" "$X/cap-mix-rl/similarity.json"
fi
for file in "$X/vit-dual/epoch-18.pt" "$X/continue-scst/final.pt" "$df" "$DATA/annotations/val.jsonl"; do
  [[ -s $file ]] || { echo "Missing input $file" >&2; exit 1; }
done
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 FOODLENS_METEOR_TIMEOUT=420 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1 -XX:+UseSerialGC -XX:TieredStopAtLevel=1"
rgb="$X/locked-rgb"
catfile="$X/cap-text/probe/categories.jsonl"
cap=(--rgb "$rgb" --features "$X/features" --grid "$X/grid")
siglip="$MODELS/siglip2-so400m-patch14-384-e8e48729"
score_caption() {
  python -m foodlens.cli evaluate-caption --manifest "$DATA/caption_manifest.jsonl" --split val --predictions "$1" --out "$2" > "$2.log" 2>&1
}
score_meals() {
  local file
  for file in "$1"/*.jsonl; do
    python -m foodlens.cli evaluate --annotations "$DATA/annotations/val.jsonl" --predictions "$file" --out "${file%.jsonl}.json" --text-metrics BLEU-4 METEOR ROUGE-L CIDEr-D > "$file.log" 2>&1
  done
}
delta() {
  python -m scripts.rgb_compare --baseline "$1" --candidate "$2" --out "$L/contrasts/$3.json"
}
rank_outputs() {
  local dir=$1
  python -m scripts.rgb_text --manifest "$rgb/caption-val.jsonl" --model "$siglip" --features "$X/features" --categories "$catfile" --sources "$dir"/beam-?.jsonl --out "$dir/rank"
  score_caption "$dir/beam-0.jsonl" "$dir/top.json"
  score_caption "$dir/rank/similarity.jsonl" "$dir/rank.json"
}
if [[ -s "$R/judge/sample/locked.jsonl" ]]; then
  cp "$R/judge/sample/locked.jsonl" "$R/judge/sample/locked.jsonl.lock.json" "$L/lock/"
else
  python - "$rgb/caption-val.jsonl" "$L/lock/locked.jsonl" <<'PYLOCK'
from foodlens.judge import lock_samples
import sys
lock_samples(sys.argv[1],sys.argv[2])
PYLOCK
fi
if [[ $df == "$archive/df.json" ]]; then
  python -m scripts.vit_caption predict "${cap[@]}" --checkpoint "$X/vit-dual/epoch-18.pt" --categories "$catfile" --out "$X/cap-dual" --beams 5
  score_caption "$X/cap-dual/beam-0.jsonl" "$X/cap-dual/beam-0.json"
fi
python -m scripts.vit_caption train --data "$DATA" "${cap[@]}" --config configs/loop/regularized.json --out "$L/regularized"
for prefix in '' reg-; do
  ck="$X/vit-dual/epoch-18.pt"
  label=decoded
  if [[ -n $prefix ]]; then ck="$L/regularized/epoch-24.pt"; label=reg-dec; fi
  for mode in ce scst; do
    d="$L/${prefix}paired-$mode"
    python -m scripts.vit_scst "$mode" --data "$DATA" "${cap[@]}" --checkpoint "$ck" --df "$df" --out "$d" --config configs/loop/paired.json
    python -m scripts.vit_caption predict "${cap[@]}" --checkpoint "$d/final.pt" --categories "$catfile" --out "$L/$label-$mode" --beams 5
    rank_outputs "$L/$label-$mode"
  done
done
# Image-only ablation. Use the existing empty-label token for every input.
python - "$rgb/caption-val.jsonl" "$L/no-hint.jsonl" <<'PY'
import sys
from foodlens.runtime import write_jsonl
from foodlens.data import read_jsonl
rows=read_jsonl(sys.argv[1])
if not all(set(r)=={"id","image"} for r in rows):raise ValueError("unexpected fields")
write_jsonl(sys.argv[2],(dict(id=r["id"],categories=[""],confidence=[0.]) for r in rows))
PY
for mode in ce scst; do
  d="$L/without-hint-$mode"
  python -m scripts.vit_caption predict "${cap[@]}" --categories "$L/no-hint.jsonl" --out "$d" --beams 5 --checkpoint "$L/paired-$mode/final.pt"
  score_caption "$d/beam-0.jsonl" "$d/top.json"
  delta "$d/top.json" "$L/decoded-$mode/top.json" "hint_$mode"
done
ce="$L/length-reg-paired-ce-1.0"
python -m scripts.loop_decode "${cap[@]}" --categories "$catfile" --out "$ce" --beams 8 --penalty 1.0 --checkpoint "$L/reg-paired-ce/final.pt"
python -m scripts.loop_decode "${cap[@]}" --categories "$catfile" --out "$L/mix-new" --beams 10 --penalty .85 --checkpoint "$L/paired-scst/final.pt" --also "$L/reg-paired-scst/final.pt" "$X/continue-scst/final.pt"
for d in "$ce" "$L/mix-new"; do rank_outputs "$d"; done
python -m scripts.loop_consensus --base "$X" --out "$L/phrases" --bundles "$ce" "$L/mix-new"
for d in "$L/phrases/"*; do
  for variant in language light balanced; do score_caption "$d/$variant.jsonl" "$d/$variant.json"; done
done
delta "$X/cap-dual/beam-0.json" "$ce/top.json" single
delta "$X/cap-dual/beam-0.json" "$L/phrases/length-reg-paired-ce-1.0/balanced.json" ce_ranked
delta "$L/decoded-ce/top.json" "$L/decoded-scst/top.json" paired
delta "$L/reg-dec-ce/top.json" "$L/reg-dec-scst/top.json" replicated
delta "$X/cap-mix-rl/similarity.json" "$L/phrases/mix-new/balanced.json" combined
delta "$L/mix-new/rank.json" "$L/phrases/mix-new/balanced.json" language_add
for kind in siglip2 dinov2; do
  model=$siglip
  if [[ $kind == dinov2 ]]; then model="$MODELS/dinov2-large-47b73eef"; fi
  python -m scripts.loop_views --kind "$kind" --model "$model" --data "$DATA" --rgb "$rgb" --out "$S/novel"
done
meal=(--data "$DATA" --rgb "$rgb" --features "$X/large")
python -m scripts.loop_meal "${meal[@]}" --config configs/loop/meal.json --out "$L/meal-original"
python -m scripts.loop_meal "${meal[@]}" "$S/novel" --config configs/loop/meal.json --out "$L/meal-extra"
python -m scripts.loop_records --manifest "$rgb/nutrition-val.jsonl" --sources "$R"/nutrition/{C,D,E,F}.jsonl "$R/visual/hybrid/best_validation_predictions.jsonl" --models "$X/nut-neural" "$X/nut-large" "$L/meal-original" "$L/meal-extra" --config configs/loop/records.json --out "$L/recipes"
score_meals "$L/recipes"
python -m scripts.loop_quantity "${meal[@]}" --config configs/loop/quantity.json --out "$L/quant-direct"
python -m scripts.loop_quantity "${meal[@]}" --config configs/loop/quantity-control.json --out "$L/quant-control" --differences
python -m scripts.loop_quantity "${meal[@]}" --config configs/loop/quantity.json --out "$L/quant-difference" --differences
python -m scripts.loop_ingredients "${meal[@]}" --config configs/loop/ingredient.json --out "$L/ing-standard"
python -m scripts.loop_ingredients "${meal[@]}" --config configs/loop/ingredient.json --out "$L/ing-local" --local
python -m scripts.loop_integrate --base "$X" --previous "$R" --new "$L" --config configs/loop/integration.json --out "$L/recipes2"
score_meals "$L/recipes2"
python -m scripts.rgb_compare --baseline "$X/nut-multi/inclusive.json" --candidate "$L/recipes2/base_recall.json" --out "$L/contrasts/meal.json" --annotations "$DATA/annotations/val.jsonl" --predictions "$X/nut-multi/inclusive.jsonl" "$L/recipes2/base_recall.jsonl"
python -m scripts.loop_evidence --root "$L" --base "$X" --annotations "$DATA/annotations/val.jsonl" --out "$L/evidence"
locked="$L/lock/locked.jsonl"
python -m scripts.rgb_judge --locked "$locked" --out "$L/judge-pair" --pairs "$L/decoded-ce/beam-0.jsonl" "$L/decoded-ce/top.json" --pairs "$L/decoded-scst/beam-0.jsonl" "$L/decoded-scst/top.json"
python -m scripts.loop_negative --locked "$locked" --predictions "$L/phrases/mix-new/balanced.jsonl" --out "$L/judge-negative"
python -m scripts.loop_detail prepare --root "$L" --locked "$locked"
if [[ ${LOCAL_JUDGE:-0} == 1 ]]; then
  for run in pair negative detail; do
    dir="$L/judge-$run"
    python -m foodlens.cli judge-run --config "$R/judge/judge.json" --candidates "$dir/blind/candidates.jsonl" --data-root "$DATA" --out "$dir/scores.jsonl"
  done
  prior_judge=()
  if [[ -s "$X/judge-final/scores.jsonl.protocol.json" ]]; then prior_judge=(--base "$X"); fi
  python -m scripts.loop_judge_summary --root "$L" "${prior_judge[@]}" --out "$L/evidence/local-judge.json"
  python -m scripts.loop_detail evaluate --root "$L"
fi
