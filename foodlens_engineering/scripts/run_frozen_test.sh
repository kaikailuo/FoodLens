#!/usr/bin/env bash
# Replay the selected system in a fresh directory from foodlens_engineering/.
set -euo pipefail
if (( $# != 8 )); then
    echo 'Usage: bash scripts/run_frozen_test.sh DATA MODELS VALIDATION PREVIOUS CAPTION_RGB MEAL_RGB NEW_RUN NEW_SCRATCH' >&2
    exit 2
fi
data=$(realpath "$1")
models=$(realpath "$2")
validation=$(realpath "$3")
previous=$(realpath "$4")
caption_manifest=$(realpath "$5")
meal_manifest=$(realpath "$6")
out=$(realpath -m "$7")
scratch=$(realpath -m "$8")
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 FOODLENS_METEOR_TIMEOUT=420
# The frozen test uses the local judge. Fail before running any models if that changed.
python -c 'import json, sys
if json.load(open(sys.argv[1]))["backend"] != "local":
    raise ValueError("expected the local Judge")' "$previous/judge/judge.json"
test ! -e "$out" && test ! -e "$scratch" || { echo "Choose fresh directories" >&2; exit 1; }
mkdir "$scratch"
python -m scripts.frozen_test freeze --validation "$validation" --previous "$previous" \
    --data "$data" --models "$models" --caption-manifest "$caption_manifest" \
    --meal-manifest "$meal_manifest" --out "$out"
judge="$out/judge"
python -m foodlens.cli judge-lock --manifest "$out/rgb/caption-test.jsonl" --count 60 --seed 42 \
    --out "$judge/locked.jsonl"
# Run sequentially to allow replay with less available VRAM.
common=(--out "$out" --scratch "$scratch")
python -m scripts.frozen_test visual "${common[@]}"
python -m scripts.frozen_inference caption "${common[@]}"
python -m scripts.rgb_text --split test --manifest "$out/rgb/caption-test.jsonl" \
    --model "$models/siglip2-so400m-patch14-384-e8e48729" --features "$scratch/features" \
    --categories "$out/categories.jsonl" --sources "$out/beam"/beam-{0,1,2,3,4}.jsonl \
    --out "$out/caption"
python -m scripts.frozen_score caption --out "$out"
for stage in features large; do
    python -m scripts.frozen_inference "$stage" "${common[@]}"
done
for stage in hybrid CD EF; do
    python -m scripts.frozen_test "$stage" --out "$out"
done
python -m scripts.frozen_inference nutrition "${common[@]}"
python -m scripts.frozen_score nutrition --out "$out"
python -m foodlens.cli judge-run --config "$previous/judge/judge.json" \
    --candidates "$judge/blind/candidates.jsonl" --data-root "$data" --out "$judge/scores.jsonl"
python -m foodlens.cli judge-analyze --candidates "$judge/blind/candidates.jsonl" \
    --judge "$judge/scores.jsonl" --traditional "$judge/traditional.jsonl" --out "$judge/agreement.json"
python -m scripts.frozen_test verify --out "$out"
