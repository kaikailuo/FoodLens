#!/usr/bin/env bash
# Rebuild the two validation candidates in a new directory. Start in foodlens_engineering.
set -euo pipefail
if (( $# != 4 )); then
    echo "Usage: bash scripts/run_rgb_validation.sh DATA MODELS PREVIOUS_4090_RUN NEW_OUTPUT" >&2
    exit 2
fi
data=$(realpath "$1")
models=$(realpath "$2")
previous=$(realpath "$3")
out=$(realpath -m "$4")
clip="$models/clip-vit-base-patch32"
dino="$models/dinov2-large-47b73eef"
siglip="$models/siglip2-so400m-patch14-384-e8e48729"
sources=("$previous"/nutrition/{C,D,E,F}.jsonl "$previous/visual/hybrid/best_validation_predictions.jsonl")
for path in "${sources[@]}" "$clip/pytorch_model.bin" "$siglip/model.safetensors" "$dino/model.safetensors"; do
    test -s "$path" || { echo "Missing $path" >&2; exit 1; }
done
mkdir "$out"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export FOODLENS_METEOR_TIMEOUT=420
rgb="$out/rgb"
common=(--data "$data" --rgb "$rgb")
python -m scripts.rgb_features "${common[@]}" --prepare
for kind in clip dinov2 siglip2; do
    case "$kind" in
        clip) model=$clip; batch=96 ;;
        dinov2) model=$dino; batch=24 ;;
        siglip2) model=$siglip; batch=24 ;;
    esac
    python -m scripts.rgb_features "${common[@]}" --kind "$kind" --model "$model" --batch "$batch" --out "$out/features"
done
# Retain the actual batch sizes of the spatial ablation. BF16 embeddings can vary with batch shape.
for kind in dinov2 siglip2; do
    if [[ "$kind" == dinov2 ]]; then model=$dino; batch=32; else model=$siglip; batch=40; fi
    python -m scripts.rgb_features "${common[@]}" --kind "$kind" --model "$model" --batch "$batch" \
        --out "$out/grid" --caption-grid --task caption
    python -m scripts.rgb_features "${common[@]}" --kind "$kind" --model "$model" --batch 24 \
        --out "$out/large" --grid-side 8 --task nutrition
done
python -m scripts.rgb_probe "${common[@]}" --features "$out/features" --encoders clip dinov2 siglip2 \
    --siglip-text "$siglip" --out "$out/probe"
python -m foodlens.cli build-df --manifest "$data/caption_manifest.jsonl" --out "$out/df.json"
vit=("${common[@]}" --features "$out/features" --grid "$out/grid")
for id in decoder dual; do
    python -m scripts.vit_caption train "${vit[@]}" --config "configs/rgb/$id.json" --out "$out/$id"
    python -m scripts.vit_scst scst "${vit[@]}" --checkpoint "$out/$id/epoch-18.pt" \
        --df "$out/df.json" --out "$out/$id-scst"
done
python -m scripts.vit_caption predict --rgb "$rgb" --features "$out/features" --grid "$out/grid" \
    --checkpoint "$out/decoder-scst/final.pt" --also "$out/dual-scst/final.pt" --beams 5 \
    --categories "$out/probe/categories.jsonl" --out "$out/beam"
python -m scripts.rgb_text --manifest "$rgb/caption-val.jsonl" --features "$out/features" --model "$siglip" \
    --categories "$out/probe/categories.jsonl" --sources "$out/beam"/beam-{0,1,2,3,4}.jsonl --out "$out/rank"
for variant in features large; do
    encoders=(dinov2 siglip2)
    opts=()
    if [[ "$variant" == features ]]; then encoders=(clip dinov2 siglip2); else opts=(--host-features); fi
    nut=("${common[@]}" --features "$out/$variant" --encoders "${encoders[@]}" --sources "${sources[@]}")
    python -m scripts.rgb_nutrition "${nut[@]}" --out "$out/$variant-kernel"
    python -m scripts.rgb_portions "${nut[@]}" "${opts[@]}" --kernel "$out/$variant-kernel" --out "$out/$variant-head"
done
python -m scripts.rgb_multiscale --manifest "$rgb/nutrition-val.jsonl" --models "$out/features-head" "$out/large-head" \
    --sources "${sources[@]}" --out "$out/meals"
python -m foodlens.cli evaluate-caption --manifest "$data/caption_manifest.jsonl" --split val \
    --predictions "$out/rank/similarity.jsonl" --out "$out/caption.json"
python -m foodlens.cli evaluate --annotations "$data/annotations/val.jsonl" --predictions "$out/meals/inclusive.jsonl" \
    --text-metrics BLEU-4 METEOR ROUGE-L CIDEr-D --out "$out/nutrition.json"
