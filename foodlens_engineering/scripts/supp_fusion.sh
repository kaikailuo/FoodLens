#!/usr/bin/env bash
# Run from foodlens_engineering. Pass the new supplement directory, not its fusion subdirectory.
set -euo pipefail
ROOT=${1:?usage: bash scripts/supp_fusion.sh NEW_SUPPLEMENT_DIRECTORY [cpu|gpu|transfer|all]}
PHASE=${2:-all}
case "$PHASE" in cpu|gpu|transfer|all) ;; *) echo 'phase must be cpu, gpu, transfer or all' >&2; exit 2 ;; esac
BOOST=${FOODLENS_BOOST:-../../FoodLens-boost-20261223/foodlens_engineering/artifacts}
BASE=${FOODLENS_BASE:-"$BOOST/rgb-20261223"}
LOOP=${FOODLENS_LOOP:-"$BOOST/loop-20261223"}
PREVIOUS=${FOODLENS_PREVIOUS:-../../FoodLens-sync-20261222/foodlens_engineering/artifacts/all-4090-20261223-1233}
if [[ -z "${FOODLENS_NOVEL:-}" && -d "$ROOT/server-only/novel" ]]; then
    FOODLENS_NOVEL="$ROOT/server-only/novel"
fi
NOVEL=${FOODLENS_NOVEL:-/tmp/foodlens-loop-20261223/novel}
DATA=${FOODLENS_DATA:-../data}
OUT="$ROOT/fusion"
mkdir -p "$OUT"
COMMON=(--base "$BASE" --loop "$LOOP" --previous "$PREVIOUS" --out "$OUT")
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-3}
if [[ "$PHASE" = all || "$PHASE" = cpu ]]; then
  CUDA_VISIBLE_DEVICES='' python -u -m scripts.supp_fusion "${COMMON[@]}" |& tee -a "$OUT/replay.log"
  if [[ ! -f "$OUT/S3_independent.jsonl" ]]; then
    CUDA_VISIBLE_DEVICES='' python -m scripts.supp_fusion_minimal --manifest "$BASE/locked-rgb/nutrition-val.jsonl" \
      --portion "$LOOP/meal-extra" --quantity "$LOOP/quant-difference/quantities.json" --out "$OUT/S3_independent.jsonl"
  fi
  cmp "$OUT/S3_independent.jsonl" "$OUT/predictions/S3.jsonl"
  CUDA_VISIBLE_DEVICES='' python -u -m scripts.supp_fusion_heads "${COMMON[@]}" --novel "$NOVEL" |& tee -a "$OUT/heads.log"
  CUDA_VISIBLE_DEVICES="" python -u -m scripts.supp_fusion_views "${COMMON[@]}" --novel "$NOVEL" |& tee -a "$OUT/view_swap.log"
fi
if [[ "$PHASE" = all || "$PHASE" = gpu ]]; then
  python -u -m scripts.supp_fusion_match "${COMMON[@]}" --novel "$NOVEL" --data "$DATA" --device cuda |& tee -a "$OUT/encoder_match.log"
fi

if [[ "$PHASE" = transfer || ( "$PHASE" = all && -f "$ROOT/transfer/T4/3407/summary.json" ) ]]; then
  CUDA_VISIBLE_DEVICES='' python -u -m scripts.supp_fusion_transfer "${COMMON[@]}" |& tee -a "$OUT/transfer_vote.log"
fi

CUDA_VISIBLE_DEVICES="" python -m scripts.supp_fusion_index "$OUT"
