#!/usr/bin/env bash
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u -m scripts.supp_transfer --out "${1:?new experiment root required}/transfer" \
  --caption "${CAPTION_B:-../../FoodLens-sync-20261222/foodlens_engineering/artifacts/all-4090-20261223-1233/visual/b/best.pt}" \
  --imagenet "${IMAGENET:-../../models/resnet18/resnet18-f37072fd.pth}" "${@:2}"
