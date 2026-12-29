#!/usr/bin/env bash
# Additional low-LR experiment, never overwrite or replace the six main arms.
set -euo pipefail
R=${1:?new experiment root required}
test ! -e "$R/transfer/T6"
bash scripts/supp_train.sh "$R/extra" --config configs/supp_slow.json "${@:2}"
for seed in 42 2027 3407; do
    cmp "$R/extra/transfer/common_$seed.json" "$R/transfer/common_$seed.json"
    cmp "$R/extra/transfer/T6/$seed/initial.json" "$R/transfer/T4/$seed/initial.json"
done
mv "$R/extra/transfer/T6" "$R/transfer/T6"
