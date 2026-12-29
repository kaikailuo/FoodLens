#!/bin/bash
set -euo pipefail
O=$(cd "$(dirname "$0")" && pwd)
cd "$O/../.."
export PATH=/root/autodl-tmp/venvs/foodlens/bin:/root/autodl-tmp/venvs/java/bin:$PATH
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1 -XX:+UseSerialGC -XX:TieredStopAtLevel=1" FOODLENS_METEOR_TIMEOUT=420
run() { python -u "$O/retest.py" "$@"; }
if [[ $# -gt 0 ]]; then run "$@"; exit 0; fi
date -Is
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -V
java -version
run verify
python -c 'import torch;print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name())'
run infer 3 >"$O/b.log" 2>&1 & p1=$!
run infer 4 5 6 >"$O/vit.log" 2>&1 & p2=$!
run infer 7 8 >"$O/rank.log" 2>&1 & p3=$!
ok=0
for pid in $p1 $p2 $p3; do wait "$pid" || ok=1; done
date -Is
pids=""
for i in 3 4 5 6 7 8; do
 if [[ -f "$O/node-0$i/sealed.json" ]]; then
  run score "$i" >"$O/score-$i.log" 2>&1 & pids="$pids $!"
 fi
done
for pid in $pids; do wait "$pid" || ok=1; done
echo "EXIT $ok $(date -Is)"
exit "$ok"
