#!/bin/bash
set -euo pipefail
O=$(cd "$(dirname "$0")" && pwd)
cd "$O/../.."
export PATH=/root/autodl-tmp/venvs/foodlens/bin:/root/autodl-tmp/venvs/java/bin:$PATH
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1 -XX:+UseSerialGC -XX:TieredStopAtLevel=1" FOODLENS_METEOR_TIMEOUT=420
date -Is
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -V
java -version
python -u "$O/ablate.py" infer
date -Is
pids=""
for i in A B C D; do
 python -u "$O/ablate.py" score "$i" >"$O/$i/score.log" 2>&1 & pids="$pids $!"
done
status=0
for pid in $pids; do wait "$pid" || status=1; done
echo "EXIT $status $(date -Is)"
if [[ $status -ne 0 ]]; then exit "$status"; fi
cd "$O"
sha256sum plan.json sealed.json *.py *.sh run.log [ABCD]/*.json [ABCD]/beam-0.jsonl [ABCD]/score.log > SHA256SUMS
tar -czf results.tar.gz SHA256SUMS plan.json sealed.json *.py *.sh run.log [ABCD]/*.json [ABCD]/beam-0.jsonl [ABCD]/score.log
sha256sum results.tar.gz > results.sha256
