#!/usr/bin/env bash
# Replay the locked Test protocol. All model calls are local. No training or API access.
set -euo pipefail
: "${N:?choose a new output directory}" "${Z:?choose a new scratch directory}"
: "${L:?loop model archive}" "${X:?RGB validation cache}" "${R:?original training and judge archive}"
: "${DATA:?dataset root}" "${MODELS:?local encoders}" "${F:?previous complete Test archive}" "${U:?previous supervised Test archive}" "${T:?previous Test feature cache}"
export N Z L X R DATA MODELS F U T
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 FOODLENS_METEOR_TIMEOUT=420
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1 -XX:+UseSerialGC -XX:TieredStopAtLevel=1"
test ! -e "$N" && test ! -e "$Z" || { echo 'Choose new output and scratch paths.' >&2; exit 2; }
mkdir -p "$N" "$Z"
run_stage() { python -m scripts.loop_formal "$1" > "$N/$1.log" 2>&1; }
run_stage freeze
for arm in ce full; do
    run_stage "$arm"
    python -m scripts.rgb_text --split test --manifest "$F/test/rgb/caption-test.jsonl" \
        --model "$MODELS/siglip2-so400m-patch14-384-e8e48729" --features "$T/features" \
        --categories "$F/test/categories.jsonl" --sources "$N/$arm"/beam-?.jsonl \
        --out "$N/$arm/rank" > "$N/cosine-$arm.log" 2>&1
    run_stage "rank-$arm"
done
run_stage views
run_stage meal
for arm in ce full; do run_stage "judge-$arm"; done
for arm in ce ce_ranked full meal compare; do
    python -m scripts.score_loop_test "$arm" > "$N/score-$arm.log" 2>&1
done
python -m scripts.loop_test_details
for arm in ce full; do
    dir="$N/judge-$arm"
    python -m foodlens.cli judge-run --config "$R/judge/judge.json" \
        --candidates "$dir/blind/candidates.jsonl" --data-root "$DATA" \
        --out "$dir/scores.jsonl" > "$N/local-$arm.log" 2>&1
    python -m foodlens.cli judge-analyze --candidates "$dir/blind/candidates.jsonl" \
        --judge "$dir/scores.jsonl" --traditional "$dir/traditional.jsonl" \
        --out "$dir/agreement.json" > "$N/analyze-$arm.log" 2>&1
done
python -m scripts.score_loop_test judge
run_stage verify
