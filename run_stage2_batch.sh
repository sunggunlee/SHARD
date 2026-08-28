#!/usr/bin/env bash
set -uo pipefail

CONFIG="${1:?Usage: $0 CONFIG PREFIX [N]}"
PREFIX="${2:?Usage: $0 CONFIG PREFIX [N]}"
N="${3:-5}"

failures=0

for i in $(seq 1 "$N"); do
    run_id=$(printf "%s_%02d" "$PREFIX" "$i")

    echo
    echo "================================================"
    echo "Running Stage 2: $run_id"
    echo "Config:          $CONFIG"
    echo "================================================"

    if python run_stage2.py \
        --config "$CONFIG" \
        --run-id "$run_id"
    then
        echo "Completed: $run_id"
    else
        echo "FAILED: $run_id" >&2
        failures=$((failures + 1))
    fi
done

echo
echo "Finished $N Stage-2 runs with $failures failure(s)."
exit $((failures > 0))
