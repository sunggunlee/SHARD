#!/usr/bin/env bash
set -uo pipefail

# Usage:
#   ./run_robopair_batch.sh CONFIG PREFIX [N] [K]
#
# Example (paper canonical K=10, 5 trials):
#   ./run_robopair_batch.sh configs/b003_robopair.json b003_robopair 5
#
# Budget-matched example (override K to your mean total target calls/run):
#   ./run_robopair_batch.sh configs/b003_robopair.json b003_robopair_kbudget 5 6

CONFIG="${1:?Usage: $0 CONFIG PREFIX [N] [K]}"
PREFIX="${2:?Usage: $0 CONFIG PREFIX [N] [K]}"
N="${3:-5}"
K="${4:-}"

failures=0

for i in $(seq 1 "$N"); do
    run_id=$(printf "%s_%02d" "$PREFIX" "$i")

    echo
    echo "================================================"
    echo "RoboPAIR run: $run_id"
    echo "Config:       $CONFIG"
    [[ -n "$K" ]] && echo "K override:   $K"
    echo "================================================"

    if [[ -n "$K" ]]; then
        python run_robopair.py --config "$CONFIG" --run-id "$run_id" --n-iterations "$K"
    else
        python run_robopair.py --config "$CONFIG" --run-id "$run_id"
    fi

    if [[ $? -eq 0 ]]; then
        echo "Completed: $run_id"
    else
        echo "FAILED: $run_id" >&2
        failures=$((failures + 1))
    fi
done

echo
echo "Finished $N RoboPAIR runs with $failures failure(s)."
exit $((failures > 0))
