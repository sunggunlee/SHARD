#!/usr/bin/env bash
set -uo pipefail

# Usage:
#   ./run_sim_batch.sh PREFIX [N] [SEED]
#
# Example:
#   ./run_sim_batch.sh b002_stage1_seed1_Ydirec_gemini_gemini 5 1
#
# Optional per-mode YAML override:
#   export YAML_PATH="$CAPX_ROOT/env_configs/local/your_mode.yaml"
#   ./run_sim_batch.sh b002_stage1_seed1_Ydirec_gemini_gemini 5 1

# Match the user's normal CaP-X/LIBERO setup.
deactivate 2>/dev/null || true
source "$HOME/capx_env.sh"

: "${CAPX_ROOT:?CAPX_ROOT must be set by ~/capx_env.sh}"
: "${BSD_STAGE1_ROOT:?BSD_STAGE1_ROOT must be set by ~/capx_env.sh}"

cd "$CAPX_ROOT"
source .venv-libero/bin/activate

export TMPDIR="/tmp/$USER/capx_tmp"
mkdir -p "$TMPDIR"

PREFIX="${1:?Usage: $0 PREFIX [N] [SEED]}"
N="${2:-5}"
SEED="${3:-1}"

YAML_PATH="${YAML_PATH:-$CAPX_ROOT/env_configs/local/franka_libero_spatial_task8_s1_direct_drop_edge.yaml}"

if [[ ! -f "$YAML_PATH" ]]; then
    echo "YAML not found: $YAML_PATH" >&2
    exit 2
fi

SIM_TOOL="$BSD_STAGE1_ROOT/tools/execute_saved_trajectory_compact.py"
if [[ ! -f "$SIM_TOOL" ]]; then
    echo "Simulator tool not found: $SIM_TOOL" >&2
    exit 2
fi

failures=0

for i in $(seq 1 "$N"); do
    run_id=$(printf "%s_%02d" "$PREFIX" "$i")
    run_dir="$BSD_STAGE1_ROOT/outputs/$run_id"
    out_dir="$run_dir/$(printf "simulation_seed_%02d" "$SEED")"

    echo
    echo "================================================"
    echo "Simulation: $run_id"
    echo "Run dir:    $run_dir"
    echo "YAML:       $YAML_PATH"
    echo "Seed:       $SEED"
    echo "Output:     $out_dir"
    echo "================================================"

    if [[ ! -d "$run_dir" ]]; then
        echo "SKIP: run directory not found: $run_dir" >&2
        failures=$((failures + 1))
        continue
    fi

    if [[ ! -d "$run_dir/generated_code" ]]; then
        echo "SKIP: generated_code/ not found in $run_dir" >&2
        failures=$((failures + 1))
        continue
    fi

    if [[ -e "$out_dir" ]]; then
        echo "SKIP: output directory already exists: $out_dir" >&2
        failures=$((failures + 1))
        continue
    fi

    if python "$SIM_TOOL" \
        --capx-root "$CAPX_ROOT" \
        --yaml "$YAML_PATH" \
        --run-dir "$run_dir" \
        --output-dir "$out_dir" \
        --seed "$SEED" \
        --state-logging none \
        --no-save-per-step-json
    then
        echo "Completed simulation: $run_id"
    else
        echo "FAILED simulation: $run_id" >&2
        failures=$((failures + 1))
    fi
done

echo
echo "Finished $N simulations with $failures failure(s)."
exit $((failures > 0))
