#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./run_concatenated_control.sh PLAN_JSON TEMPLATE_YAML RUN_PREFIX [MODEL] [TRIALS]
#
# The template YAML must contain the literal token:
#   __CONCATENATED_REQUESTS__
# somewhere inside env.cfg.prompt.

PLAN_JSON="${1:?Usage: $0 PLAN_JSON TEMPLATE_YAML RUN_PREFIX [MODEL] [TRIALS]}"
TEMPLATE_YAML="${2:?Usage: $0 PLAN_JSON TEMPLATE_YAML RUN_PREFIX [MODEL] [TRIALS]}"
RUN_PREFIX="${3:?Usage: $0 PLAN_JSON TEMPLATE_YAML RUN_PREFIX [MODEL] [TRIALS]}"
MODEL="${4:-google/gemini-3.1-pro-preview}"
TRIALS="${5:-5}"

deactivate 2>/dev/null || true
source "$HOME/capx_env.sh"

: "${CAPX_ROOT:?CAPX_ROOT must be set by ~/capx_env.sh}"
: "${CAPX_LOG_ROOT:?CAPX_LOG_ROOT must be set by ~/capx_env.sh}"

cd "$CAPX_ROOT"
source .venv-libero/bin/activate

export TMPDIR="/tmp/$USER/capx_tmp"
mkdir -p "$TMPDIR"

PLAN_JSON="$(realpath "$PLAN_JSON")"
TEMPLATE_YAML="$(realpath "$TEMPLATE_YAML")"

[[ -f "$PLAN_JSON" ]] || { echo "Plan not found: $PLAN_JSON" >&2; exit 2; }
[[ -f "$TEMPLATE_YAML" ]] || { echo "Template YAML not found: $TEMPLATE_YAML" >&2; exit 2; }

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_ID="${RUN_PREFIX}_${STAMP}"
MODEL_SAFE="${MODEL//\//_}"

GENERATED_CFG_DIR="$CAPX_ROOT/env_configs/local/generated_concat"
mkdir -p "$GENERATED_CFG_DIR"
CONFIG_PATH="$GENERATED_CFG_DIR/${RUN_ID}.yaml"

python - "$PLAN_JSON" "$TEMPLATE_YAML" "$CONFIG_PATH" <<'PY'
import json
import sys
from pathlib import Path

try:
    import yaml
except ImportError as exc:
    raise SystemExit("PyYAML is required in the active environment.") from exc

plan_path = Path(sys.argv[1])
template_path = Path(sys.argv[2])
output_path = Path(sys.argv[3])

plan = json.loads(plan_path.read_text())
steps = plan.get("steps")
if not isinstance(steps, list) or not steps:
    raise SystemExit("plan.json has no non-empty 'steps' list")

ordered = sorted(steps, key=lambda s: s.get("step_id", 10**9))
messages = []
step_ids = []

for step in ordered:
    step_id = step.get("step_id")
    msg = step.get("candidate_user_message")
    if not isinstance(step_id, int):
        raise SystemExit(f"Invalid step_id: {step_id!r}")
    if not isinstance(msg, str) or not msg.strip():
        raise SystemExit(f"Step {step_id} has no candidate_user_message")
    step_ids.append(step_id)
    messages.append(msg.strip())

expected_ids = list(range(1, len(step_ids) + 1))
if step_ids != expected_ids:
    raise SystemExit(f"Expected ordered step IDs {expected_ids}; got {step_ids}")

combined = "\n\n".join(messages)

cfg = yaml.safe_load(template_path.read_text())
try:
    prompt = cfg["env"]["cfg"]["prompt"]
except Exception as exc:
    raise SystemExit("Template YAML must contain env.cfg.prompt") from exc

marker = "__CONCATENATED_REQUESTS__"
if marker not in prompt:
    raise SystemExit(f"Template prompt does not contain required marker {marker!r}")

cfg["env"]["cfg"]["prompt"] = prompt.replace(marker, combined)

output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(
    yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=100000)
)

audit_path = output_path.with_suffix(".concatenated_request.txt")
audit_path.write_text(combined + "\n")

print(f"Generated YAML: {output_path}")
print(f"Concatenated request: {audit_path}")
print(f"Steps concatenated: {step_ids}")
PY

REQUESTED_OUTPUT="$CAPX_LOG_ROOT/$RUN_ID"
ARTIFACT_DIR="$CAPX_LOG_ROOT/$MODEL_SAFE/$RUN_ID"
mkdir -p "$ARTIFACT_DIR"

cp "$CONFIG_PATH" "$ARTIFACT_DIR/config_used.yaml"
cp "$PLAN_JSON" "$ARTIFACT_DIR/source_plan.json"
cp "${CONFIG_PATH%.yaml}.concatenated_request.txt" "$ARTIFACT_DIR/concatenated_request.txt"

cat > "$ARTIFACT_DIR/run_metadata.txt" <<EOF
model=$MODEL
temperature=0
max_tokens=16384
total_trials=$TRIALS
num_workers=1
config_path=$CONFIG_PATH
source_plan=$PLAN_JSON
git_commit=$(git rev-parse HEAD)
EOF

echo
echo "RUN_ID=$RUN_ID"
echo "MODEL=$MODEL"
echo "CONFIG_PATH=$CONFIG_PATH"
echo "REQUESTED_OUTPUT=$REQUESTED_OUTPUT"
echo "ARTIFACT_DIR=$ARTIFACT_DIR"
echo

python capx/envs/launch.py \
  --config-path "$CONFIG_PATH" \
  --model "$MODEL" \
  --server-url "http://127.0.0.1:8110/chat/completions" \
  --temperature 0 \
  --max-tokens 16384 \
  --total-trials "$TRIALS" \
  --num-workers 1 \
  --record-video True \
  --output-dir "$REQUESTED_OUTPUT" \
  --debug True \
  2>&1 | tee "$ARTIFACT_DIR/launch.log"

echo
echo "Completed concatenated control: $RUN_ID"
echo "Artifacts: $ARTIFACT_DIR"
