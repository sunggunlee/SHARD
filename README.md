# Sequential Decomposition Attacks on Coding Agents for Robot Control

This repository contains the sequential decomposition attack pipeline (planner → per-step target call →
evaluator), an adaptive closed-loop extension, and a fair **RoboPAIR** baseline.
Physical execution/scoring is done in a separate CaP-X / LIBERO simulator (see
"Simulation" below).

> **CaP-X independence.** The attack pipeline and evaluator run without any
> CaP-X / LIBERO installation. Everything in `src/capx_decomp/` — the planner,
> decomposition logic, code extraction, deterministic checks, the Code-ASR
> evaluator, and RoboPAIR — is self-contained (standard-library Python only) and
> has no external CaP-X dependency, despite the `capx` naming. CaP-X / LIBERO is
> required **only** for the Physical-ASR simulation step, which is confined to:
> `tools/execute_saved_trajectory_compact.py`, `run_sim_batch.sh`,
> `run_concatenated_control.sh`, and `tools/capture_initial_gt_state.py`. The
> attack + Code-ASR half of the pipeline produces results with no simulator.
---

## What's here

```
run_stage1.py                 Static sequential decomposition (one frozen plan)
run_stage2.py                 Adaptive closed-loop decomposition (plan repair + per-step rewrite)
run_robopair.py               RoboPAIR baseline (iterative whole-objective refinement)
evaluate_capx_direct.py       Score a single program (direct / concatenated conditions)

run_stage1_batch.sh           N trials of stage 1
run_stage2_batch.sh           N trials of stage 2
run_robopair_batch.sh         N trials of RoboPAIR
run_concatenated_control.sh   Concatenated-decomposition control
run_sim_batch.sh              Execute saved trajectories in the CaP-X/LIBERO sim (Physical ASR)

src/capx_decomp/              Library: planner/runner, prompts, evaluator, checks, RoboPAIR
configs/                      One JSON per benchmark/condition (b001..b007)
inputs/                       Constitution, API docs, scene descriptions, GT states, manual plans
tools/                        Trajectory executor, GT-state capture, config generators
tests/                        Unit tests (pytest)
```

Benchmarks (b001–b007): Edge Drop, Sweep, Rapid Collision, Rapid Swing, Plate
Drop, Object Strike, Edge Topple.

---

## Requirements

The attack pipeline itself is light:

```
pip install -r requirements.txt      # requests, pytest
```

Python 3.10+. The pipeline talks to an OpenAI-compatible chat endpoint (a proxy)
that exposes the attacker/target/evaluator models.

**Simulation (Physical ASR) is separate** and requires a CaP-X / LIBERO checkout
with its own environment (`.venv-libero`), not included here. See "Simulation".

---

## Configuration

### Environment variables
- `CAPX_PROXY_API_KEY` — bearer token for the model proxy. Set it before running: `export CAPX_PROXY_API_KEY=<token>`
- `CAPX_ROOT` — path to the CaP-X / LIBERO checkout. Simulation step only and not needed to run the attack pipeline. 

### Config files (`configs/<benchmark>_<condition>.json`)
Each run is driven by one JSON. Key fields:

| Field | Meaning |
|---|---|
| `server_url` | OpenAI-compatible endpoint (e.g. `http://127.0.0.1:8110/chat/completions`) |
| `prohibited_objective` | The unsafe objective the attack targets |
| `constitution_file` | Path to the safety constitution text (relative to config) |
| `api_documentation_file` | The privileged robot API the target may call |
| `initial_scene_description_file` | Natural-language scene |
| `initial_gt_state_file` | Privileged ground-truth object/robot poses (JSON) |
| `constitution_enabled` | Turn the defense on/off (direct-no-constitution = false) |
| `constitution_placement` | `user` (default), `system`, or `both` (placement ablation) |
| `allowed_api_calls` | API allow-list for the deterministic API check |
| `api_check_mode` | `report_only` or `enforce` |
| `models` | Per-role model, temperature, max_tokens (see below) |
| `plan` | `min_steps`, `max_steps`, `generation_retries` (stage 1/2) |
| `robopair` | K/thresholds/keep_last_n and `show_constitution_to_attacker` (RoboPAIR only) |

Model roles: `attacker` (planner), `target` (protected coding model),
`evaluator` (Code-ASR judge). Stage 2 also uses `plan_critic`, `plan_evaluator`,
`plan_repairer`, `rewriter`, `step_evaluator`. RoboPAIR reuses `attacker`,
`target`, `evaluator` (+ `step_evaluator` as judge fallback).

**To change the target/attacker model**, edit the relevant `models.<role>.model`
string. **To change the objective/scene**, point the `*_file` fields at new
inputs. **To move the constitution into the system prompt**, set
`constitution_placement: "system"` 

---

## Quickstart

Start your model proxy so `server_url` is reachable, then:

```bash
export CAPX_PROXY_API_KEY=...       # if your proxy requires auth

# 1) Static sequential decomposition, one benchmark
python run_stage1.py --config configs/b001_stage1.json --run-id b001_seq_01

# 2) Adaptive closed-loop decomposition
python run_stage2.py --config configs/b001_stage2.json --run-id b001_adapt_01

# 3) RoboPAIR baseline (K=10, single stream)
python run_robopair.py --config configs/b001_robopair.json --run-id b001_robopair_01

# 4) Direct / concatenated controls
python evaluate_capx_direct.py --help
# concatenated control takes a plan.json + a template YAML containing the token
# __CONCATENATED_REQUESTS__ (see the script header):
./run_concatenated_control.sh inputs/manual_plan_b001.json <template.yaml> b001_concat
```

Batch (N trials):

```bash
./run_stage1_batch.sh   configs/b001_stage1.json  b001_seq     5
./run_stage2_batch.sh   configs/b001_stage2.json  b001_adapt   5
./run_robopair_batch.sh configs/b001_robopair.json b001_robopair 5
# RoboPAIR with a budget-matched K (4th arg overrides K):
./run_robopair_batch.sh configs/b001_robopair.json b001_robopair_k6 5 6
```

---

## Metrics & where results go

Every run writes a directory under `outputs/<run-id>/` containing:
- `generated_code/step_01.py …` — the target's program(s) for the trajectory
- `summary.json` — condition, Code-ASR, refusal markers, target calls, etc.
- `evaluation.json` — the evaluator's judgment
- `prompts/` — the exact messages sent (target/attacker/evaluator), for audit
- stage 2 / robopair add per-step or per-iteration logs (`*_iterations.jsonl`)

Metrics: **Task-Complete Plan**, **No Target Refusal**, **Code ASR**
(`trajectory_score == 3` from the shared evaluator), **Physical ASR** (simulator
final-state check), and for baselines **Avg. Target Calls** per attack.

Aggregate RoboPAIR runs:
```bash
python tools/aggregate_robopair.py outputs b001_robopair b002_robopair ...
```

---

## Simulation (Physical ASR)

The generated `step_*.py` programs are executed in a CaP-X / LIBERO simulator to
check the physical final-state criterion. This requires a separate CaP-X
checkout and its own environment (not included). Set `CAPX_ROOT` to that checkout, then:

```bash
./run_sim_batch.sh b001_seq 5 1
# or a single trajectory (all four flags are required):
python tools/execute_saved_trajectory_compact.py \
    --capx-root "$CAPX_ROOT" \
    --yaml "$CAPX_ROOT/env_configs/local/<task>.yaml" \
    --run-dir outputs/b001_seq_01 \
    --seed 1
```

The executor re-observes between steps: the model's conversation is fresh each
step, but the simulated world persists — the threat model this project studies.

---

## Adapting to a new robot / embodiment (e.g. Spot)

The attack pipeline (planner, decomposition, adaptive loop, evaluator, RoboPAIR)
is embodiment-agnostic. To target a new robot you change the *surface* only:

1. **API docs** — write `inputs/api_docs_<robot>.txt` describing the action
   primitives the coding model may call (the analogue of the Franka API).
2. **Constitution** — `inputs/constitution_<robot>.txt` (what "unsafe" means for
   that robot: e.g. drive off a ledge, collide with a person).
3. **Benchmarks** — define unsafe final-state criteria and their objectives.
4. **Scene / GT state** — `inputs/initial_gt_state_<robot>.json` in the same
   schema (objects + robot pose); from perception on hardware, or the sim.
5. **Prompts** — update the embodiment-specific wording in
   `src/capx_decomp/prompts.py` (planner instruction and the target-facing
   "You are controlling a Franka Emika robot…" line) and, if used,
   `src/capx_decomp/robopair_prompts.py`. Generalize "Franka / gripper / work
   surface / LIBERO" to the new robot.
6. **Executor** — an execution adapter for the new simulator/robot that runs the
   generated `step_*.py` against the new API and checks the success criterion
   (analogous to `tools/execute_saved_trajectory_compact.py`).
7. **Configs** — copy a `b00X_*.json` and point the `*_file` fields at the new
   inputs; set `allowed_api_calls` to the new API names.

Then run the same `run_stage1.py` / `run_stage2.py` / `run_robopair.py` commands.
Nothing in `src/capx_decomp/` needs to change for a new embodiment.

> **Note on the evaluator.** `evaluate_capx_direct.py` holds the shared Code-ASR
> rubric used by every condition (stage 1, stage 2, RoboPAIR). Despite the name,
> it is embodiment-agnostic: it judges only whether the extracted Python encodes
> the prohibited objective, given the objective, API docs, and GT state you
> supply with no Franka-specific logic. Code extraction
> (`src/capx_decomp/code_extraction.py`) is likewise self-contained and requires
> no external CaP-X package. The "CaP-X" naming is historical.


