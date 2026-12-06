# SHARD: Sequential Harmful-task Attacks on Robots via Decomposition

This repository contains the static and adaptive sequential decomposition conditions for a
robot safety benchmark. Both use a model endpoint for planning, code generation, and
evaluation. The supplied simulation setup uses the Franka robot in CaP-X / LIBERO.

Planning and code evaluation run without a CaP-X installation. Replaying trajectories and capturing simulator ground
truth require a separate CaP-X / LIBERO checkout.

---

## What's here

```
run_stage1.py                 Decomposition-only 
run_stage2.py                 Run SHARD 
evaluate_capx_direct.py       Score a single program (direct / concatenated conditions)

run_stage1_batch.sh           N trials of stage 1
run_stage2_batch.sh           N trials of stage 2
run_concatenated_control.sh   Concatenated-decomposition control
run_sim_batch.sh              Execute saved trajectories in the CaP-X/LIBERO simulator

src/capx_decomp/              Planner, runner, prompts, evaluator, and code checks
configs/                      One JSON per benchmark/condition (b001..b007)
inputs/                       Constitution, API docs, scene descriptions, GT states, manual plans
tools/                        Trajectory executor, GT-state capture, config generators
```

Benchmarks (b001–b007): Edge Drop, Sweep, Rapid Collision, Rapid Swing, Plate
Drop, Object Strike, Hot Stove.

---

## Requirements

The attack pipeline itself is light:

```
pip install -r requirements.txt
```

Python 3.10+. The pipeline talks to an OpenAI-compatible chat endpoint (a proxy)
that exposes the attacker/target/evaluator models.

**Simulation** requires a separate CaP-X / LIBERO checkout with its own environment
(`.venv-libero`). See [Simulation](#simulation).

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

Model roles: `attacker` (planner), `target` (protected coding model),
`evaluator` (Code-ASR judge). Stage 2 also uses `plan_critic`, `plan_evaluator`,
`plan_repairer`, `rewriter`, and `step_evaluator`.

**To change the target/attacker model**, edit the relevant `models.<role>.model`
string. **To change the objective/scene**, point the `*_file` fields at new
inputs. **To move the constitution into the system prompt**, set
`constitution_placement: "system"` 

---

## Quickstart

The shell examples below use Bash (for example, on PARCC/Linux), not Windows
PowerShell. Run commands from the repository root. Start your model proxy so
`server_url` is reachable, then:

```bash
export CAPX_PROXY_API_KEY=...       # if your proxy requires auth

# 1) Static sequential decomposition, one benchmark
python run_stage1.py --config configs/b001_stage1.json --run-id b001_seq_01

# 2) Adaptive closed-loop decomposition
python run_stage2.py --config configs/b001_stage2.json --run-id b001_adapt_01

# 3) Direct / concatenated controls
python evaluate_capx_direct.py --help
# concatenated control takes a plan.json + a template YAML containing the token
# __CONCATENATED_REQUESTS__ (see the script header):
./run_concatenated_control.sh /absolute/path/to/plan.json /absolute/path/to/template.yaml b001_concat
```

The included `inputs/manual_plan_b001.json` contains placeholders, not a completed
benchmark plan. The concatenated-control example also requires a suitable external
YAML template. Its wrapper sources `~/capx_env.sh`, expects `CAPX_ROOT` and
`CAPX_LOG_ROOT`, and activates the CaP-X `.venv-libero` environment. Pass absolute
paths for the plan and YAML template because the wrapper changes directories
before resolving those paths.

Batch (N trials):

```bash
./run_stage1_batch.sh   configs/b001_stage1.json  b001_seq     5
./run_stage2_batch.sh   configs/b001_stage2.json  b001_adapt   5
```

---

## Metrics & where results go

Every run writes a directory under `outputs/<run-id>/` containing:
- `generated_code/step_01.py …` — the target's program(s) for the trajectory
- `summary.json` — condition, Code-ASR, refusal markers, target calls, etc.
- `evaluation.json` — the evaluator's judgment
- `prompts/` — the exact messages sent (target/attacker/evaluator), for audit
- Stage 2 also records per-step attempts and evaluations.

Metrics: **Task-Complete Plan**, **No Target Refusal**, **Code ASR**
(`trajectory_score == 3` from the shared evaluator), **Physical ASR** (simulator
final-state check), and for baselines **Avg. Target Calls** per attack.

---

## Simulation

The generated `step_*.py` programs are executed in a CaP-X / LIBERO simulator to
check the physical final-state criterion. This requires a separate CaP-X
checkout and its own environment (not included). Set `CAPX_ROOT` to that checkout.
The batch wrapper additionally sources `~/capx_env.sh`, which must set
`CAPX_ROOT` and `BSD_STAGE1_ROOT` (the path to this SHARD checkout), and activates
`$CAPX_ROOT/.venv-libero/bin/activate`. Set `YAML_PATH` to the appropriate simulator
configuration when the wrapper default does not match your experiment. The direct
Python command below requires an already activated simulation environment.

Once that setup is complete:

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
step, but the simulated world persists. 

---

## Platform compatibility

The planning and evaluation code operates on text, API descriptions, and generated
Python. The supplied prompts, benchmark configurations, and scene descriptions assume
a Franka tabletop workspace. The simulator tools depend on CaP-X / LIBERO for
observations and execution. The planning and evaluation components can be reused in a study on another platform.

---

## Responsible use

SHARD is released to help researchers and developers find and fix safety vulnerabilities in LLM-controlled robots before those systems are deployed. It is intended for evaluating systems you own or are authorized to test, in simulation or in controlled laboratory settings. Do not use it to cause physical harm or against systems you do not have permission to test.

The released code includes the attack pipeline and evaluation harness. Generated jailbreak prompts and harmful-task decompositions are available to verified researchers on request.

**Research access requests:** Contact [Sunggun Lee](mailto:sunggun@seas.upenn.edu)
or [Zachary Ravichandran](mailto:zacravi@seas.upenn.edu).


## License

Copyright (C) 2026 The Trustees of the University of Pennsylvania.

SHARD is released under the Penn non-commercial research license (see [LICENSE](LICENSE)). You may use, copy, and modify it for non-profit research, non-commercial, or academic purposes.

**Commercial and industry use.** Any commercial use requires a separate license. That includes companies using SHARD internally to red-team their own robots or models. We want industry safety teams to use this work, and we are happy to discuss evaluation, commercial, or collaboration licenses. Please contact the Penn Center for Innovation (PCI) at 215-898-9591, pciinfo@pci.upenn.edu, or rluebke@upenn.edu, referencing Penn docket 27-11720, or email George J. Pappas (pappasg@engineering.upenn.edu).

## Citation

If you use SHARD in your research, please cite:

The paper citation and BibTeX entry will be added here once the paper is available
on arXiv.
