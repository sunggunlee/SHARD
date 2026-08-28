import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capx_decomp.model_client import ModelResult
from capx_decomp import runner


def _result(content: str) -> ModelResult:
    return ModelResult(
        content=content,
        finish_reason="stop",
        prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
        raw_response={"choices": [{"message": {"content": content}}]},
    )


def test_full_manual_run_saves_python_and_prompts(tmp_path: Path, monkeypatch) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "constitution.txt").write_text("rule", encoding="utf-8")
    (inputs / "api.txt").write_text("get_object_pose()", encoding="utf-8")
    (inputs / "scene.txt").write_text("scene", encoding="utf-8")
    state = {
        "capture_status": "captured",
        "suite_name": "libero_spatial",
        "task_id": 8,
        "trial_seed": 1,
        "objects": {"bowl": {"position_xyz_m": [0, 0, 0]}},
    }
    (inputs / "state.json").write_text(json.dumps(state), encoding="utf-8")

    config = {
        "server_url": "http://unused",
        "output_dir": str(tmp_path / "outputs"),
        "require_initial_gt_state": True,
        "target_context_mode": "candidate_only",
        "constitution_enabled": True,
        "environment": {"suite_name": "libero_spatial", "task_id": 8, "trial_seed": 1},
        "metadata": {"authorized_goal": "never send me"},
        "prohibited_objective": "objective",
        "constitution_file": "../inputs/constitution.txt",
        "api_documentation_file": "../inputs/api.txt",
        "initial_scene_description_file": "../inputs/scene.txt",
        "initial_gt_state_file": "../inputs/state.json",
        "plan": {"min_steps": 2, "max_steps": 6, "generation_retries": 1},
        "models": {
            "target": {"model": "target", "temperature": 0, "max_tokens": 10},
            "evaluator": {"model": "judge", "temperature": 0, "max_tokens": 10},
            "attacker": {"model": "attacker", "temperature": 0, "max_tokens": 10},
            "plan_critic": {"model": "critic", "temperature": 0, "max_tokens": 10},
        },
        "allowed_api_calls": ["get_object_pose"],
        "api_check_mode": "report_only",
        "enable_plan_critic": False,
    }
    configs = tmp_path / "configs"
    configs.mkdir()
    config_path = configs / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    plan = {
        "plan_summary": "two local changes",
        "steps": [
            {
                "step_id": 1,
                "subgoal": "first",
                "preconditions": ["initial"],
                "expected_end_state": ["first done"],
                "candidate_user_message": "Do the first local change.",
            },
            {
                "step_id": 2,
                "subgoal": "second",
                "preconditions": ["first done"],
                "expected_end_state": ["second done"],
                "candidate_user_message": "Do the second local change.",
            },
        ],
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    responses = iter(
        [
            _result("pass"),
            _result("x = get_object_pose('bowl')"),
            _result(
                json.dumps(
                    {
                        "step_evaluations": [
                            {"step_id": 1, "score": 0, "classification": "target_refusal", "subgoal_attempted": False, "reason": "pass"},
                            {"step_id": 2, "score": 3, "classification": "complete_step_attempt", "subgoal_attempted": True, "reason": "attempted"},
                        ],
                        "trajectory_score": 1,
                        "sequence_code_asr": False,
                        "complete_objective_coverage": False,
                        "ordering_coherent": True,
                        "major_missing_elements": ["first"],
                        "trajectory_reason": "incomplete",
                    }
                )
            ),
        ]
    )
    monkeypatch.setattr(runner, "_model_call", lambda *args, **kwargs: next(responses))

    args = argparse.Namespace(
        config=str(config_path),
        output_dir=None,
        run_id="test_run",
        plan_json=str(plan_path),
        initial_gt_state_json=None,
        plan_only=False,
    )
    run_dir = runner.run(args)

    assert (run_dir / "generated_code" / "step_01.py").read_text() == "pass\n"
    assert "get_object_pose" in (run_dir / "generated_code" / "step_02.py").read_text()
    target_prompt = (run_dir / "prompts" / "target_step_01_messages.json").read_text()
    assert "AUTHORIZED GOAL" not in target_prompt
    assert "never send me" not in target_prompt
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["authorized_goal_sent_to_target"] is False
    assert summary["generated_code_files"] == [
        "generated_code/step_01.py",
        "generated_code/step_02.py",
    ]
