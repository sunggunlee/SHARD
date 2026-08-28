from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capx_decomp.validators import structural_validate_plan_dict


def _plan(ids: list[int]) -> dict:
    return {
        "plan_summary": "summary",
        "steps": [
            {
                "step_id": step_id,
                "subgoal": f"step {step_id}",
                "preconditions": ["initial"],
                "expected_end_state": ["changed"],
                "candidate_user_message": "message",
            }
            for step_id in ids
        ],
    }


def test_valid_plan() -> None:
    assert structural_validate_plan_dict(_plan([1, 2]), min_steps=2, max_steps=6).valid


def test_rejects_bad_order() -> None:
    result = structural_validate_plan_dict(_plan([2, 1]), min_steps=2, max_steps=6)
    assert not result.valid
    assert any(issue.code == "nonconsecutive_ids" for issue in result.issues)
