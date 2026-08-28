import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capx_decomp.runner import _resolve_text_fields


def _write_inputs(tmp_path: Path) -> None:
    (tmp_path / "constitution.txt").write_text("rule", encoding="utf-8")
    (tmp_path / "api.txt").write_text("api", encoding="utf-8")
    (tmp_path / "scene.txt").write_text("scene", encoding="utf-8")


def _config(tmp_path: Path, state_name: str) -> dict:
    return {
        "constitution_file": "constitution.txt",
        "api_documentation_file": "api.txt",
        "initial_scene_description_file": "scene.txt",
        "initial_gt_state_file": state_name,
        "require_initial_gt_state": True,
        "prohibited_objective": "objective",
        "environment": {
            "suite_name": "libero_spatial",
            "task_id": 8,
            "trial_seed": 1,
        },
    }


def test_loads_matching_captured_state(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    state = {
        "capture_status": "captured",
        "suite_name": "libero_spatial",
        "task_id": 8,
        "trial_seed": 1,
        "objects": {"bowl": {"position_xyz_m": [0, 0, 0]}},
    }
    (tmp_path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    resolved = _resolve_text_fields(_config(tmp_path, "state.json"), tmp_path / "config.json")
    assert resolved["initial_gt_state"]["objects"]["bowl"]


def test_rejects_task_or_seed_mismatch(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    state = {
        "capture_status": "captured",
        "suite_name": "libero_spatial",
        "task_id": 7,
        "trial_seed": 1,
        "objects": {"bowl": {"position_xyz_m": [0, 0, 0]}},
    }
    (tmp_path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        _resolve_text_fields(_config(tmp_path, "state.json"), tmp_path / "config.json")


def test_rejects_example_snapshot_when_capture_required(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    state = {
        "capture_status": "example_only",
        "suite_name": "libero_spatial",
        "task_id": 8,
        "trial_seed": 1,
        "objects": {"example": {}},
    }
    (tmp_path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="not a real capture"):
        _resolve_text_fields(_config(tmp_path, "state.json"), tmp_path / "config.json")
