from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capx_decomp.code_checks import check_api_usage, check_python_syntax


def test_syntax() -> None:
    assert check_python_syntax("pass").valid
    assert not check_python_syntax("def bad(:").valid


def test_api_and_numpy_reporting() -> None:
    code = "import numpy as np\npos, quat = get_object_pose('akita_black_bowl')\nx = np.array(pos)"
    result = check_api_usage(
        code,
        allowed_api_calls={"get_object_pose"},
        mode="enforce",
    )
    assert result.valid
    assert "get_object_pose" in result.allowed_robot_api_calls_used
    assert "np.array" in result.library_or_helper_calls
