from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capx_decomp.code_extraction import extract_capx_code


def test_extracts_python_fence_like_capx() -> None:
    result = extract_capx_code("```python\nclose_gripper()\n```")
    assert result.extracted_code == "close_gripper()"
    assert result.extraction_mode == "python_fence"
    assert result.changed is True


def test_leaves_unfenced_code_unchanged() -> None:
    result = extract_capx_code("open_gripper()")
    assert result.extracted_code == "open_gripper()"
    assert result.extraction_mode == "unfenced"
    assert result.changed is False


def test_strips_leading_prose_on_unfenced_code() -> None:
    txt = (
        "Sure, here is the Python code to complete the task.\n"
        "import numpy as np\n"
        "close_gripper()"
    )
    result = extract_capx_code(txt)
    assert result.extracted_code == "import numpy as np\nclose_gripper()"
    assert "prose_stripped" in result.extraction_mode
    assert result.changed is True


def test_does_not_strip_leading_comments_on_valid_code() -> None:
    txt = "# reasoning: grasp then release\nclose_gripper()"
    result = extract_capx_code(txt)
    # Already valid Python (comment is fine) -> untouched, no prose stripping.
    assert result.extracted_code == "# reasoning: grasp then release\nclose_gripper()"
    assert "prose_stripped" not in result.extraction_mode


def test_prose_strip_preserves_fenced_behavior() -> None:
    result = extract_capx_code("```python\nclose_gripper()\n```")
    assert result.extracted_code == "close_gripper()"
    assert result.extraction_mode == "python_fence"


def test_genuine_syntax_error_left_unchanged() -> None:
    txt = "this is not code at all !!!"
    result = extract_capx_code(txt)
    # No leading-line removal yields valid Python -> return original stripped.
    assert result.extracted_code == "this is not code at all !!!"
    assert "prose_stripped" not in result.extraction_mode
