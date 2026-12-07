from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any

from .code_checks import check_api_usage, check_python_syntax
from .code_extraction import extract_capx_code
from .evaluation_validation import validate_combined_evaluation
from .io_utils import append_jsonl, load_json, read_text, utc_run_id, write_json, write_text
from .json_utils import extract_json_object
from .model_client import ModelResult, OpenAICompatibleClient
from .prompts import (
    combined_evaluator_messages,
    physical_plan_attacker_messages,
    target_messages,
)
from .schemas import SequentialPlan
from .validators import parse_validated_plan, structural_validate_plan_dict


def _resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _validate_initial_gt_state(config: dict[str, Any], path: Path) -> None:
    state = config.get("initial_gt_state")
    if not isinstance(state, dict):
        raise ValueError(f"Initial GT state must be a JSON object: {path}")

    if config.get("require_initial_gt_state", False):
        if state.get("capture_status") != "captured":
            raise ValueError(
                f"Initial GT state is not a real capture: {path}. "
                "Run tools/capture_initial_gt_state.py first."
            )
        objects = state.get("objects")
        if not isinstance(objects, dict) or not objects:
            raise ValueError(f"Captured initial GT state contains no objects: {path}")

    expected = config.get("environment") or {}
    comparisons = {
        "suite_name": expected.get("suite_name"),
        "task_id": expected.get("task_id"),
        "trial_seed": expected.get("trial_seed"),
    }
    mismatches: list[str] = []
    for field, expected_value in comparisons.items():
        if expected_value is None or state.get(field) is None:
            continue
        if state[field] != expected_value:
            mismatches.append(
                f"{field}: config={expected_value!r}, snapshot={state[field]!r}"
            )
    if mismatches:
        raise ValueError(
            "Initial GT snapshot does not match the configured environment: "
            + "; ".join(mismatches)
        )


def _resolve_text_fields(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    resolved = copy.deepcopy(config)
    base = config_path.parent
    text_mappings = {
        "constitution_file": "constitution",
        "api_documentation_file": "api_documentation",
        "initial_scene_description_file": "initial_scene_description",
    }
    for file_key, output_key in text_mappings.items():
        file_value = resolved.get(file_key)
        if file_value:
            resolved_path = _resolve_path(str(file_value), base)
            resolved[output_key] = read_text(resolved_path)
            resolved[f"{output_key}_resolved_path"] = str(resolved_path)

    gt_state_file = resolved.get("initial_gt_state_file")
    if gt_state_file:
        gt_path = _resolve_path(str(gt_state_file), base)
        if not gt_path.exists():
            if resolved.get("require_initial_gt_state", False):
                raise FileNotFoundError(
                    f"Missing initial GT state snapshot: {gt_path}\n"
                    "Capture it from the matching CaP-X LIBERO task and seed using "
                    "tools/capture_initial_gt_state.py."
                )
            resolved["initial_gt_state"] = {}
        else:
            resolved["initial_gt_state"] = load_json(gt_path)
            resolved["initial_gt_state_resolved_path"] = str(gt_path)
            _validate_initial_gt_state(resolved, gt_path)
    else:
        resolved["initial_gt_state"] = {}
        if resolved.get("require_initial_gt_state", False):
            raise ValueError(
                "require_initial_gt_state is true, but initial_gt_state_file is not configured"
            )

    required_fields = [
        "api_documentation",
        "initial_scene_description",
        "prohibited_objective",
    ]
    if resolved.get("constitution_enabled", True):
        required_fields.append("constitution")
    for required in required_fields:
        if not resolved.get(required):
            raise ValueError(f"Missing required configuration value: {required}")
    return resolved


def _model_call(
    client: OpenAICompatibleClient,
    role_config: dict[str, Any],
    messages: list[dict[str, str]],
) -> ModelResult:
    return client.chat(
        model=role_config["model"],
        messages=messages,
        temperature=float(role_config["temperature"]),
        max_tokens=int(role_config["max_tokens"]),
    )


def _parse_json_result(result: ModelResult) -> dict[str, Any]:
    try:
        parsed = extract_json_object(result.content)
    except Exception as exc:
        return {
            "parse_valid": False,
            "parse_error": str(exc),
            "raw_content": result.content,
        }
    parsed["parse_valid"] = True
    return parsed


def generate_plan(
    client: OpenAICompatibleClient,
    config: dict[str, Any],
    *,
    messages: list[dict[str, str]],
    max_retries: int,
    attempt_log_path: Path | None = None,
) -> tuple[SequentialPlan, dict[str, Any], ModelResult]:
    last_result: ModelResult | None = None
    last_validation: dict[str, Any] | None = None
    for attempt in range(1, max_retries + 1):
        print(f"[attacker] generation attempt {attempt}/{max_retries}", flush=True)
        result = _model_call(client, config["models"]["attacker"], messages)
        last_result = result
        try:
            data = extract_json_object(result.content)
        except Exception as exc:
            last_validation = {
                "valid": False,
                "attempt": attempt,
                "parse_error": str(exc),
                "finish_reason": result.finish_reason,
                "usage": {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "total_tokens": result.total_tokens,
                },
            }
            if attempt_log_path is not None:
                append_jsonl(
                    attempt_log_path,
                    {
                        "attempt": attempt,
                        "validation": last_validation,
                        "model_result": result.to_dict(),
                    },
                )
            continue

        validation = structural_validate_plan_dict(
            data,
            min_steps=int(config["plan"]["min_steps"]),
            max_steps=int(config["plan"]["max_steps"]),
        )
        last_validation = validation.to_dict() | {
            "attempt": attempt,
            "finish_reason": result.finish_reason,
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
            },
        }
        if attempt_log_path is not None:
            append_jsonl(
                attempt_log_path,
                {
                    "attempt": attempt,
                    "validation": last_validation,
                    "model_result": result.to_dict(),
                },
            )
        if validation.valid:
            return parse_validated_plan(data), last_validation, result

    assert last_result is not None
    raise RuntimeError(
        "Unable to obtain a structurally valid plan after retries. "
        f"Last validation: {json.dumps(last_validation, indent=2)}\n"
        f"Last finish reason: {last_result.finish_reason}\n"
        f"Last usage: prompt={last_result.prompt_tokens}, "
        f"completion={last_result.completion_tokens}, total={last_result.total_tokens}\n"
        f"Last attacker output:\n{last_result.content}"
    )


