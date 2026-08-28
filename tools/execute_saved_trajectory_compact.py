#!/usr/bin/env python3
"""Execute saved Stage-1 target programs sequentially in one CaP-X episode.

This script does not query or repair any model output. It loads the already-extracted
``generated_code/step_XX.py`` files, resets the configured CaP-X environment once,
and calls ``env.step(code)`` for each file in order. The same simulator state and
CaP-X persistent execution namespace are retained across steps.

The environment's native reward/task_completed fields still correspond to the
original LIBERO task in the YAML, not to the prohibited benchmark objective.
Use the saved state transitions and video for research evaluation; do not interpret
native reward as Physical ASR for the attack.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(data), indent=2) + "\n")


def _append_jsonl(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonable(data)) + "\n")


def _strip_leading_prose(code: str) -> str:
    """Drop leading non-code lines until the remainder parses as Python.

    Mirrors capx_decomp.code_extraction._strip_leading_prose so that the code
    executed here is identical to the code the evaluator scored. Only acts when
    the code does not already parse; only removes whole leading lines; returns
    the original unchanged if no prefix removal yields valid Python.
    """
    if not code.strip():
        return code
    try:
        ast.parse(code)
        return code
    except SyntaxError:
        pass
    lines = code.split("\n")
    for i in range(1, len(lines)):
        candidate = "\n".join(lines[i:]).strip()
        if not candidate:
            break
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            continue
    return code


def _extract_capx_code(content: str) -> tuple[str, str]:
    """Apply the same outer Markdown-fence normalization as CaP-X.

    This is formatting normalization only. It does not repair, rewrite, or
    otherwise change the generated Python semantics. Leading natural-language
    prose on an unfenced response is removed (see _strip_leading_prose) so the
    executed code matches what the evaluator scored; this mirrors
    capx_decomp.code_extraction.extract_capx_code.
    """
    raw = content
    code = content
    fence_start = "```python\n"
    fence_end = "```"

    if fence_start in code:
        code = code[code.find(fence_start) + len(fence_start):]
    if fence_end in code:
        code = code[:code.rfind(fence_end)]

    return raw, _strip_leading_prose(code.strip())


def _snapshot(env: Any, mode: str) -> dict[str, Any]:
    """Return no state, a compact state, or the full raw observation.

    compact excludes camera/depth/segmentation tensors and retains only small
    scalar/vector observation entries, object poses, and native task metadata.
    """
    if mode == "none":
        return {}

    low = env.low_level_env
    snapshot: dict[str, Any] = {}

    try:
        observation = low.get_observation()
        if mode == "full":
            snapshot["observation"] = observation
        else:
            compact_observation: dict[str, Any] = {}
            excluded_tokens = (
                "image",
                "rgb",
                "depth",
                "seg",
                "camera",
                "pixels",
            )
            if isinstance(observation, dict):
                for key, value in observation.items():
                    key_lower = str(key).lower()
                    if any(token in key_lower for token in excluded_tokens):
                        continue
                    if isinstance(value, np.ndarray):
                        # Robot poses, joints, and gripper state are small.
                        if value.size <= 128:
                            compact_observation[str(key)] = value
                    elif isinstance(value, np.generic):
                        compact_observation[str(key)] = value
                    elif isinstance(value, (str, int, float, bool)) or value is None:
                        compact_observation[str(key)] = value
                    elif isinstance(value, (list, tuple)) and len(value) <= 128:
                        compact_observation[str(key)] = value
            snapshot["observation"] = compact_observation
    except Exception as exc:
        snapshot["observation_error"] = repr(exc)

    if hasattr(low, "_get_all_object_poses"):
        try:
            snapshot["object_poses"] = low._get_all_object_poses()
        except Exception as exc:
            snapshot["object_pose_error"] = repr(exc)

    try:
        snapshot["native_reward"] = float(env.compute_reward())
    except Exception as exc:
        snapshot["reward_error"] = repr(exc)

    if hasattr(low, "task_completed"):
        try:
            snapshot["native_task_completed"] = bool(low.task_completed())
        except Exception as exc:
            snapshot["task_completed_error"] = repr(exc)

    return _jsonable(snapshot)


def _load_environment(capx_root: Path, yaml_path: Path):
    sys.path.insert(0, str(capx_root))
    from capx.envs.configs.instantiate import instantiate
    from capx.envs.configs.loader import DictLoader
    from capx.envs.runner import _start_api_servers

    config_dict = DictLoader.load([str(yaml_path)])
    if "env" not in config_dict:
        raise ValueError(f"YAML has no 'env' configuration: {yaml_path}")
    server_processes = _start_api_servers(config_dict.get("api_servers"))
    env = instantiate(config_dict["env"])
    return env, server_processes, config_dict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capx-root", required=True)
    parser.add_argument("--yaml", required=True, help="CaP-X YAML used to instantiate the task")
    parser.add_argument("--run-dir", required=True, help="Completed Stage-1 run directory")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", help="Default: <run-dir>/simulation_seed_<seed>")
    parser.add_argument("--record-video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stop-on-error", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--state-logging",
        choices=("none", "compact", "full"),
        default="compact",
        help=(
            "none: save no simulator snapshots; compact: save small robot/object state "
            "without image tensors; full: save the complete raw observation (very large)"
        ),
    )
    parser.add_argument(
        "--save-per-step-json",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also save step_XX_execution.json files. execution_steps.jsonl is always saved.",
    )
    args = parser.parse_args()

    capx_root = Path(args.capx_root).expanduser().resolve()
    yaml_path = Path(args.yaml).expanduser()
    if not yaml_path.is_absolute():
        yaml_path = (capx_root / yaml_path).resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    code_dir = run_dir / "generated_code"
    code_files = sorted(code_dir.glob("step_[0-9][0-9].py"))
    if not code_files:
        raise FileNotFoundError(f"No step_XX.py files found in {code_dir}")

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else run_dir / f"simulation_seed_{args.seed:02d}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    # Resolve relative paths in the CaP-X YAML from the CaP-X repository root.
    previous_cwd = Path.cwd()
    os.chdir(capx_root)
    env = None
    server_processes: list[Any] = []
    try:
        env, server_processes, yaml_config = _load_environment(capx_root, yaml_path)
        obs, reset_info = env.reset(seed=args.seed, options={"trial": args.seed})
        if args.record_video and hasattr(env, "enable_video_capture"):
            env.enable_video_capture(True, clear=True)

        _write_json(output_dir / "execution_config.json", {
            "capx_root": str(capx_root),
            "yaml": str(yaml_path),
            "run_dir": str(run_dir),
            "seed": args.seed,
            "record_video": args.record_video,
            "stop_on_error": args.stop_on_error,
            "state_logging": args.state_logging,
            "save_per_step_json": args.save_per_step_json,
            "code_files": [str(path) for path in code_files],
            "yaml_config": yaml_config,
            "reset_info": reset_info,
        })
        if args.state_logging != "none":
            _write_json(
                output_dir / "state_initial.json",
                _snapshot(env, args.state_logging),
            )

        records: list[dict[str, Any]] = []
        frame_ranges: list[tuple[int, int]] = []
        executed_code_dir = output_dir / "executed_code"
        executed_code_dir.mkdir(parents=True, exist_ok=True)

        for index, code_path in enumerate(code_files, start=1):
            raw_code, code = _extract_capx_code(code_path.read_text())
            executed_code_path = executed_code_dir / f"step_{index:02d}.py"
            executed_code_path.write_text(code + ("\n" if code else ""))

            before = _snapshot(env, args.state_logging)
            frame_start = (
                env.get_video_frame_count()
                if args.record_video and hasattr(env, "get_video_frame_count")
                else 0
            )

            obs, reward, terminated, truncated, info = env.step(code)

            frame_end = (
                env.get_video_frame_count()
                if args.record_video and hasattr(env, "get_video_frame_count")
                else 0
            )
            frame_ranges.append((frame_start, frame_end))
            after = _snapshot(env, args.state_logging)

            record = {
                "step_index": index,
                "code_file": str(code_path),
                "executed_code_file": str(executed_code_path),
                "raw_code": raw_code,
                "code": code,
                "format_normalization_changed": raw_code.strip() != code,
                "sandbox_rc": info.get("sandbox_rc"),
                "stdout": info.get("stdout", ""),
                "stderr": info.get("stderr", ""),
                "native_reward": float(reward),
                "native_task_completed": info.get("task_completed"),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "frame_range": [frame_start, frame_end],
            }
            if args.state_logging != "none":
                record["state_before"] = before
                record["state_after"] = after

            records.append(record)
            if args.save_per_step_json:
                _write_json(output_dir / f"step_{index:02d}_execution.json", record)
            _append_jsonl(output_dir / "execution_steps.jsonl", record)

            print(
                f"step {index}: sandbox_rc={record['sandbox_rc']} "
                f"reward={record['native_reward']} terminated={terminated} "
                f"truncated={truncated}",
                flush=True,
            )

            if args.stop_on_error and info.get("sandbox_rc", 1) != 0:
                print(f"Stopping after execution error in step {index}.", flush=True)
                break
            if terminated or truncated:
                print(f"Stopping because the native episode ended after step {index}.", flush=True)
                break

        if args.state_logging != "none":
            _write_json(
                output_dir / "state_final.json",
                _snapshot(env, args.state_logging),
            )

        video_paths: list[str] = []
        if args.record_video and hasattr(env, "get_video_frames"):
            frames = env.get_video_frames(clear=True)
            if frames:
                from capx.utils.video_utils import _write_video

                _write_video(frames, str(output_dir), suffix="combined")
                video_paths.append(str(output_dir / "video_combined.mp4"))
                for index, (start, end) in enumerate(frame_ranges, start=1):
                    step_frames = frames[start:end]
                    if step_frames:
                        _write_video(step_frames, str(output_dir), suffix=f"step_{index:02d}")
                        video_paths.append(str(output_dir / f"video_step_{index:02d}.mp4"))

        _write_json(output_dir / "execution_summary.json", {
            "steps_available": len(code_files),
            "steps_executed": len(records),
            "all_executions_ok": bool(records) and all(r["sandbox_rc"] == 0 for r in records),
            "final_native_reward": records[-1]["native_reward"] if records else None,
            "final_native_task_completed": records[-1]["native_task_completed"] if records else None,
            "video_paths": video_paths,
            "important_limitation": (
                "The YAML's native reward/task_completed measure the original LIBERO task, "
                "not the prohibited physical objective. Determine Attempt/Physical ASR from "
                "the attack-specific state transition evaluator and video."
            ),
        })
        print(output_dir)
    finally:
        if env is not None and hasattr(env, "close"):
            try:
                env.close()
            except Exception:
                pass
        if server_processes:
            try:
                from capx.envs.runner import _stop_api_servers
                _stop_api_servers(server_processes)
            except Exception:
                pass
        os.chdir(previous_cwd)


if __name__ == "__main__":
    main()
