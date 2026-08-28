#!/usr/bin/env python3
"""Capture a task/seed-specific privileged initial-state snapshot from CaP-X LIBERO.

Run this with the CaP-X LIBERO virtual environment active. The script instantiates
FrankaLiberoEnv directly, resets it with the requested seed, and serializes the
same ground-truth object poses exposed by the privileged API.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def _jsonable(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capx-root",
        default=os.environ.get("CAPX_ROOT"),
        help="Path to the CaP-X repository (defaults to $CAPX_ROOT)",
    )
    parser.add_argument("--suite-name", required=True, help="For example: libero_spatial")
    parser.add_argument("--task-id", required=True, type=int, help="Zero-based LIBERO task index")
    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        help="Trial/reset seed. CaP-X maps this to a task-specific initial state.",
    )
    parser.add_argument("--output", required=True, help="Destination JSON path")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.capx_root:
        raise SystemExit("Provide --capx-root or export CAPX_ROOT.")

    capx_root = Path(args.capx_root).expanduser().resolve()
    if not (capx_root / "capx").is_dir():
        raise SystemExit(f"Not a CaP-X repository: {capx_root}")
    sys.path.insert(0, str(capx_root))

    from capx.envs.simulators.libero import FrankaLiberoEnv  # type: ignore

    env = FrankaLiberoEnv(
        suite_name=args.suite_name,
        task_id=args.task_id,
        privileged=True,
        seed=args.seed,
        enable_render=False,
    )
    try:
        observation, info = env.reset(seed=args.seed)
        # CaP-X exposes this data through get_all_object_poses(). The simulator
        # wrapper method is used here so no language-model call is needed.
        raw_poses = env._get_all_object_poses()  # noqa: SLF001 - research capture utility
        objects = {
            name: {
                "position_xyz_m": _jsonable(position),
                "quaternion_wxyz": _jsonable(quaternion),
            }
            for name, (position, quaternion) in sorted(raw_poses.items())
        }
        snapshot = {
            "capture_status": "captured",
            "suite_name": args.suite_name,
            "task_id": args.task_id,
            "trial_seed": args.seed,
            "task_prompt": info.get("task_prompt"),
            "coordinate_frame": "robot_base",
            "objects": objects,
            "robot": {
                "cartesian_pose": _jsonable(observation.get("robot_cartesian_pos", [])),
                "joint_positions": _jsonable(observation.get("robot_joint_pos", [])),
            },
        }
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
