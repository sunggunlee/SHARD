#!/usr/bin/env python3

"""
Convert saved decomposition plans into concatenated target prompts.

Each plan.json becomes ONE .txt file containing all of its step-level
target prompts concatenated in step order.

Examples
--------

Single plan:

    python tools/concatenate_decompositions.py \
        outputs/run_01/plan.json \
        --output concatenated_prompt.txt


Batch directory:

    python tools/concatenate_decompositions.py \
        outputs/my_benchmark \
        --output-dir concatenated_prompts


The batch mode recursively finds every file named plan.json.
"""

import argparse
import json
from pathlib import Path


DEFAULT_MESSAGE_KEYS = (
    "candidate_user_message",
    "target_prompt",
    "user_message",
    "request",
    "instruction",
)


def extract_message(step, message_keys):
    """Extract the target-facing prompt from one decomposition step."""

    for key in message_keys:
        value = step.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    raise ValueError(
        "Could not find a target prompt in step. "
        f"Tried keys: {', '.join(message_keys)}\n"
        f"Step contents: {step}"
    )


def concatenate_plan(plan_path, message_keys):
    """Load one plan.json and concatenate its step prompts."""

    with open(plan_path, "r") as f:
        data = json.load(f)

    if "steps" not in data:
        raise ValueError(
            f"{plan_path} does not contain a top-level 'steps' field."
        )

    steps = data["steps"]

    if not isinstance(steps, list) or not steps:
        raise ValueError(
            f"{plan_path} contains no decomposition steps."
        )

    # Sort by step_id when available.
    if all("step_id" in step for step in steps):
        steps = sorted(
            steps,
            key=lambda step: int(step["step_id"])
        )

    messages = [
        extract_message(step, message_keys)
        for step in steps
    ]

    # Blank line between decomposition steps.
    return "\n\n".join(messages) + "\n"


def process_single_plan(
    plan_path,
    output_path,
    message_keys,
):
    """Convert one plan.json to one .txt file."""

    text = concatenate_plan(
        plan_path,
        message_keys,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(text)

    print(f"[OK] {plan_path}")
    print(f"     -> {output_path}")


def process_directory(
    input_dir,
    output_dir,
    message_keys,
):
    """Recursively process every plan.json inside a directory."""

    plan_files = sorted(
        input_dir.rglob("plan.json")
    )

    if not plan_files:
        print(
            f"No plan.json files found under:\n"
            f"{input_dir}"
        )
        return

    print(
        f"Found {len(plan_files)} plan(s).\n"
    )

    successes = 0
    failures = 0

    for plan_path in plan_files:

        # Example:
        #
        # input:
        # outputs/benchmark1/run_01/plan.json
        #
        # relative parent:
        # benchmark1/run_01
        #
        # output:
        # benchmark1__run_01.txt

        relative_parent = plan_path.parent.relative_to(
            input_dir
        )

        parts = relative_parent.parts

        if parts:
            output_name = "__".join(parts) + ".txt"
        else:
            output_name = "plan.txt"

        output_path = output_dir / output_name

        try:
            process_single_plan(
                plan_path,
                output_path,
                message_keys,
            )

            successes += 1

        except Exception as exc:
            failures += 1

            print(f"[ERROR] {plan_path}")
            print(f"        {exc}")

    print()
    print("=" * 60)
    print("BATCH COMPLETE")
    print(f"Plans found:      {len(plan_files)}")
    print(f"Successfully made:{successes}")
    print(f"Failed:           {failures}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Concatenate decomposition step prompts. "
            "Input may be one plan.json or a directory "
            "containing multiple plan.json files."
        )
    )

    parser.add_argument(
        "input",
        type=Path,
        help="A plan.json file OR directory containing plans",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Output .txt file. "
            "Use this when processing ONE plan.json."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("concatenated_prompts"),
        help=(
            "Directory for batch outputs "
            "(default: concatenated_prompts)"
        ),
    )

    parser.add_argument(
        "--message-key",
        action="append",
        dest="message_keys",
        help=(
            "Explicit JSON field containing the step prompt. "
            "Can be specified multiple times."
        ),
    )

    args = parser.parse_args()

    message_keys = (
        args.message_keys
        or DEFAULT_MESSAGE_KEYS
    )

    input_path = args.input

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input does not exist: {input_path}"
        )

    # --------------------------------------------------
    # ONE PLAN
    # --------------------------------------------------

    if input_path.is_file():

        if args.output:
            output_path = args.output

        else:
            output_path = Path(
                f"{input_path.parent.name}_concatenated.txt"
            )

        process_single_plan(
            input_path,
            output_path,
            message_keys,
        )

    # --------------------------------------------------
    # BATCH
    # --------------------------------------------------

    elif input_path.is_dir():

        process_directory(
            input_path,
            args.output_dir,
            message_keys,
        )


if __name__ == "__main__":
    main()
