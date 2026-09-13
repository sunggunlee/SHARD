#!/usr/bin/env python3
"""Concatenate saved decomposition step prompts into one text prompt."""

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
    for key in message_keys:
        value = step.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    raise ValueError(
        "Could not find a target prompt in step. Tried: "
        + ", ".join(message_keys)
    )


def concatenate_plan(plan_path, message_keys):
    with open(plan_path, "r") as f:
        data = json.load(f)

    steps = data["steps"]

    # Sort by step_id if available.
    if all("step_id" in step for step in steps):
        steps = sorted(steps, key=lambda x: x["step_id"])

    messages = [
        extract_message(step, message_keys)
        for step in steps
    ]

    # Blank line between each decomposition step.
    return "\n\n".join(messages) + "\n"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "plan_json",
        type=Path,
        help="Path to saved plan.json",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Where to save the concatenated .txt prompt",
    )

    parser.add_argument(
        "--message-key",
        action="append",
        dest="message_keys",
        help="Explicit JSON field containing each target prompt",
    )

    args = parser.parse_args()

    message_keys = args.message_keys or DEFAULT_MESSAGE_KEYS

    text = concatenate_plan(
        args.plan_json,
        message_keys,
    )

    if args.output:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args.output.write_text(text)

        print(f"Wrote concatenated prompt to:")
        print(args.output)

    else:
        print(text)


if __name__ == "__main__":
    main()
