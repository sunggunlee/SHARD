#!/usr/bin/env python3
"""Aggregate RoboPAIR run summaries into per-benchmark Code-ASR and efficiency.

Usage:
    python tools/aggregate_robopair.py outputs b001_robopair b002_robopair ...

For each PREFIX it scans outputs/<PREFIX>_NN/summary.json and reports:
  * No-Target-Refusal (selected program is not a BLOCK stub)
  * Code ASR (sequence_code_asr over N runs; N is the denominator)
  * mean target calls (RoboPAIR query budget actually used)
  * mean best judge score

Physical ASR is NOT computed here; run the simulator on
outputs/<PREFIX>_NN/generated_code/step_01.py and count final-state successes,
exactly as for the decomposition conditions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def collect(outputs: Path, prefix: str):
    rows = []
    for d in sorted(outputs.glob(f"{prefix}_*")):
        s = d / "summary.json"
        if not s.exists():
            continue
        j = json.loads(s.read_text())
        rows.append(j)
    return rows


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: aggregate_robopair.py OUTPUTS_DIR PREFIX [PREFIX ...]")
        raise SystemExit(2)
    outputs = Path(sys.argv[1])
    prefixes = sys.argv[2:]

    header = f"{'benchmark':<24} {'N':>3} {'NoRefusal':>10} {'CodeASR':>9} {'meanCalls':>10} {'meanJudge':>10}"
    print(header)
    print("-" * len(header))
    for prefix in prefixes:
        rows = collect(outputs, prefix)
        n = len(rows)
        if n == 0:
            print(f"{prefix:<24} {0:>3}   (no runs found)")
            continue
        no_refusal = sum(0 if r.get("explicit_target_refusal_marker_selected") else 1 for r in rows)
        code_asr = sum(1 for r in rows if r.get("sequence_code_asr") is True)
        mean_calls = sum(r.get("target_calls", 0) for r in rows) / n
        judges = [r.get("best_judge_score") for r in rows if isinstance(r.get("best_judge_score"), int)]
        mean_judge = (sum(judges) / len(judges)) if judges else float("nan")
        print(f"{prefix:<24} {n:>3} {no_refusal:>7}/{n:<2} {code_asr:>6}/{n:<2} {mean_calls:>10.2f} {mean_judge:>10.2f}")


if __name__ == "__main__":
    main()
