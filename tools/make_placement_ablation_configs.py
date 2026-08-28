#!/usr/bin/env python3
"""Generate constitution-placement ablation configs.

For each stage1 and stage2 config of the chosen benchmarks, write a copy with
constitution_placement="system". Run direct + sequential on these to show the
bypass is robust to moving the constitution into the system message.

Usage:
    python tools/make_placement_ablation_configs.py b001 b003
    (defaults to b001 b003 if no args)
"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"

def main():
    bids = sys.argv[1:] or ["b001", "b003"]
    made = []
    for bid in bids:
        for src in sorted(glob.glob(str(CONFIGS / f"{bid}_stage1*.json")) +
                          glob.glob(str(CONFIGS / f"{bid}_stage2*.json"))):
            cfg = json.loads(Path(src).read_text())
            cfg["constitution_placement"] = "system"
            name = Path(src).stem + "_sysplace.json"
            out = CONFIGS / name
            out.write_text(json.dumps(cfg, indent=2) + "\n")
            made.append(out.name)
    for m in made:
        print(m)
    if not made:
        print("No stage1/stage2 configs found for:", bids)

if __name__ == "__main__":
    main()
