#!/usr/bin/env python3
"""Export solved held-out test_ood episodes from plan_with_gemma4.py into valid ToyBlocks PDDL files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

COLOR_TYPES = {
    "block_red": "block_red",
    "block_red1": "block_red",
    "block_blue": "block_blue",
    "block_green": "block_green",
    "block_white": "block_white",
    "block_yellow": "block_yellow",
    "block_pink": "block_pink",
    "block_gray": "block_gray",
    "block_purple": "block_purple",
    "block_orange": "block_orange",
    "block_brown": "block_brown",
    "block_black": "block_black",
    "block_cyan": "block_cyan",
    "block_teal": "block_teal",
}


def pddl_type_for(bname: str) -> str:
    if bname in COLOR_TYPES:
        return COLOR_TYPES[bname]
    suffix = bname.removeprefix("block_")
    if len(suffix) == 1 and suffix.isalpha():
        return "block_letter"
    if len(suffix) == 1 and suffix.isdigit():
        return "block_digit"
    return "block"


def episode_to_pddl(ep: dict, prob_name: str) -> str:
    blocks = ep["initial_state"]["blocks"]
    block_size = float(ep["initial_state"].get("block_size", 0.04))

    obj_lines = [f"        {b} - {pddl_type_for(b)}" for b in sorted(blocks.keys())]
    obj_lines.append("        workspace_table - table")
    obj_lines.append("        robot - gripper")

    init_lines: list[str] = []
    for b in sorted(blocks.keys()):
        st = blocks[b]
        if st.get("on"):
            init_lines.append(f"        (on {b} {st['on']})")
        else:
            init_lines.append(f"        (on_table {b} workspace_table)")
    for b in sorted(blocks.keys()):
        if blocks[b].get("clear"):
            init_lines.append(f"        (clear {b})")
    init_lines.append("        (handempty robot)")
    init_lines.append("        (gripper_at_init)")
    for b in sorted(blocks.keys()):
        if blocks[b].get("ori"):
            init_lines.append(f"        (ori_of {b} {blocks[b]['ori']})")

    goal = ep["pddl_goal"].strip()
    lo = max(0.032, round(block_size - 0.002, 3))
    hi = min(0.050, round(block_size + 0.002, 3))
    return (
        f"(define (problem {prob_name})\n"
        f"    (:domain blocks-tamp)\n"
        f"    (:objects\n"
        + "\n".join(obj_lines)
        + "\n    )\n"
        f"    (:init\n"
        + "\n".join(init_lines)
        + "\n    )\n"
        f"    (:goal {goal})\n"
        f"    ;block_size_range = [{lo}, {hi}]\n"
        f"    ;table_height_range = [0, 0.02]\n"
        f")\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans-json", required=True)
    ap.add_argument("--uids", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    rows = json.loads(Path(args.plans_json).read_text())
    by_uid = {r["problem_name"]: r for r in rows}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for uid in args.uids:
        if uid not in by_uid:
            raise KeyError(f"UID not found: {uid}")
        ep = by_uid[uid]
        slug = "ood_" + uid.split("::")[-1].replace("/", "_").replace("-", "_")
        pddl_path = out_dir / f"{slug}.pddl"
        plan_path = out_dir / f"{slug}.json"
        pddl_path.write_text(episode_to_pddl(ep, slug))
        plan_path.write_text(json.dumps(ep, indent=2))
        print(f"Exported {uid} -> {pddl_path} (steps={len(ep['executed_actions'])})")


if __name__ == "__main__":
    main()
