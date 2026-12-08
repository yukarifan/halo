#!/usr/bin/env python3
"""Part 3b: Leakage-free Halo SFT & GRPO export + automated QC summary report."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from verifier import check_hint_leak, verify_response

DEFAULT_DATA_ROOT = Path("/mnt/ssd/data/toyblocks")
DEFAULT_SUMMARY_PATH = Path("reports/pipeline_summary.json")

SYSTEM_PROMPT = (
    "You are a robot tabletop spatial planner. Think briefly inside <think>...</think>, "
    "then output a JSON array of actions inside a ```json ... ``` block.\n"
    "Valid actions:\n"
    '- {"skill": "stack", "block": "<B>", "on": "<A>"}\n'
    '- {"skill": "place_on_table", "block": "<B>", "target_xy": [x, y]}\n'
    '- {"skill": "flip", "block": "<B>", "direction": "left"|"right"|"forward"|"backward"}\n'
    '- {"skill": "rotate", "block": "<B>", "direction": "cw"|"ccw"}'
)


def estimate_tokens(text: str) -> int:
    """Conservative upper-bound token estimate (~3.2 chars/token for structured JSON + text)."""
    return int(len(text) / 3.2) + 1


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def export_grpo_split(verified_path: Path, out_path: Path, max_steps: int = 8) -> dict[str, Any]:
    rows = load_jsonl(verified_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    step_hist: Counter[int] = Counter()
    max_est_tokens = 0
    uids: set[str] = set()
    probs: set[str] = set()
    passed = 0

    with open(out_path, "w") as out_f:
        for ep in rows:
            assert 2 <= ep["num_skill_steps"] <= max_steps, f"Out-of-range steps in {ep['episode_uid']}"
            gt = {
                "episode_uid": ep["episode_uid"],
                "episode_index": ep["episode_index"],
                "subset": ep["subset"],
                "source_problem": ep["source_problem"],
                "has_reorient": ep["has_reorient"],
                "has_flip": ep["has_flip"],
                "has_rotate": ep["has_rotate"],
                "pddl_goal": ep["pddl_goal"],
                "initial_state": ep["initial_state"],
                "expert_steps": ep["num_skill_steps"],
            }
            # Sanity-verify expert plan still gets 1.0 under verifier
            dummy_resp = f"<think>Plan valid steps.</think>\n```json\n{json.dumps(ep['expert_plan'])}\n```"
            vr = verify_response(dummy_resp, gt)
            assert vr.goal_success and vr.format_valid, f"Expert plan failed verifier on {ep['episode_uid']}: {vr}"
            passed += 1

            rec = {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": ep["serialized_state"]},
                ],
                "ground_truth": gt,
            }
            out_f.write(json.dumps(rec) + "\n")

            step_hist[ep["num_skill_steps"]] += 1
            uids.add(ep["episode_uid"])
            probs.add(ep["source_problem"])
            max_est_tokens = max(max_est_tokens, estimate_tokens(SYSTEM_PROMPT + "\n" + ep["serialized_state"]))

    reorient_n = sum(1 for e in rows if e["has_reorient"])
    rotate_n = sum(1 for e in rows if e["has_rotate"])
    avg_blocks = round(sum(len(e["initial_state"]["blocks"]) for e in rows) / max(1, len(rows)), 2)

    return {
        "path": str(out_path),
        "count": len(rows),
        "verifier_pass_count": passed,
        "verifier_pass_rate": round(passed / max(1, len(rows)), 4),
        "reorient_count": reorient_n,
        "reorient_ratio": round(reorient_n / max(1, len(rows)), 4),
        "rotate_count": rotate_n,
        "unique_source_problems": len(probs),
        "avg_blocks": avg_blocks,
        "max_est_prompt_tokens": max_est_tokens,
        "step_histogram": {str(k): v for k, v in sorted(step_hist.items())},
        "_uids": uids,
        "_probs": probs,
    }


def export_sft_split(distilled_path: Path, out_path: Path, max_tokens: int = 2048, max_steps: int = 8) -> dict[str, Any]:
    rows = load_jsonl(distilled_path)
    # Deduplicate by episode_uid keeping latest
    dedup: dict[str, dict[str, Any]] = {}
    for r in rows:
        dedup[r["episode_uid"]] = r
    rows = sorted(dedup.values(), key=lambda x: (x["subset"], x["episode_index"]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    step_hist: Counter[int] = Counter()
    uids: set[str] = set()
    probs: set[str] = set()
    max_est_tokens = 0
    over_limit = 0
    leaked = 0
    verified_ok = 0

    with open(out_path, "w") as out_f:
        for ep in rows:
            assert 2 <= ep["num_skill_steps"] <= max_steps, f"Out-of-range steps in {ep['episode_uid']}"
            gt = {
                "initial_state": ep["initial_state"],
                "pddl_goal": ep["pddl_goal"],
                "expert_steps": ep["num_skill_steps"],
            }
            assistant_content = ep["assistant_content"]
            vr = verify_response(assistant_content, gt)
            assert vr.format_valid and vr.goal_success, f"SFT row failed verifier: {ep['episode_uid']}: {vr}"
            verified_ok += 1

            if vr.has_hint_leak or check_hint_leak(ep.get("think", "")):
                leaked += 1
                continue

            full_text = SYSTEM_PROMPT + "\n" + ep["serialized_state"] + "\n" + assistant_content
            est_tok = estimate_tokens(full_text)
            max_est_tokens = max(max_est_tokens, est_tok)
            if est_tok >= max_tokens:
                over_limit += 1

            rec = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": ep["serialized_state"]},
                    {"role": "assistant", "content": assistant_content},
                ],
                "episode_uid": ep["episode_uid"],
                "source_problem": ep["source_problem"],
                "subset": ep["subset"],
                "has_reorient": ep["has_reorient"],
                "has_rotate": ep["has_rotate"],
                "num_skill_steps": ep["num_skill_steps"],
            }
            out_f.write(json.dumps(rec) + "\n")
            step_hist[ep["num_skill_steps"]] += 1
            uids.add(ep["episode_uid"])
            probs.add(ep["source_problem"])

    reorient_n = sum(1 for e in rows if e["has_reorient"])
    rotate_n = sum(1 for e in rows if e["has_rotate"])
    return {
        "path": str(out_path),
        "count": len(uids),
        "verifier_pass_count": verified_ok,
        "verifier_pass_rate": round(verified_ok / max(1, len(rows)), 4),
        "hint_leak_count": leaked,
        "over_max_tokens_count": over_limit,
        "max_est_total_tokens": max_est_tokens,
        "reorient_count": reorient_n,
        "reorient_ratio": round(reorient_n / max(1, len(rows)), 4),
        "rotate_count": rotate_n,
        "unique_source_problems": len(probs),
        "step_histogram": {str(k): v for k, v in sorted(step_hist.items())},
        "_uids": uids,
        "_probs": probs,
    }


def check_leakage(split_stats: dict[str, dict[str, Any]]) -> dict[str, Any]:
    names = sorted(split_stats.keys())
    overlaps: dict[str, Any] = {}
    zero_leakage = True
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            u_ov = len(split_stats[a]["_uids"] & split_stats[b]["_uids"])
            p_ov = len(split_stats[a]["_probs"] & split_stats[b]["_probs"])
            overlaps[f"{a}_vs_{b}"] = {"episode_uid_overlap": u_ov, "source_problem_overlap": p_ov}
            if u_ov > 0 or p_ov > 0:
                zero_leakage = False
    return {"zero_leakage": zero_leakage, "pairs": overlaps}


def strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 3b: Export Halo SFT & GRPO datasets + QC summary.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--grpo-only", action="store_true")
    parser.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args()

    inter_dir = args.data_root / "intermediate"
    proc_dir = args.data_root / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    args.summary_path.parent.mkdir(parents=True, exist_ok=True)

    grpo_stats: dict[str, dict[str, Any]] = {}
    for split in ("train", "val", "test_ood"):
        vp = inter_dir / f"{split}_verified_episodes.jsonl"
        if vp.exists():
            grpo_stats[split] = export_grpo_split(vp, proc_dir / f"halo_grpo_{split}.jsonl", max_steps=args.max_steps)

    grpo_leakage = check_leakage(grpo_stats)
    assert grpo_leakage["zero_leakage"], f"Split leakage detected in GRPO splits: {grpo_leakage}"

    sft_stats: dict[str, dict[str, Any]] = {}
    if not args.grpo_only:
        for split in ("train", "val"):
            dp = inter_dir / f"{split}_distilled_cot.jsonl"
            if dp.exists():
                sft_stats[split] = export_sft_split(dp, proc_dir / f"halo_sft_{split}.jsonl", max_steps=args.max_steps)

    sft_leakage = check_leakage(sft_stats) if sft_stats else {"zero_leakage": True, "pairs": {}}
    assert sft_leakage["zero_leakage"], f"Split leakage detected in SFT splits: {sft_leakage}"

    mp4_count = len(list(args.data_root.rglob("*.mp4")))

    summary = {
        "data_root": str(args.data_root),
        "mp4_files_on_disk": mp4_count,
        "checks": {
            "zero_video_downloads": mp4_count == 0,
            "zero_grpo_split_leakage": grpo_leakage["zero_leakage"],
            "zero_sft_split_leakage": sft_leakage["zero_leakage"],
            "all_grpo_100pct_verified": all(s["verifier_pass_rate"] == 1.0 for s in grpo_stats.values()),
            "all_sft_100pct_verified": all(s["verifier_pass_rate"] == 1.0 for s in sft_stats.values()) if sft_stats else None,
            "zero_sft_hint_leaks": all(s["hint_leak_count"] == 0 for s in sft_stats.values()) if sft_stats else None,
            "all_sft_below_2048_tokens": all(s["over_max_tokens_count"] == 0 for s in sft_stats.values()) if sft_stats else None,
        },
        "grpo_splits": {k: strip_private(v) for k, v in grpo_stats.items()},
        "grpo_leakage": grpo_leakage,
        "sft_splits": {k: strip_private(v) for k, v in sft_stats.items()},
        "sft_leakage": sft_leakage,
    }

    with open(args.summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("=== Halo Export Complete ===")
    print("Checks:", json.dumps(summary["checks"], indent=2))
    for k, v in summary["grpo_splits"].items():
        print(
            f"  GRPO {k:8s}: {v['count']} rows | reorient={v['reorient_ratio']*100:.1f}% | "
            f"max_prompt_tok~{v['max_est_prompt_tokens']} | {v['path']}"
        )
    for k, v in summary["sft_splits"].items():
        print(
            f"  SFT  {k:8s}: {v['count']} rows | reorient={v['reorient_ratio']*100:.1f}% | "
            f"max_total_tok~{v['max_est_total_tokens']} | leaks={v['hint_leak_count']} | {v['path']}"
        )
    print(f"Saved summary to {args.summary_path}")


if __name__ == "__main__":
    main()
