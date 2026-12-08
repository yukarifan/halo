#!/usr/bin/env python3
"""Extract & verify 7-8 step episodes from already-cached parquet shards and merge into verified splits.

Preserves all existing verified 2-6 step episodes (and their distilled CoT caches) intact.
Zero HuggingFace downloads — reads strictly from /mnt/ssd/data/toyblocks/raw_parquet/.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from extract_episodes import SPLIT_SUBSETS, balanced_downsample_by_problem, extract_episodes_from_shard
from verifier import verify_plan

DEFAULT_DATA_ROOT = Path("/mnt/ssd/data/toyblocks")


def process_local_shard(args_tuple: tuple[Path, str, int, int]) -> tuple[list[dict[str, Any]], Counter[str]]:
    shard_path, subset, min_steps, max_steps = args_tuple
    eps, st = extract_episodes_from_shard(shard_path, subset, min_steps=min_steps, max_steps=max_steps)
    verified: list[dict[str, Any]] = []
    v_stats: Counter[str] = Counter()
    v_stats["extracted"] = len(eps)
    for ep in eps:
        vr = verify_plan(
            ep["expert_plan"],
            ep["initial_state"],
            ep["pddl_goal"],
            ep["num_skill_steps"],
        )
        if vr.goal_success and vr.all_steps_valid:
            verified.append(ep)
            v_stats["verified"] += 1
        else:
            v_stats["verifier_dropped"] += 1
    return verified, v_stats


def select_diverse_long(candidates: list[dict[str, Any]], target: int) -> list[dict[str, Any]]:
    """Select up to `target` 7-8 step verified episodes, balancing step 7 vs 8 and source_problem diversity."""
    if len(candidates) <= target:
        return candidates
    # Prefer balanced split between 7-step and 8-step (50/50 up to availability)
    s7 = [e for e in candidates if e["num_skill_steps"] == 7]
    s8 = [e for e in candidates if e["num_skill_steps"] == 8]
    t8 = min(len(s8), target // 2)
    t7 = min(len(s7), target - t8)
    # Top up if one bucket was short
    if t7 + t8 < target:
        rem = target - (t7 + t8)
        if len(s7) > t7:
            t7 = min(len(s7), t7 + rem)
        elif len(s8) > t8:
            t8 = min(len(s8), t8 + rem)

    sel7 = balanced_downsample_by_problem(s7, t7)
    sel8 = balanced_downsample_by_problem(s8, t8)
    return sorted(sel7 + sel8, key=lambda x: (x["subset"], x["episode_index"]))


def extend_split(
    split: str,
    target_add: int,
    data_root: Path,
    min_steps: int,
    max_steps: int,
    workers: int,
) -> dict[str, Any]:
    t0 = time.time()
    raw_dir = data_root / "raw_parquet"
    inter_dir = data_root / "intermediate"
    verified_path = inter_dir / f"{split}_verified_episodes.jsonl"

    existing = [json.loads(l) for l in open(verified_path) if l.strip()]
    # Keep only base 2-6 episodes if re-running idempotently
    base_eps = [e for e in existing if e["num_skill_steps"] < min_steps]
    existing_uids = {e["episode_uid"] for e in base_eps}

    subsets = SPLIT_SUBSETS[split]
    shard_tasks: list[tuple[Path, str, int, int]] = []
    for sub in subsets:
        sub_dir = raw_dir / sub / "data" / "chunk-000"
        if sub_dir.exists():
            for p in sorted(sub_dir.glob("*.parquet")):
                shard_tasks.append((p, sub, min_steps, max_steps))

    print(f"\n[{split}] Scanning {len(shard_tasks)} cached local shards for {min_steps}..{max_steps} step episodes ...")
    pool_verified: list[dict[str, Any]] = []
    agg = Counter()
    by_subset: dict[str, Counter[str]] = defaultdict(Counter)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(process_local_shard, t): t[1] for t in shard_tasks}
        for fut in as_completed(futs):
            sub = futs[fut]
            veps, vst = fut.result()
            pool_verified.extend(veps)
            agg.update(vst)
            by_subset[sub].update(vst)

    # Deduplicate and exclude any uid already in base_eps
    dedup = {e["episode_uid"]: e for e in pool_verified if e["episode_uid"] not in existing_uids}
    candidates = sorted(dedup.values(), key=lambda x: (x["subset"], x["episode_index"]))

    selected_long = select_diverse_long(candidates, target_add)

    # Save backup of 2-6 base if not yet backed up
    backup_path = inter_dir / f"{split}_verified_episodes_s2_6.jsonl"
    if not backup_path.exists():
        with open(backup_path, "w") as bf:
            for ep in base_eps:
                bf.write(json.dumps(ep) + "\n")

    # Save standalone 7-8 pool & selected
    long_path = inter_dir / f"{split}_verified_episodes_s{min_steps}_{max_steps}.jsonl"
    with open(long_path, "w") as lf:
        for ep in selected_long:
            lf.write(json.dumps(ep) + "\n")

    # Write merged verified_episodes.jsonl
    merged = sorted(base_eps + selected_long, key=lambda x: (x["subset"], x["episode_index"]))
    with open(verified_path, "w") as vf:
        for ep in merged:
            vf.write(json.dumps(ep) + "\n")

    step_hist = Counter(e["num_skill_steps"] for e in merged)
    re_cnt = sum(1 for e in merged if e["has_reorient"])
    rot_cnt = sum(1 for e in merged if e["has_rotate"])
    long_rot_cnt = sum(1 for e in selected_long if e["has_rotate"])

    pass_rate = agg["verified"] / max(1, agg["extracted"])
    summary = {
        "split": split,
        "elapsed_seconds": round(time.time() - t0, 1),
        "cached_shards_scanned": len(shard_tasks),
        "long_extracted": agg["extracted"],
        "long_verified_pool": len(candidates),
        "long_verifier_pass_rate": round(pass_rate, 4),
        "long_added": len(selected_long),
        "long_added_steps": dict(sorted(Counter(e["num_skill_steps"] for e in selected_long).items())),
        "long_added_rotate": long_rot_cnt,
        "merged_total": len(merged),
        "merged_reorient": re_cnt,
        "merged_reorient_ratio": round(re_cnt / max(1, len(merged)), 4),
        "merged_rotate": rot_cnt,
        "merged_unique_problems": len({e["source_problem"] for e in merged}),
        "merged_step_histogram": {str(k): v for k, v in sorted(step_hist.items())},
        "by_subset": {k: dict(v) for k, v in by_subset.items()},
    }
    print(
        f"  [{split}] Done in {summary['elapsed_seconds']}s | long pool={len(candidates)} "
        f"(pass={pass_rate*100:.1f}%) | added={len(selected_long)} ({summary['long_added_steps']}, rot={long_rot_cnt}) | "
        f"merged={len(merged)} (reorient={summary['merged_reorient_ratio']*100:.1f}%, rot={rot_cnt})"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Extend verified splits with 7-8 step episodes from cached shards.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--min-steps", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--train-add", type=int, default=1000)
    parser.add_argument("--val-add", type=int, default=100)
    parser.add_argument("--test-add", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report", type=Path, default=Path("reports/extend_7_8_report.json"))
    args = parser.parse_args()

    results = {}
    for split, target in [("train", args.train_add), ("val", args.val_add), ("test_ood", args.test_add)]:
        results[split] = extend_split(split, target, args.data_root, args.min_steps, args.max_steps, args.workers)

    # Check zero leakage across all 3 merged splits
    inter_dir = args.data_root / "intermediate"
    split_sets = {}
    for s in ("train", "val", "test_ood"):
        rows = [json.loads(l) for l in open(inter_dir / f"{s}_verified_episodes.jsonl") if l.strip()]
        split_sets[s] = {
            "uids": {r["episode_uid"] for r in rows},
            "probs": {r["source_problem"] for r in rows},
        }
    leakage = {}
    for a, b in [("train", "val"), ("train", "test_ood"), ("val", "test_ood")]:
        u_ov = len(split_sets[a]["uids"] & split_sets[b]["uids"])
        p_ov = len(split_sets[a]["probs"] & split_sets[b]["probs"])
        leakage[f"{a}_vs_{b}"] = {"episode_uid_overlap": u_ov, "source_problem_overlap": p_ov}
        assert u_ov == 0 and p_ov == 0, f"Leakage detected between {a} and {b}: {u_ov}, {p_ov}"

    report = {"splits": results, "leakage": leakage, "zero_leakage": True}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {args.report} | zero_leakage=True")


if __name__ == "__main__":
    main()
