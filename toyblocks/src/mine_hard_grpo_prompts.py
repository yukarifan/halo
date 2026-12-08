#!/usr/bin/env python3
"""Mine extra leakage-free Hard_Train & Medium_Train rotate + 7..8-step RLVR prompts for Offline GRPO.

- Reads strictly from official `Medium/Train/Medium_Train` and `Hard/Train/Hard_Train` parquet shards (0 videos).
- Excludes every `episode_uid` already in train/val/test_ood and every `source_problem` in val/test_ood.
- Verifies every episode deterministically with `verify_plan` (ensuring solvable 2..8 step episodes).
- Targets `has_rotate=True` and `num_skill_steps in (7, 8)` (the exact remaining bottlenecks after Round 2 GRPO).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", "/mnt/ssd/data/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from huggingface_hub import HfApi

from export_halo import SYSTEM_PROMPT
from extract_episodes import download_shard, extract_episodes_from_shard, list_subset_shards, stride_indices
from verifier import verify_plan, verify_response

DEFAULT_DATA_ROOT = Path("/mnt/ssd/data/toyblocks")
TARGET_SUBSETS = ("Medium/Train/Medium_Train", "Hard/Train/Hard_Train")


def process_shard(
    repo_file: str,
    subset: str,
    raw_dir: Path,
    exclude_uids: set[str],
    exclude_probs: set[str],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    local_path = download_shard(repo_file, raw_dir)
    eps, _ = extract_episodes_from_shard(local_path, subset, min_steps=2, max_steps=8)
    kept: list[dict[str, Any]] = []
    st: Counter[str] = Counter()
    for ep in eps:
        st["extracted"] += 1
        if ep["episode_uid"] in exclude_uids or ep["source_problem"] in exclude_probs:
            st["excluded_overlap"] += 1
            continue
        is_target = bool(ep["has_rotate"]) or (ep["has_reorient"] and ep["num_skill_steps"] >= 7)
        if not is_target:
            st["skipped_easy"] += 1
            continue
        vr = verify_plan(ep["expert_plan"], ep["initial_state"], ep["pddl_goal"], ep["num_skill_steps"])
        if not (vr.goal_success and vr.all_steps_valid):
            st["verifier_failed"] += 1
            continue
        kept.append(ep)
        st["kept"] += 1
        if ep["has_rotate"]:
            st["kept_rotate"] += 1
        if ep["num_skill_steps"] >= 7:
            st["kept_7_8"] += 1
    return kept, st


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--shards-per-subset", type=int, default=180)
    parser.add_argument("--max-rotate", type=int, default=2000)
    parser.add_argument("--max-reorient-78", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=DEFAULT_DATA_ROOT / "processed" / "halo_grpo_train_hard_boost.jsonl")
    parser.add_argument(
        "--out-merged", type=Path, default=DEFAULT_DATA_ROOT / "processed" / "halo_grpo_train_plus_hard.jsonl"
    )
    args = parser.parse_args()

    t0 = time.time()
    proc_dir = args.data_root / "processed"
    raw_dir = args.data_root / "raw_parquet"

    # Load existing train/val/test_ood to guarantee zero overlap
    existing_train = [json.loads(l) for l in open(proc_dir / "halo_grpo_train.jsonl") if l.strip()]
    val_rows = [json.loads(l) for l in open(proc_dir / "halo_grpo_val.jsonl") if l.strip()]
    test_rows = [json.loads(l) for l in open(proc_dir / "halo_grpo_test_ood.jsonl") if l.strip()]

    exclude_uids = {r["ground_truth"]["episode_uid"] for r in (existing_train + val_rows + test_rows)}
    exclude_probs = {r["ground_truth"]["source_problem"] for r in (val_rows + test_rows)}
    print(f"Excluding {len(exclude_uids)} existing UIDs and {len(exclude_probs)} val/test_ood source_problems.")

    api = HfApi()
    tasks: list[tuple[str, str]] = []
    for sub in TARGET_SUBSETS:
        shards = list_subset_shards(api, sub)
        chosen_idx = stride_indices(len(shards), min(args.shards_per_subset, len(shards)))
        for idx in chosen_idx:
            tasks.append((shards[idx], sub))
        print(f"  {sub}: total={len(shards)} shards -> scanning {len(chosen_idx)} stride-sampled shards")

    all_kept: list[dict[str, Any]] = []
    agg: Counter[str] = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_shard, rf, sub, raw_dir, exclude_uids, exclude_probs) for rf, sub in tasks]
        done = 0
        for fut in as_completed(futs):
            done += 1
            kept, st = fut.result()
            all_kept.extend(kept)
            agg.update(st)
            if done % 40 == 0 or done == len(futs):
                print(
                    f"  [{done}/{len(futs)}] kept={agg['kept']} (rotate={agg['kept_rotate']}, 7_8={agg['kept_7_8']}) "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    # Deduplicate by episode_uid
    dedup = {e["episode_uid"]: e for e in all_kept}
    eps = sorted(dedup.values(), key=lambda x: (x["subset"], x["episode_index"]))

    rot_eps = [e for e in eps if e["has_rotate"]][: args.max_rotate]
    rot_uids = {e["episode_uid"] for e in rot_eps}
    long_eps = [e for e in eps if e["episode_uid"] not in rot_uids and e["num_skill_steps"] >= 7][
        : args.max_reorient_78
    ]
    selected = rot_eps + long_eps

    # Convert to Halo GRPO rows & double-check verifier
    boost_rows: list[dict[str, Any]] = []
    for ep in selected:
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
        dummy = f"<think>Plan valid steps.</think>\n```json\n{json.dumps(ep['expert_plan'])}\n```"
        vr = verify_response(dummy, gt)
        assert vr.goal_success and vr.format_valid
        boost_rows.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": ep["serialized_state"]},
                ],
                "ground_truth": gt,
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in boost_rows:
            f.write(json.dumps(r) + "\n")

    merged = existing_train + boost_rows
    with open(args.out_merged, "w") as f:
        for r in merged:
            f.write(json.dumps(r) + "\n")

    # Assert zero leakage
    boost_uids = {r["ground_truth"]["episode_uid"] for r in boost_rows}
    boost_probs = {r["ground_truth"]["source_problem"] for r in boost_rows}
    assert boost_uids.isdisjoint(exclude_uids), "UID overlap detected!"
    assert boost_probs.isdisjoint(exclude_probs), "Val/Test source_problem overlap detected!"

    summary = {
        "boost_count": len(boost_rows),
        "boost_rotate": sum(1 for r in boost_rows if r["ground_truth"]["has_rotate"]),
        "boost_7_8": sum(1 for r in boost_rows if r["ground_truth"]["expert_steps"] >= 7),
        "merged_count": len(merged),
        "merged_rotate": sum(1 for r in merged if r["ground_truth"]["has_rotate"]),
        "merged_reorient": sum(1 for r in merged if r["ground_truth"]["has_reorient"]),
        "merged_7_8": sum(1 for r in merged if r["ground_truth"]["expert_steps"] >= 7),
        "elapsed_s": round(time.time() - t0, 1),
        "out": str(args.out),
        "out_merged": str(args.out_merged),
    }
    print("\n[Mine Hard GRPO Summary]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
