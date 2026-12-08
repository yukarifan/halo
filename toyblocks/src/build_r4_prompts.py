#!/usr/bin/env python3
"""Build a high-signal Round 4 RLVR prompt set heavily focused on rotate + 7..8-step reorient (0 leakage).

- Scans unused `Hard/Train/Hard_Train` shards (where almost all `rotate` tasks live) to mine ~2,200+ new `rotate` prompts.
- Combines with existing `halo_grpo_train_plus_hard.jsonl`, keeping:
  * ALL unique `rotate` prompts (~3,500-4,000)
  * Up to 1,800 non-rotate `reorient` prompts (prioritizing 7..8 steps)
  * Up to 500 `pick_place` anchor prompts (prioritizing 5..8 steps)
- Strictly enforces zero `episode_uid` and zero `source_problem` overlap with `validation` and `test_ood`.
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
HARD_SUBSET = "Hard/Train/Hard_Train"


def process_hard_shard(
    repo_file: str,
    raw_dir: Path,
    exclude_uids: set[str],
    exclude_probs: set[str],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    local_path = download_shard(repo_file, raw_dir)
    eps, _ = extract_episodes_from_shard(local_path, HARD_SUBSET, min_steps=2, max_steps=8)
    kept: list[dict[str, Any]] = []
    st: Counter[str] = Counter()
    for ep in eps:
        st["extracted"] += 1
        if ep["episode_uid"] in exclude_uids or ep["source_problem"] in exclude_probs:
            st["excluded_overlap"] += 1
            continue
        if not ep["has_rotate"]:
            st["skipped_non_rotate"] += 1
            continue
        vr = verify_plan(ep["expert_plan"], ep["initial_state"], ep["pddl_goal"], ep["num_skill_steps"])
        if not (vr.goal_success and vr.all_steps_valid):
            st["verifier_failed"] += 1
            continue
        kept.append(ep)
        st["kept_rotate"] += 1
    return kept, st


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--extra-shards", type=int, default=320)
    parser.add_argument("--max-new-rotate", type=int, default=2200)
    parser.add_argument("--max-nonrot-reorient", type=int, default=1800)
    parser.add_argument("--max-pick-place", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=DEFAULT_DATA_ROOT / "processed" / "halo_grpo_train_r4_focused.jsonl")
    args = parser.parse_args()

    t0 = time.time()
    proc_dir = args.data_root / "processed"
    raw_dir = args.data_root / "raw_parquet"

    existing_merged = [json.loads(l) for l in open(proc_dir / "halo_grpo_train_plus_hard.jsonl") if l.strip()]
    val_rows = [json.loads(l) for l in open(proc_dir / "halo_grpo_val.jsonl") if l.strip()]
    test_rows = [json.loads(l) for l in open(proc_dir / "halo_grpo_test_ood.jsonl") if l.strip()]

    exclude_uids = {r["ground_truth"]["episode_uid"] for r in (existing_merged + val_rows + test_rows)}
    exclude_probs = {r["ground_truth"]["source_problem"] for r in (val_rows + test_rows)}
    print(f"Loaded {len(existing_merged)} existing train+hard rows; excluding {len(exclude_probs)} val/test problems.")

    api = HfApi()
    all_shards = list_subset_shards(api, HARD_SUBSET)
    # Pick shards not yet downloaded locally so we mine fresh episodes immediately
    fresh_shards = [s for s in all_shards if not (raw_dir / s).exists()]
    chosen_idx = stride_indices(len(fresh_shards), min(args.extra_shards, len(fresh_shards)))
    target_shards = [fresh_shards[i] for i in chosen_idx]
    print(f"Hard_Train total={len(all_shards)} | undownloaded={len(fresh_shards)} | scanning {len(target_shards)} fresh shards")

    new_eps: list[dict[str, Any]] = []
    agg: Counter[str] = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_hard_shard, rf, raw_dir, exclude_uids, exclude_probs) for rf in target_shards]
        done = 0
        for fut in as_completed(futs):
            done += 1
            kept, st = fut.result()
            new_eps.extend(kept)
            agg.update(st)
            if done % 40 == 0 or done == len(futs):
                print(f"  [{done}/{len(futs)}] new_rotate={agg['kept_rotate']} elapsed={time.time()-t0:.1f}s", flush=True)

    dedup_new = {e["episode_uid"]: e for e in new_eps}
    selected_new = sorted(dedup_new.values(), key=lambda x: (-x["num_skill_steps"], x["episode_index"]))[
        : args.max_new_rotate
    ]

    new_rows: list[dict[str, Any]] = []
    for ep in selected_new:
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
        new_rows.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": ep["serialized_state"]},
                ],
                "ground_truth": gt,
            }
        )

    # Assemble focused Round 4 set:
    # 1. ALL rotate rows (existing + newly mined)
    # 2. Hardest non-rotate reorient rows (7..8 steps first, then 2..6)
    # 3. Hardest pick_place anchor rows (5..8 steps first)
    existing_rot = [r for r in existing_merged if r["ground_truth"]["has_rotate"]]
    existing_nonrot_reori = sorted(
        [r for r in existing_merged if r["ground_truth"]["has_reorient"] and not r["ground_truth"]["has_rotate"]],
        key=lambda r: (-r["ground_truth"]["expert_steps"], r["ground_truth"]["episode_uid"]),
    )[: args.max_nonrot_reorient]
    existing_pp = sorted(
        [r for r in existing_merged if not r["ground_truth"]["has_reorient"]],
        key=lambda r: (-r["ground_truth"]["expert_steps"], r["ground_truth"]["episode_uid"]),
    )[: args.max_pick_place]

    final_rows = existing_rot + new_rows + existing_nonrot_reori + existing_pp
    # Deduplicate & assert zero leakage
    seen_uids: set[str] = set()
    dedup_final: list[dict[str, Any]] = []
    for r in final_rows:
        uid = r["ground_truth"]["episode_uid"]
        if uid not in seen_uids:
            seen_uids.add(uid)
            dedup_final.append(r)

    val_test_uids = {r["ground_truth"]["episode_uid"] for r in (val_rows + test_rows)}
    final_probs = {r["ground_truth"]["source_problem"] for r in dedup_final}
    assert seen_uids.isdisjoint(val_test_uids), "UID overlap with val/test!"
    assert final_probs.isdisjoint(exclude_probs), "source_problem overlap with val/test!"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in dedup_final:
            f.write(json.dumps(r) + "\n")

    summary = {
        "total_r4_prompts": len(dedup_final),
        "new_rotate_mined": len(new_rows),
        "total_rotate": sum(1 for r in dedup_final if r["ground_truth"]["has_rotate"]),
        "total_reorient": sum(1 for r in dedup_final if r["ground_truth"]["has_reorient"]),
        "total_pick_place": sum(1 for r in dedup_final if not r["ground_truth"]["has_reorient"]),
        "total_7_8": sum(1 for r in dedup_final if r["ground_truth"]["expert_steps"] >= 7),
        "elapsed_s": round(time.time() - t0, 1),
        "out": str(args.out),
    }
    print("\n[Build R4 Focused Prompts Summary]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
