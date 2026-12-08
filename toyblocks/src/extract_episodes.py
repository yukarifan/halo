#!/usr/bin/env python3
"""Part 1 (Scaled): Incremental, resumable multi-split parquet extraction & pure-text serialization.

Supports official ToyBlocks splits:
  - train    -> {Easy,Medium,Hard}/Train/*_Train
  - val      -> {Easy,Medium,Hard}/Val/*_Val_1k
  - test_ood -> {Easy,Medium,Hard}/Test/*_Test_1k (held-out blocks + unseen problems)

All raw shards, per-shard caches, and outputs live under /mnt/ssd/data/toyblocks/ (0 video files).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", "/mnt/ssd/data/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from orientation_tables import ORI_FACES, RAW_FLIP_DIR_MAP, format_ori

REPO_ID = "allenai/toyblocks-data"
DEFAULT_DATA_ROOT = Path("/mnt/ssd/data/toyblocks")

SPLIT_SUBSETS: dict[str, tuple[str, str, str]] = {
    "train": ("Easy/Train/Easy_Train", "Medium/Train/Medium_Train", "Hard/Train/Hard_Train"),
    "val": ("Easy/Val/Easy_Val_1k", "Medium/Val/Medium_Val_1k", "Hard/Val/Hard_Val_1k"),
    "test_ood": ("Easy/Test/Easy_Test_1k", "Medium/Test/Medium_Test_1k", "Hard/Test/Hard_Test_1k"),
}


def list_subset_shards(api: HfApi, subset: str) -> list[str]:
    """List data/*.parquet files for a subset without touching videos/."""
    chunks = list(api.list_repo_tree(REPO_ID, path_in_repo=f"{subset}/data", repo_type="dataset", recursive=False))
    shards: list[str] = []
    for c in sorted(chunks, key=lambda x: x.path):
        entries = list(api.list_repo_tree(REPO_ID, path_in_repo=c.path, repo_type="dataset", recursive=False))
        for e in sorted(entries, key=lambda x: x.path):
            if e.path.endswith(".parquet"):
                assert "/videos/" not in e.path and not e.path.endswith(".mp4")
                shards.append(e.path)
    return shards


def stride_indices(total: int, count: int) -> list[int]:
    """Select `count` evenly spaced indices in [0, total - 1]."""
    if count <= 0 or total <= 0:
        return []
    if count >= total:
        return list(range(total))
    if count == 1:
        return [0]
    return sorted({int(round(i * (total - 1) / (count - 1))) for i in range(count)})


def download_shard(repo_file: str, raw_parquet_dir: Path, max_retries: int = 5) -> Path:
    assert "/videos/" not in repo_file and not repo_file.startswith("videos/") and not repo_file.endswith(".mp4"), (
        f"Refusing to download video file: {repo_file}"
    )
    local_target = raw_parquet_dir / repo_file
    if local_target.exists() and local_target.stat().st_size > 0:
        return local_target
    for attempt in range(max_retries):
        try:
            downloaded = hf_hub_download(
                repo_id=REPO_ID,
                filename=repo_file,
                repo_type="dataset",
                local_dir=str(raw_parquet_dir),
            )
            return Path(downloaded)
        except Exception as exc:
            if attempt + 1 == max_retries:
                raise
            wait_s = min(60, 5 * (2**attempt))
            print(f"    [retry {attempt+1}/{max_retries}] {repo_file}: {exc} (sleeping {wait_s}s)")
            time.sleep(wait_s)
    raise RuntimeError(f"Unreachable download failure for {repo_file}")


def parse_high_level_state(hl_state: str, orig_to_canon: dict[str, str]) -> dict[str, Any]:
    """Parse initial symbolic predicates from observation.state.high_level_state."""
    on_map: dict[str, str] = {}
    on_table: set[str] = set()
    clear_set: set[str] = set()
    ori_map: dict[str, str] = {}
    cant_flip: list[list[str]] = []

    for line in hl_state.splitlines():
        s = line.strip()
        if not s.startswith("("):
            continue
        m = re.fullmatch(r"\(on\s+(\S+)\s+(\S+)\)", s)
        if m:
            b, below = m.groups()
            if b in orig_to_canon and below in orig_to_canon:
                on_map[orig_to_canon[b]] = orig_to_canon[below]
            continue
        m = re.fullmatch(r"\(on_table\s+(\S+)\s+\S+\)", s)
        if m:
            b = m.group(1)
            if b in orig_to_canon:
                on_table.add(orig_to_canon[b])
            continue
        m = re.fullmatch(r"\(clear\s+(\S+)\)", s)
        if m:
            b = m.group(1)
            if b in orig_to_canon:
                clear_set.add(orig_to_canon[b])
            continue
        m = re.fullmatch(r"\(ori_of\s+(\S+)\s+(o\d+)\)", s)
        if m:
            b, ori = m.groups()
            if b in orig_to_canon:
                ori_map[orig_to_canon[b]] = ori
            continue
        m = re.fullmatch(r"\(cant_flip\s+(\S+)\s+(\S+)\)", s)
        if m:
            b, raw_d = m.groups()
            if b in orig_to_canon:
                cant_flip.append([orig_to_canon[b], RAW_FLIP_DIR_MAP.get(raw_d, raw_d)])
            continue

    return {
        "on_map": on_map,
        "on_table": on_table,
        "clear_set": clear_set,
        "ori_map": ori_map,
        "cant_flip": sorted(cant_flip),
    }


def tokenize_sexpr(s: str) -> list[str]:
    return re.findall(r"\(|\)|[^\s()]+", s)


def parse_sexpr(tokens: list[str], pos: int = 0) -> tuple[Any, int]:
    if tokens[pos] != "(":
        return tokens[pos], pos + 1
    pos += 1
    out = []
    while pos < len(tokens) and tokens[pos] != ")":
        node, pos = parse_sexpr(tokens, pos)
        out.append(node)
    if pos >= len(tokens) or tokens[pos] != ")":
        raise ValueError("Unmatched '(' in PDDL S-expression")
    return out, pos + 1


def parse_pddl_goal(pddl_goal: str) -> list[Any]:
    tokens = tokenize_sexpr(pddl_goal.strip())
    ast, end = parse_sexpr(tokens, 0)
    if end != len(tokens):
        raise ValueError(f"Trailing tokens in PDDL goal: {pddl_goal}")
    if isinstance(ast, list) and ast and ast[0] == "and":
        return ast[1:]
    return [ast]


def format_goal_human(pddl_goal: str) -> str:
    conjuncts = parse_pddl_goal(pddl_goal)
    parts: list[str] = []
    for c in conjuncts:
        if not isinstance(c, list) or not c:
            continue
        op = c[0]
        if op == "on_table" and len(c) >= 2:
            parts.append(f"on_table({c[1]})")
        elif op == "on" and len(c) == 3:
            parts.append(f"on({c[1]}, {c[2]})")
        elif op == "clear" and len(c) == 2:
            parts.append(f"clear({c[1]})")
        elif op == "ori_of" and len(c) == 3:
            parts.append(f"ori_of({c[1]})={format_ori(c[2])}")
        elif op == "or":
            ori_blocks = {sub[1] for sub in c[1:] if isinstance(sub, list) and len(sub) == 3 and sub[0] == "ori_of"}
            if len(ori_blocks) == 1:
                blk = next(iter(ori_blocks))
                oris = [format_ori(sub[2]) for sub in c[1:]]
                parts.append(f"ori_of({blk}) in {{{', '.join(oris)}}}")
            else:
                parts.append(str(c))
        else:
            parts.append(str(c))
    return "Arrange blocks so " + "; ".join(parts)


def format_serialized_prompt(
    pddl_goal: str,
    blocks: dict[str, dict[str, Any]],
    workspace: dict[str, float],
    block_size: float,
) -> str:
    goal_line = format_goal_human(pddl_goal)
    compact_pddl = " ".join(pddl_goal.split())
    ws_line = (
        f"Workspace: x in [{workspace['x_min']:.2f}, {workspace['x_max']:.2f}], "
        f"y in [{workspace['y_min']:.2f}, {workspace['y_max']:.2f}], "
        f"block_size={block_size:.3f}m"
    )
    lines = [
        f"Goal: {goal_line}",
        f"PDDL: {compact_pddl}",
        ws_line,
        "Blocks:",
    ]
    for bname in sorted(blocks.keys()):
        b = blocks[bname]
        x, y, z = b["pos"]
        ori_str = format_ori(b["ori"]) if b.get("ori") else "unknown"
        rel = f"on={b['on']}" if b.get("on") else "on_table"
        clear_str = "clear=True" if b["clear"] else f"clear=False (blocked_by={b['blocked_by']})"
        lines.append(
            f"- {bname}: pos=({x:.3f}, {y:.3f}, {z:.3f}), ori={ori_str}, {rel}, {clear_str}"
        )
    return "\n".join(lines)


def extract_episodes_from_shard(
    shard_path: Path,
    subset: str,
    min_steps: int,
    max_steps: int,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    stats: Counter[str] = Counter()
    pf = pq.ParquetFile(shard_path)
    all_cols = [f.name for f in pf.schema_arrow]
    pose_cols = [c for c in all_cols if c.startswith("observation.state.object_pose.block_")]
    base_cols = [
        "episode_index",
        "frame_index",
        "is_episode_successful",
        "source_problem",
        "instance_id",
        "scene_id",
        "pddl_goal",
        "block_variable_map",
        "observation.state.cube_scale",
        "observation.state.high_level_state",
        "action.high_level_action",
        "action.high_level_args",
        "action.is_valid",
    ]
    read_cols = [c for c in base_cols if c in all_cols] + pose_cols
    df = pq.read_table(shard_path, columns=read_cols).to_pandas()

    episodes: list[dict[str, Any]] = []
    for ep_id, g in df.groupby("episode_index", sort=True):
        stats["total_seen"] += 1
        g = g.reset_index(drop=True)
        if not bool(g["is_episode_successful"].iloc[-1]):
            stats["dropped_unsuccessful"] += 1
            continue

        pddl_goal = str(g["pddl_goal"].iloc[0]).strip()
        bvm_raw = str(g["block_variable_map"].iloc[0]).strip() if "block_variable_map" in g.columns else ""
        if not pddl_goal:
            stats["dropped_missing_meta"] += 1
            continue

        hl0 = str(g["observation.state.high_level_state"].iloc[0])
        if bvm_raw and bvm_raw not in ("{}", "None", "nan"):
            bvm = json.loads(bvm_raw)
        else:
            # Official Val/Test splits do not glyph-swap; construct identity map from blocks in high_level_state
            hl_blocks: set[str] = set()
            for line in hl0.splitlines():
                s = line.strip()
                m = re.fullmatch(r"\((?:on|on_table|clear|ori_of)\s+(block_[a-zA-Z0-9_]+)(?:\s+(\S+))?\)", s)
                if m:
                    hl_blocks.add(m.group(1))
                    if m.group(2) and m.group(2).startswith("block_"):
                        hl_blocks.add(m.group(2))
            bvm = {
                b: {
                    "from": b,
                    "pose_column": f"observation.state.object_pose.{b}",
                    "kind": "unknown",
                }
                for b in sorted(hl_blocks)
                if f"observation.state.object_pose.{b}" in all_cols
            }
            if not bvm:
                stats["dropped_missing_meta"] += 1
                continue
        orig_to_canon = {v["from"]: k for k, v in bvm.items()}

        active = g[g["action.is_valid"] == True].reset_index(drop=True)  # noqa: E712
        if len(active) == 0:
            stats["dropped_no_active_frames"] += 1
            continue

        hl_acts = active["action.high_level_action"].astype(str).tolist()
        hl_args = active["action.high_level_args"].astype(str).tolist()
        raw_segs: list[tuple[int, int, str, str]] = []
        seg_start = 0
        for i in range(1, len(hl_acts)):
            if (hl_acts[i], hl_args[i]) != (hl_acts[i - 1], hl_args[i - 1]):
                raw_segs.append((seg_start, i - 1, hl_acts[i - 1], hl_args[i - 1]))
                seg_start = i
        raw_segs.append((seg_start, len(hl_acts) - 1, hl_acts[-1], hl_args[-1]))

        segs = [s for s in raw_segs if s[2].lower() not in ("", "init", "done", "none", "nan")]
        num_steps = len(segs)
        if num_steps < min_steps or num_steps > max_steps:
            stats["dropped_length"] += 1
            continue

        sym0 = parse_high_level_state(hl0, orig_to_canon)

        blocked_by: dict[str, str] = {}
        for upper, lower in sym0["on_map"].items():
            blocked_by[lower] = upper

        blocks: dict[str, dict[str, Any]] = {}
        all_xs: list[float] = []
        all_ys: list[float] = []
        missing_pose = False
        for canon_name, info in bvm.items():
            pcol = info["pose_column"]
            if pcol not in g.columns:
                missing_pose = True
                break
            pose = g[pcol].iloc[0]
            if pose is None or np.isnan(pose[0]) or np.isnan(pose[1]) or np.isnan(pose[2]):
                missing_pose = True
                break
            pos = [round(float(pose[0]), 3), round(float(pose[1]), 3), round(float(pose[2]), 3)]
            all_xs.append(pos[0])
            all_ys.append(pos[1])
            ori = sym0["ori_map"].get(canon_name)
            ori_meta = ORI_FACES.get(ori, {}) if ori else {}
            on_parent = sym0["on_map"].get(canon_name)
            is_on_table = (canon_name in sym0["on_table"]) or (on_parent is None)
            is_clear = canon_name not in blocked_by
            blocks[canon_name] = {
                "pos": pos,
                "ori": ori,
                "up_face": ori_meta.get("up"),
                "front_face": ori_meta.get("front"),
                "top_align": ori_meta.get("align"),
                "on": on_parent,
                "on_table": is_on_table,
                "clear": is_clear,
                "blocked_by": blocked_by.get(canon_name),
                "kind": info.get("kind", "unknown"),
            }
        if missing_pose:
            stats["dropped_missing_pose"] += 1
            continue

        actions: list[dict[str, Any]] = []
        unsupported_action = False
        for seg_idx, (s_idx, e_idx, act, args_s) in enumerate(segs):
            try:
                args = json.loads(args_s)
            except Exception:
                stats[f"dropped_bad_json:{act}"] += 1
                unsupported_action = True
                break
            if not isinstance(args, list) or len(args) < 3:
                unsupported_action = True
                break

            orig_blk = args[1]
            if orig_blk not in orig_to_canon:
                unsupported_action = True
                break
            canon_blk = orig_to_canon[orig_blk]
            pcol = bvm[canon_blk]["pose_column"]

            if seg_idx + 1 < len(segs):
                settle_row = active.iloc[segs[seg_idx + 1][0]]
            else:
                settle_row = g.iloc[-1]

            if act == "pnp_table_block":
                orig_dst = args[2]
                if orig_dst not in orig_to_canon:
                    unsupported_action = True
                    break
                actions.append({"skill": "stack", "block": canon_blk, "on": orig_to_canon[orig_dst]})
            elif act == "pnp_block_block":
                orig_dst = args[3]
                if orig_dst not in orig_to_canon:
                    unsupported_action = True
                    break
                actions.append({"skill": "stack", "block": canon_blk, "on": orig_to_canon[orig_dst]})
            elif act in ("pnp_block_table", "pnp_table_table", "move_to_side"):
                settled_pose = settle_row[pcol]
                tx = round(float(settled_pose[0]), 3)
                ty = round(float(settled_pose[1]), 3)
                all_xs.append(tx)
                all_ys.append(ty)
                actions.append({"skill": "place_on_table", "block": canon_blk, "target_xy": [tx, ty]})
            elif act == "reorient":
                raw_dir = args[2]
                if raw_dir not in RAW_FLIP_DIR_MAP:
                    unsupported_action = True
                    break
                actions.append({"skill": "flip", "block": canon_blk, "direction": RAW_FLIP_DIR_MAP[raw_dir]})
            elif act == "rotate":
                raw_dir = args[2]
                if raw_dir not in ("cw", "ccw"):
                    unsupported_action = True
                    break
                actions.append({"skill": "rotate", "block": canon_blk, "direction": raw_dir})
            else:
                stats[f"dropped_unknown_action:{act}"] += 1
                unsupported_action = True
                break

        if unsupported_action:
            stats["dropped_unsupported_action"] += 1
            continue

        block_size = round(float(g["observation.state.cube_scale"].iloc[0]), 4)
        workspace = {
            "x_min": round(min(0.35, min(all_xs) - 0.02), 2),
            "x_max": round(max(0.68, max(all_xs) + 0.02), 2),
            "y_min": round(min(-0.33, min(all_ys) - 0.02), 2),
            "y_max": round(max(0.33, max(all_ys) + 0.02), 2),
        }

        has_flip = any(a["skill"] == "flip" for a in actions)
        has_rotate = any(a["skill"] == "rotate" for a in actions)
        has_reorient = has_flip or has_rotate
        serialized_state = format_serialized_prompt(pddl_goal, blocks, workspace, block_size)

        ep_record = {
            "subset": subset,
            "shard": shard_path.name,
            "episode_uid": f"{subset}::ep_{int(ep_id)}",
            "episode_index": int(ep_id),
            "source_problem": str(g["source_problem"].iloc[0]),
            "instance_id": int(g["instance_id"].iloc[0]),
            "scene_id": str(g["scene_id"].iloc[0]),
            "num_skill_steps": len(actions),
            "has_reorient": has_reorient,
            "has_flip": has_flip,
            "has_rotate": has_rotate,
            "pddl_goal": pddl_goal,
            "initial_state": {
                "blocks": blocks,
                "workspace": workspace,
                "block_size": block_size,
                "cant_flip": sym0["cant_flip"],
            },
            "serialized_state": serialized_state,
            "expert_plan": actions,
            "raw_hl_actions": [s[2] for s in segs],
        }
        episodes.append(ep_record)
        stats["kept"] += 1

    return episodes, stats


def process_shard_cached(
    repo_file: str,
    subset: str,
    raw_parquet_dir: Path,
    cache_dir: Path,
    min_steps: int,
    max_steps: int,
    delete_parquet: bool,
) -> tuple[str, list[dict[str, Any]], dict[str, int]]:
    """Download + extract a shard with atomic JSON cache so interrupted runs resume instantly."""
    safe_key = f"{subset.replace('/', '_')}__{Path(repo_file).stem}__s{min_steps}_{max_steps}__v2.json"
    cache_path = cache_dir / safe_key
    if cache_path.exists():
        data = json.loads(cache_path.read_text())
        return repo_file, data["episodes"], data["stats"]

    local_p = download_shard(repo_file, raw_parquet_dir)
    eps, st = extract_episodes_from_shard(local_p, subset, min_steps, max_steps)
    st_dict = dict(st)

    tmp_path = cache_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps({"episodes": eps, "stats": st_dict}))
    tmp_path.replace(cache_path)

    if delete_parquet and local_p.exists():
        local_p.unlink()

    return repo_file, eps, st_dict


def balanced_downsample_by_problem(episodes: list[dict[str, Any]], target: int) -> list[dict[str, Any]]:
    """Deterministically select up to `target` episodes round-robin across source_problem for max diversity."""
    if len(episodes) <= target:
        return episodes
    by_prob: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        by_prob[ep["source_problem"]].append(ep)
    prob_keys = sorted(by_prob.keys())
    for k in prob_keys:
        by_prob[k].sort(key=lambda x: (x["subset"], x["episode_index"]))

    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < target:
        added_any = False
        for k in prob_keys:
            if round_idx < len(by_prob[k]):
                selected.append(by_prob[k][round_idx])
                added_any = True
                if len(selected) >= target:
                    break
        if not added_any:
            break
        round_idx += 1
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 1 (Scaled): Multi-split resumable ToyBlocks extractor.")
    parser.add_argument("--split", choices=["train", "val", "test_ood"], default="train")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--summary-path", type=Path, default=None)
    parser.add_argument("--min-steps", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--easy-shards", type=int, default=45)
    parser.add_argument("--medium-shards", type=int, default=110)
    parser.add_argument("--hard-shards", type=int, default=90)
    parser.add_argument("--target-no-reorient", type=int, default=2600)
    parser.add_argument("--target-reorient", type=int, default=1400)
    parser.add_argument("--workers", type=int, default=3, help="Gentle parallel shard workers")
    parser.add_argument("--delete-parquet", action="store_true", help="Delete raw parquet after caching extracted episodes")
    args = parser.parse_args()

    raw_parquet_dir = args.data_root / "raw_parquet"
    inter_dir = args.data_root / "intermediate"
    cache_dir = inter_dir / "shard_cache"
    raw_parquet_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    summary_path = args.summary_path or Path(f"reports/extract_{args.split}_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    easy_sub, med_sub, hard_sub = SPLIT_SUBSETS[args.split]
    subset_plan = [
        (easy_sub, args.easy_shards),
        (med_sub, args.medium_shards),
        (hard_sub, args.hard_shards),
    ]

    api = HfApi()
    all_extracted: list[dict[str, Any]] = []
    subset_stats: dict[str, Any] = {}

    t0 = time.time()
    for subset, n_shards in subset_plan:
        if n_shards <= 0:
            continue
        print(f"\n[{args.split}] Listing shards for {subset} ...")
        shards = list_subset_shards(api, subset)
        idxs = stride_indices(len(shards), n_shards)
        chosen = [shards[i] for i in idxs]
        print(f"  Total shards: {len(shards)} | processing {len(chosen)} stride-sampled shards (workers={args.workers}) ...")

        agg_stats: Counter[str] = Counter()
        sub_eps: list[dict[str, Any]] = []
        done_count = 0

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    process_shard_cached,
                    repo_file,
                    subset,
                    raw_parquet_dir,
                    cache_dir,
                    args.min_steps,
                    args.max_steps,
                    args.delete_parquet,
                )
                for repo_file in chosen
            ]
            for fut in as_completed(futs):
                repo_file, eps, st_dict = fut.result()
                sub_eps.extend(eps)
                agg_stats.update(st_dict)
                done_count += 1
                if done_count % 10 == 0 or done_count == len(chosen):
                    re_cnt = sum(1 for e in sub_eps if e["has_reorient"])
                    rot_cnt = sum(1 for e in sub_eps if e["has_rotate"])
                    print(
                        f"    [{done_count}/{len(chosen)}] cum_kept={len(sub_eps)} "
                        f"(reorient={re_cnt}, rotate={rot_cnt}, elapsed={time.time()-t0:.0f}s)",
                        flush=True,
                    )

        sub_eps.sort(key=lambda x: x["episode_index"])
        all_extracted.extend(sub_eps)
        subset_stats[subset] = {
            "total_shards_in_repo": len(shards),
            "shards_processed": len(chosen),
            "counts": dict(agg_stats),
            "kept_reorient": sum(1 for e in sub_eps if e["has_reorient"]),
            "kept_no_reorient": sum(1 for e in sub_eps if not e["has_reorient"]),
            "kept_rotate": sum(1 for e in sub_eps if e["has_rotate"]),
            "unique_source_problems": len({e["source_problem"] for e in sub_eps}),
        }

    # Deduplicate by episode_uid just in case
    dedup = {e["episode_uid"]: e for e in all_extracted}
    all_extracted = sorted(dedup.values(), key=lambda x: (x["subset"], x["episode_index"]))

    pool_path = inter_dir / f"{args.split}_clean_episodes_pool.jsonl"
    with open(pool_path, "w") as f:
        for ep in all_extracted:
            f.write(json.dumps(ep) + "\n")

    reorient_eps = [e for e in all_extracted if e["has_reorient"]]
    no_reorient_eps = [e for e in all_extracted if not e["has_reorient"]]

    sel_reorient = balanced_downsample_by_problem(reorient_eps, args.target_reorient)
    effective_no_reorient_target = args.target_no_reorient
    if sel_reorient:
        # Keep no_reorient at most ~2.0x reorient so reorient share stays ~33-40%
        effective_no_reorient_target = min(args.target_no_reorient, int(round(len(sel_reorient) * 2.0)))
    sel_no_reorient = balanced_downsample_by_problem(no_reorient_eps, effective_no_reorient_target)

    final_eps = sorted(sel_no_reorient + sel_reorient, key=lambda x: (x["subset"], x["episode_index"]))
    out_path = inter_dir / f"{args.split}_clean_episodes.jsonl"
    with open(out_path, "w") as f:
        for ep in final_eps:
            f.write(json.dumps(ep) + "\n")

    step_hist = Counter(e["num_skill_steps"] for e in final_eps)
    skill_counts = Counter(a["skill"] for e in final_eps for a in e["expert_plan"])
    flip_dirs = Counter(a["direction"] for e in final_eps for a in e["expert_plan"] if a["skill"] == "flip")
    rot_dirs = Counter(a["direction"] for e in final_eps for a in e["expert_plan"] if a["skill"] == "rotate")
    mp4_count = len(list(args.data_root.rglob("*.mp4")))

    summary = {
        "split": args.split,
        "elapsed_seconds": round(time.time() - t0, 1),
        "pool_path": str(pool_path),
        "clean_episodes_path": str(out_path),
        "mp4_files_on_disk": mp4_count,
        "pool_totals": {
            "total": len(all_extracted),
            "reorient": len(reorient_eps),
            "no_reorient": len(no_reorient_eps),
            "has_rotate_episodes": sum(1 for e in all_extracted if e["has_rotate"]),
        },
        "final_totals": {
            "total": len(final_eps),
            "reorient": len(sel_reorient),
            "no_reorient": len(sel_no_reorient),
            "reorient_ratio": round(len(sel_reorient) / len(final_eps), 4) if final_eps else 0.0,
            "has_flip_episodes": sum(1 for e in final_eps if e["has_flip"]),
            "has_rotate_episodes": sum(1 for e in final_eps if e["has_rotate"]),
            "unique_source_problems": len({e["source_problem"] for e in final_eps}),
            "avg_blocks": round(float(np.mean([len(e["initial_state"]["blocks"]) for e in final_eps])), 2) if final_eps else 0.0,
        },
        "step_histogram": {str(k): v for k, v in sorted(step_hist.items())},
        "skill_counts": dict(skill_counts.most_common()),
        "flip_direction_counts": dict(flip_dirs.most_common()),
        "rotate_direction_counts": dict(rot_dirs.most_common()),
        "subset_stats": subset_stats,
    }

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== [{args.split}] Extraction Complete ({summary['elapsed_seconds']}s) ===")
    print(json.dumps(summary["final_totals"], indent=2))
    print("Step histogram:", summary["step_histogram"])
    print("Skill counts:", summary["skill_counts"])
    print("Flip dirs:", summary["flip_direction_counts"], "| Rotate dirs:", summary["rotate_direction_counts"])
    print(f"mp4 files under {args.data_root}: {mp4_count}")
    print(f"Saved {out_path} and {summary_path}")


if __name__ == "__main__":
    main()
