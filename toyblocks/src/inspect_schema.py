#!/usr/bin/env python3
"""Part 0: Live schema discovery & smoke inspection for allenai/toyblocks-data.

Strictly downloads only selected meta/* files and 1 data/*.parquet shard per
requested subset into /mnt/ssd/data/toyblocks/, NEVER any videos/*.mp4 files.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Ensure HuggingFace cache stays on SSD rather than /
os.environ.setdefault("HF_HOME", "/mnt/ssd/data/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "allenai/toyblocks-data"
DEFAULT_DATA_ROOT = Path("/mnt/ssd/data/toyblocks")
DEFAULT_REPORT_PATH = Path("reports/schema_report.json")
DEFAULT_SUBSETS = ["Easy/Train/Easy_Train", "Hard/Train/Hard_Train"]


def to_jsonable(obj: Any, max_list: int = 12, max_str: int = 400) -> Any:
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return round(float(obj), 6)
    if isinstance(obj, np.ndarray):
        lst = obj.tolist()
        if len(lst) > max_list:
            return [to_jsonable(x, max_list, max_str) for x in lst[:max_list]] + [
                f"...({len(lst)} total)"
            ]
        return [to_jsonable(x, max_list, max_str) for x in lst]
    if isinstance(obj, bytes):
        return f"<bytes len={len(obj)}>"
    if isinstance(obj, str):
        return obj if len(obj) <= max_str else obj[:max_str] + f"...({len(obj)} chars)"
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, max_list, max_str) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        if len(obj) > max_list:
            return [to_jsonable(x, max_list, max_str) for x in obj[:max_list]] + [
                f"...({len(obj)} total)"
            ]
        return [to_jsonable(x, max_list, max_str) for x in obj]
    return str(obj)


def parse_pddl_predicates(pddl_str: str) -> tuple[list[str], bool]:
    """Return (leaf_predicates, has_or_disjunction) for a PDDL expression."""
    if not pddl_str or not isinstance(pddl_str, str):
        return [], False
    tokens = re.findall(r"\(\s*([a-zA-Z0-9_\-]+)", pddl_str)
    has_or = any(t.lower() == "or" for t in tokens)
    ignore = {"and", "or", "not", "forall", "exists", "imply"}
    return [t for t in tokens if t.lower() not in ignore], has_or


def safe_download(repo_file: str, local_dir: Path) -> Path:
    assert "/videos/" not in repo_file and not repo_file.startswith("videos/") and not repo_file.endswith(".mp4"), (
        f"Refusing to download video file: {repo_file}"
    )
    downloaded = hf_hub_download(
        repo_id=REPO_ID,
        filename=repo_file,
        repo_type="dataset",
        local_dir=str(local_dir),
    )
    return Path(downloaded)


def summarize_parquet_schema(path: Path) -> dict[str, Any]:
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    cols = [{"name": field.name, "type": str(field.type)} for field in schema]
    return {
        "path": str(path),
        "num_rows": pf.metadata.num_rows,
        "num_row_groups": pf.metadata.num_row_groups,
        "file_size_mb": round(path.stat().st_size / (1024 * 1024), 3),
        "num_columns": len(cols),
        "columns": cols,
    }


def inspect_subset(api: HfApi, subset: str, data_root: Path, shard_index: int) -> dict[str, Any]:
    print(f"\n=== Inspecting subset: {subset} ===")
    raw_meta_dir = data_root / "raw_meta"
    raw_parquet_dir = data_root / "raw_parquet"

    # List meta/ top-level entries for this subset
    meta_entries = list(api.list_repo_tree(REPO_ID, path_in_repo=f"{subset}/meta", repo_type="dataset", recursive=False))
    meta_files: list[str] = []
    meta_ep_parquets: list[str] = []
    for e in meta_entries:
        if getattr(e, "size", None) is not None:
            meta_files.append(e.path)
        elif e.path.endswith("/episodes"):
            ep_chunks = list(api.list_repo_tree(REPO_ID, path_in_repo=e.path, repo_type="dataset", recursive=False))
            ep_chunk_dirs = sorted(c.path for c in ep_chunks)
            if ep_chunk_dirs:
                first_ep = list(api.list_repo_tree(REPO_ID, path_in_repo=ep_chunk_dirs[0], repo_type="dataset", recursive=False))
                meta_ep_parquets = sorted(x.path for x in first_ep if x.path.endswith(".parquet"))
    meta_files = sorted(meta_files)

    # Only download lightweight meta files (info.json, tasks.parquet, stats.json if small) + 1 episode meta parquet
    meta_to_download = [
        f for f in meta_files
        if f.endswith(("info.json", "tasks.parquet"))
    ]
    if meta_ep_parquets:
        meta_to_download.append(meta_ep_parquets[0])

    # List data/ chunks (non-recursive) and first chunk's parquets
    data_chunks = list(api.list_repo_tree(REPO_ID, path_in_repo=f"{subset}/data", repo_type="dataset", recursive=False))
    data_chunk_paths = sorted(c.path for c in data_chunks)
    first_chunk_entries = list(
        api.list_repo_tree(REPO_ID, path_in_repo=data_chunk_paths[0], repo_type="dataset", recursive=False)
    )
    data_files = sorted(e.path for e in first_chunk_entries if e.path.endswith(".parquet"))
    shard_file = data_files[min(shard_index, len(data_files) - 1)]

    print(
        f"  meta files: {len(meta_files)} | data chunks: {len(data_chunk_paths)} | "
        f"parquets in {data_chunk_paths[0]}: {len(data_files)} | downloading shard: {shard_file}"
    )

    downloaded_meta: dict[str, Path] = {}
    for mf in meta_to_download:
        downloaded_meta[mf] = safe_download(mf, raw_meta_dir)
    shard_path = safe_download(shard_file, raw_parquet_dir)

    info_json = None
    for k, p in downloaded_meta.items():
        if k.endswith("info.json"):
            with open(p) as f:
                info_json = json.load(f)

    tasks_summary = None
    tasks_map: dict[int, str] = {}
    for k, p in downloaded_meta.items():
        if k.endswith("tasks.parquet"):
            tasks_summary = summarize_parquet_schema(p)
            tdf = pq.read_table(p).to_pandas()
            tasks_summary["sample_rows"] = to_jsonable(tdf.head(10).to_dict(orient="records"))
            tasks_summary["index_sample"] = to_jsonable(tdf.index[:10].tolist())
            if "task_index" in tdf.columns:
                text_col = next((c for c in tdf.columns if c != "task_index"), None)
                if text_col is not None:
                    tasks_map = dict(zip(tdf["task_index"].tolist(), tdf[text_col].astype(str).tolist()))
                else:
                    tasks_map = dict(zip(tdf["task_index"].tolist(), tdf.index.astype(str).tolist()))

    ep_meta_summary = None
    if meta_ep_parquets:
        ep_p = downloaded_meta[meta_ep_parquets[0]]
        ep_meta_summary = summarize_parquet_schema(ep_p)
        ep_df = pq.read_table(ep_p).to_pandas()
        ep_meta_summary["sample_rows"] = to_jsonable(ep_df.head(2).to_dict(orient="records"))

    shard_summary = summarize_parquet_schema(shard_path)
    pf = pq.ParquetFile(shard_path)
    all_cols = [field.name for field in pf.schema_arrow]

    # Select only non-heavy columns (skip robot.poses.* / wrenches / joint arrays to read fast)
    object_pose_cols = [c for c in all_cols if c.startswith("observation.state.object_pose.")]
    ori_table_cols = [c for c in all_cols if "ori" in c.lower() or "orient" in c.lower()]
    meta_and_text_cols = [
        c for c in all_cols
        if c in {
            "episode_index", "frame_index", "timestamp", "task_index",
            "is_first", "is_last", "is_episode_successful", "error",
            "pddl_goal", "source_problem", "instance_id", "scene_id", "robot_id",
            "glyph_map", "block_variable_map",
            "observation.state.cube_scale", "observation.state.high_level_state",
            "action.high_level_action", "action.high_level_args",
            "action.low_level_action", "action.is_valid",
            "goal.action", "goal.action_secondary",
        }
        or "ori" in c.lower()
        or "glyph" in c.lower()
        or "block_variable" in c.lower()
        or "pddl" in c.lower()
    ]
    read_cols = sorted(set(meta_and_text_cols + object_pose_cols[:6]))
    df = pq.read_table(shard_path, columns=read_cols).to_pandas()

    predicate_counts: Counter[str] = Counter()
    or_goal_episodes = 0
    pddl_goal_samples: list[str] = []
    hl_action_counts: Counter[str] = Counter()
    goal_action_counts: Counter[str] = Counter()
    reorient_primitives: Counter[str] = Counter()
    reorient_transitions: dict[str, set[tuple[str, str]]] = defaultdict(set)
    hl_step_hist: Counter[int] = Counter()
    hl_non_done_step_hist: Counter[int] = Counter()
    ep_success_counts: Counter[str] = Counter()
    glyph_map_nonempty = 0
    block_var_map_nonempty = 0
    has_reorient_counts: Counter[bool] = Counter()
    le6_counts = {"total": 0, "no_reorient": 0, "with_reorient": 0}
    sample_episodes: list[dict[str, Any]] = []
    reorient_sample_episodes: list[dict[str, Any]] = []

    for ep_id, g in df.groupby("episode_index", sort=True):
        ep_id_int = int(ep_id)
        succ = bool(g["is_episode_successful"].iloc[-1]) if "is_episode_successful" in g.columns else None
        ep_success_counts[str(succ)] += 1

        pddl_val = str(g["pddl_goal"].iloc[0]) if "pddl_goal" in g.columns else ""
        preds, has_or = parse_pddl_predicates(pddl_val)
        for p in preds:
            predicate_counts[p] += 1
        if has_or:
            or_goal_episodes += 1
        if len(pddl_goal_samples) < 6 and pddl_val not in pddl_goal_samples:
            pddl_goal_samples.append(pddl_val)

        if "glyph_map" in g.columns and str(g["glyph_map"].iloc[0]).strip() not in ("", "{}", "None", "nan"):
            glyph_map_nonempty += 1
        if "block_variable_map" in g.columns and str(g["block_variable_map"].iloc[0]).strip() not in ("", "{}", "None", "nan"):
            block_var_map_nonempty += 1

        active = g[g["action.is_valid"] == True] if "action.is_valid" in g.columns else g  # noqa: E712

        # Segment by (action.high_level_action, action.high_level_args)
        hl_seq: list[tuple[str, str]] = []
        if "action.high_level_action" in active.columns:
            acts = active["action.high_level_action"].astype(str).tolist()
            args_list = (
                active["action.high_level_args"].astype(str).tolist()
                if "action.high_level_args" in active.columns
                else [""] * len(acts)
            )
            prev = None
            for act, a_str in zip(acts, args_list):
                cur = (act, a_str)
                if cur != prev and act.lower() not in ("", "none", "nan"):
                    hl_seq.append(cur)
                    hl_action_counts[act] += 1
                    prev = cur
                    if any(k in act.lower() or k in a_str.lower() for k in ("flip", "rot", "reorient")):
                        try:
                            parsed = json.loads(a_str)
                        except Exception:
                            parsed = a_str
                        # Look for orientation tokens like o0..o23 in parsed args
                        if isinstance(parsed, list):
                            oris = [x for x in parsed if isinstance(x, str) and re.fullmatch(r"o\d+", x)]
                            prim = act
                            for x in parsed:
                                if isinstance(x, str) and any(k in x.lower() for k in ("flip", "rot", "cw", "ccw")):
                                    prim = f"{act}:{x}"
                                    break
                            reorient_primitives[prim] += 1
                            if len(oris) >= 2:
                                reorient_transitions[prim].add((oris[0], oris[1]))
                        else:
                            reorient_primitives[act] += 1

        hl_non_done = [s for s in hl_seq if s[0].lower() != "done"]
        hl_step_hist[len(hl_seq)] += 1
        hl_non_done_step_hist[len(hl_non_done)] += 1

        ga_seq: list[str] = []
        if "goal.action" in active.columns:
            prev_ga = None
            for val in active["goal.action"].astype(str).tolist():
                if val != prev_ga and val.lower() not in ("", "none", "nan"):
                    ga_seq.append(val)
                    goal_action_counts[val] += 1
                    prev_ga = val

        has_reorient = any(
            any(k in s[0].lower() or k in s[1].lower() for k in ("flip", "rot", "reorient"))
            for s in hl_non_done
        )
        has_reorient_counts[has_reorient] += 1

        if 2 <= len(hl_non_done) <= 6:
            le6_counts["total"] += 1
            if has_reorient:
                le6_counts["with_reorient"] += 1
            else:
                le6_counts["no_reorient"] += 1

        def build_sample() -> dict[str, Any]:
            first = g.iloc[0]
            last = g.iloc[-1]
            return {
                "episode_index": ep_id_int,
                "num_frames": len(g),
                "num_valid_frames": len(active),
                "is_episode_successful": succ,
                "source_problem": str(first["source_problem"]) if "source_problem" in g.columns else None,
                "instance_id": int(first["instance_id"]) if "instance_id" in g.columns else None,
                "scene_id": str(first["scene_id"]) if "scene_id" in g.columns else None,
                "cube_scale": to_jsonable(first["observation.state.cube_scale"]) if "observation.state.cube_scale" in g.columns else None,
                "glyph_map": to_jsonable(first["glyph_map"], max_str=1000) if "glyph_map" in g.columns else None,
                "block_variable_map": to_jsonable(first["block_variable_map"], max_str=1000) if "block_variable_map" in g.columns else None,
                "pddl_goal": pddl_val,
                "initial_high_level_state": str(first["observation.state.high_level_state"]) if "observation.state.high_level_state" in g.columns else None,
                "final_high_level_state": str(last["observation.state.high_level_state"]) if "observation.state.high_level_state" in g.columns else None,
                "hl_action_sequence": hl_seq,
                "goal_action_sequence": ga_seq,
                "sample_object_poses_first": {
                    c: to_jsonable(first[c]) for c in object_pose_cols[:4] if c in g.columns
                },
                "extra_ori_cols_first": {
                    c: to_jsonable(first[c], max_str=500) for c in ori_table_cols if c in g.columns
                },
            }

        if len(sample_episodes) < 2:
            sample_episodes.append(build_sample())
        elif has_reorient and len(reorient_sample_episodes) < 2:
            reorient_sample_episodes.append(build_sample())

    num_eps = len(df["episode_index"].unique())
    print(f"  Episodes in shard: {num_eps} | <=6 steps (excl done): {le6_counts}")
    print(f"  High-level actions: {dict(hl_action_counts.most_common())}")
    print(f"  Reorient primitives: {dict(reorient_primitives.most_common())}")
    print(f"  HL non-done step hist: {dict(sorted(hl_non_done_step_hist.items()))}")
    print(f"  PDDL predicates: {dict(predicate_counts.most_common())} | episodes with (or ...): {or_goal_episodes}/{num_eps}")
    print(f"  glyph_map non-empty: {glyph_map_nonempty}/{num_eps} | block_variable_map non-empty: {block_var_map_nonempty}/{num_eps}")

    return {
        "subset": subset,
        "meta_files": meta_files,
        "data_chunk_count": len(data_chunk_paths),
        "first_chunk_parquet_count": len(data_files),
        "downloaded_shard": shard_file,
        "info_json_summary": {
            "total_episodes": info_json.get("total_episodes"),
            "total_frames": info_json.get("total_frames"),
            "fps": info_json.get("fps"),
            "chunks_size": info_json.get("chunks_size"),
            "feature_count": len(info_json.get("features", {})),
        } if info_json else None,
        "tasks_parquet_summary": tasks_summary,
        "episodes_meta_summary": ep_meta_summary,
        "data_shard_summary": {
            **shard_summary,
            "object_pose_columns": object_pose_cols,
            "ori_related_columns": ori_table_cols,
        },
        "shard_analysis": {
            "num_episodes": num_eps,
            "episode_success_counts": dict(ep_success_counts),
            "has_reorient_counts": {str(k): v for k, v in has_reorient_counts.items()},
            "steps_2_to_6_counts": le6_counts,
            "pddl_predicate_counts": dict(predicate_counts.most_common()),
            "episodes_with_or_in_goal": or_goal_episodes,
            "pddl_goal_samples": pddl_goal_samples,
            "high_level_action_counts": dict(hl_action_counts.most_common()),
            "goal_action_counts": dict(goal_action_counts.most_common()),
            "reorient_primitive_counts": dict(reorient_primitives.most_common()),
            "reorient_transition_counts": {k: len(v) for k, v in reorient_transitions.items()},
            "reorient_transition_samples": {
                k: sorted(list(v))[:10] for k, v in reorient_transitions.items()
            },
            "hl_step_length_histogram": {str(k): v for k, v in sorted(hl_step_hist.items())},
            "hl_non_done_step_length_histogram": {str(k): v for k, v in sorted(hl_non_done_step_hist.items())},
            "glyph_map_nonempty_episodes": glyph_map_nonempty,
            "block_variable_map_nonempty_episodes": block_var_map_nonempty,
        },
        "sample_episodes": sample_episodes,
        "reorient_sample_episodes": reorient_sample_episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect allenai/toyblocks-data schema (Part 0).")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--subsets", nargs="+", default=DEFAULT_SUBSETS)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()

    (args.data_root / "raw_meta").mkdir(parents=True, exist_ok=True)
    (args.data_root / "raw_parquet").mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    subset_reports = {}
    for subset in args.subsets:
        subset_reports[subset] = inspect_subset(api, subset, args.data_root, args.shard_index)

    mp4_files = list(args.data_root.rglob("*.mp4"))
    report = {
        "repo_id": REPO_ID,
        "data_root": str(args.data_root),
        "mp4_files_on_disk": len(mp4_files),
        "subsets": subset_reports,
    }
    with open(args.report, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n[Part 0] Done! Saved {args.report} | mp4 files under {args.data_root}: {len(mp4_files)}")


if __name__ == "__main__":
    main()
