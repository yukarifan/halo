#!/usr/bin/env python3
"""Unbiased stratified real-physics Isaac Lab + cuRobo evaluation of Gemma 4 E2B plans
on held-out unseen-block `test_ood` episodes.

Runs N stratified episodes across Easy / Medium / Hard (deterministic stride, zero cherry-picking:
includes whatever plans Gemma 4 produced, whether symbolic success or failure!).
Executes each plan on the simulated Franka DROID robot arm (no video rendering for speed).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_test_ood_to_pddl import episode_to_pddl


def select_stratified(episodes: list[dict[str, Any]], per_subset: int) -> list[dict[str, Any]]:
    """Deterministic evenly-spaced stride per subset (Easy / Medium / Hard) — zero cherry-picking."""
    by_sub: dict[str, list[dict[str, Any]]] = {}
    for ep in episodes:
        by_sub.setdefault(ep["subset"], []).append(ep)

    selected: list[dict[str, Any]] = []
    for sub_name in sorted(by_sub.keys()):
        pool = by_sub[sub_name]
        if per_subset >= len(pool):
            chosen = pool
        else:
            idxs = sorted({int(round(i * (len(pool) - 1) / max(1, per_subset - 1))) for i in range(per_subset)})
            chosen = [pool[i] for i in idxs[:per_subset]]
        selected.extend(chosen)
    return selected


def summarize_physics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"episodes": 0}
        tot_trials = sum(r["trials"] for r in sub)
        tot_ok = sum(r["physics_successes"] for r in sub)
        ep_any = sum(1 for r in sub if r["physics_successes"] > 0)
        sym_ok = sum(1 for r in sub if r["symbolic_success"])
        return {
            "episodes": n,
            "symbolic_plan_success_rate": round(sym_ok / n, 4),
            "physics_episode_any_success_rate": round(ep_any / n, 4),
            "physics_trial_success_rate": round(tot_ok / max(1, tot_trials), 4),
            "physics_trials_passed": tot_ok,
            "physics_trials_total": tot_trials,
        }

    pnp = [r for r in rows if not r["has_reorient"]]
    reo = [r for r in rows if r["has_reorient"]]
    rot = [r for r in rows if r["has_rotate"]]
    s26 = [r for r in rows if r["expert_steps"] <= 6]
    s78 = [r for r in rows if r["expert_steps"] >= 7]

    by_sub: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_sub.setdefault(r["subset"], []).append(r)

    reasons: Counter[str] = Counter()
    for r in rows:
        for k, v in r.get("failure_reasons", {}).items():
            reasons[k] += v

    return {
        "overall": _agg(rows),
        "pnp": _agg(pnp),
        "reorient": _agg(reo),
        "rotate": _agg(rot),
        "steps_2_6": _agg(s26),
        "steps_7_8": _agg(s78),
        "by_subset": {k: _agg(v) for k, v in sorted(by_sub.items())},
        "failure_reasons": dict(reasons.most_common(20)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", required=True, help="Output JSON from eval_full_3090.py")
    ap.add_argument("--per-subset", type=int, default=10, help="Stratified episodes per subset (10 -> 30 total)")
    ap.add_argument("--trials", type=int, default=2, help="Isaac Lab physics trials per episode")
    ap.add_argument("--work-dir", default="/mnt/ssd/data/toyblocks_videos/physics_eval")
    ap.add_argument("--env-dir", default=None, help="Optional shared pre-built envs directory")
    ap.add_argument("--out", default="/mnt/ssd/data/toyblocks_videos/eval_isaac_physics_30eps.json")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    data = json.loads(Path(args.eval_json).read_text())
    episodes = select_stratified(data["episodes"], args.per_subset)
    print(f"[PhysicsEval] Selected {len(episodes)} stratified unseen test_ood episodes ({args.per_subset}/subset, {args.trials} trials each)", flush=True)

    work_dir = Path(args.work_dir)
    pddl_dir = work_dir / "pddl"
    env_dir = Path(args.env_dir) if args.env_dir else (work_dir / "envs")
    rec_dir = work_dir / "recordings"
    for d in (pddl_dir, env_dir, rec_dir):
        d.mkdir(parents=True, exist_ok=True)

    out_path = Path(args.out)
    existing: dict[str, dict[str, Any]] = {}
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text())
        for r in prev.get("episodes", []):
            existing[r["episode_uid"]] = r
        print(f"[PhysicsEval] Resuming with {len(existing)} already-completed episodes", flush=True)

    env = dict(os.environ)
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    env["XDG_CACHE_HOME"] = "/mnt/ssd/data/xdg_cache"
    env["TMPDIR"] = "/mnt/ssd/data/tmp"
    isaac_py = "/mnt/ssd/data/ToyBlocks/.venv/bin/python"
    tb_root = Path("/mnt/ssd/data/ToyBlocks")

    results: list[dict[str, Any]] = []
    t_all = time.time()

    for idx, ep in enumerate(episodes):
        uid = ep["episode_uid"]
        if uid in existing:
            results.append(existing[uid])
            continue

        slug = f"phys_{idx:02d}_" + uid.split("::")[-1].replace("/", "_").replace("-", "_")
        base_rec = {
            "episode_uid": uid,
            "slug": slug,
            "subset": ep["subset"],
            "has_reorient": ep["has_reorient"],
            "has_flip": ep["has_flip"],
            "has_rotate": ep["has_rotate"],
            "expert_steps": ep["expert_steps"],
            "symbolic_success": ep["goal_success"],
            "turns_used": ep["turns_used"],
            "plan_steps": len(ep["executed_actions"]),
            "trials": args.trials,
        }

        if not ep["goal_success"] or not ep["executed_actions"]:
            base_rec.update(
                {
                    "physics_successes": 0,
                    "wall_s": 0.0,
                    "failure_reasons": {f"symbolic_plan_failed:{ep.get('last_failure_reason')}": args.trials},
                }
            )
            results.append(base_rec)
            print(f"[{idx+1:2d}/{len(episodes)}] {uid}: SKIP (symbolic fail: {ep.get('last_failure_reason')})", flush=True)
            continue

        pddl_path = pddl_dir / f"{slug}.pddl"
        plan_path = pddl_dir / f"{slug}.json"
        pddl_path.write_text(episode_to_pddl(ep, slug))
        plan_path.write_text(json.dumps(ep, indent=2))

        ep_env = env_dir / slug
        ep_rec = rec_dir / slug
        if ep_rec.exists():
            subprocess.run(["rm", "-rf", str(ep_rec)], check=False)

        t0 = time.time()
        try:
            if not (ep_env / "reset_states.pkl").exists():
                subprocess.run(
                    [
                        isaac_py,
                        "scripts/generate_task_from_pddl.py",
                        "--domain_path",
                        "src/toyblocks/tamp/blocks",
                        "--pddl",
                        str(pddl_path),
                        "--num_reset_states",
                        str(max(4, args.trials + 1)),
                        "--num_envs",
                        "1",
                        "--seed",
                        str(idx),
                        "--usd_library",
                        "train_blocks_large",
                        "--output_dir",
                        str(env_dir),
                        "--headless",
                    ],
                    cwd=str(tb_root),
                    env=env,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=180,
                )

            subprocess.run(
                [
                    isaac_py,
                    "scripts/gemma4_demo/execute_gemma4_in_isaac.py",
                    "--env-path",
                    str(ep_env),
                    "--pddl",
                    str(pddl_path),
                    "--plan-json",
                    str(plan_path),
                    "--record",
                    str(ep_rec),
                    "--num-envs",
                    "1",
                    "--episodes",
                    str(args.trials),
                    "--seed",
                    str(idx),
                    "--headless",
                ],
                cwd=str(tb_root),
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=360,
            )

            res_file = ep_rec / "gemma4_isaac_results.json"
            isaac_res = json.loads(res_file.read_text())
            base_rec.update(
                {
                    "physics_successes": int(isaac_res["success"]),
                    "wall_s": round(time.time() - t0, 1),
                    "failure_reasons": isaac_res.get("failure_reasons", {}),
                }
            )
            # Clean up bulky recording parquet after reading JSON summary
            subprocess.run(["rm", "-rf", str(ep_rec / "blocks_success"), str(ep_rec / "blocks_failure")], check=False)
        except Exception as exc:
            err_msg = str(exc)[:180]
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                err_msg = exc.stderr.decode("utf-8", errors="ignore").strip().splitlines()[-1][:180]
            base_rec.update(
                {
                    "physics_successes": 0,
                    "wall_s": round(time.time() - t0, 1),
                    "failure_reasons": {f"isaac_exec_error:{err_msg}": args.trials},
                }
            )

        results.append(base_rec)
        summary = summarize_physics(results)
        out_path.write_text(
            json.dumps(
                {
                    "model": data["model"],
                    "eval_json": args.eval_json,
                    "per_subset": args.per_subset,
                    "trials_per_episode": args.trials,
                    "elapsed_s": round(time.time() - t_all, 1),
                    "summary": summary,
                    "episodes": results,
                },
                indent=2,
            )
        )
        print(
            f"[{idx+1:2d}/{len(episodes)}] {uid} (steps={base_rec['plan_steps']}, rot={base_rec['has_rotate']}): "
            f"physics={base_rec['physics_successes']}/{args.trials} ({base_rec['wall_s']}s) "
            f"| cum_ep_any={summary['overall']['physics_episode_any_success_rate']*100:.1f}% "
            f"cum_trial={summary['overall']['physics_trial_success_rate']*100:.1f}% "
            f"reasons={base_rec['failure_reasons']}",
            flush=True,
        )

    final_summary = summarize_physics(results)
    out_path.write_text(
        json.dumps(
            {
                "model": data["model"],
                "eval_json": args.eval_json,
                "per_subset": args.per_subset,
                "trials_per_episode": args.trials,
                "elapsed_s": round(time.time() - t_all, 1),
                "summary": final_summary,
                "episodes": results,
            },
            indent=2,
        )
    )
    print("\n================ ISAAC LAB REAL-PHYSICS EVAL SUMMARY ================")
    print(json.dumps(final_summary, indent=2))
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
