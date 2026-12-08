#!/usr/bin/env python3
"""Part 3a: Privileged Teacher CoT Distillation via Codex CLI (e.g. gpt-6-astra) or OpenAI-compatible API.

Features:
- Batched structured JSON output (`--output-schema`) for fast `codex exec -m gpt-6-astra --ephemeral` runs.
- Incremental JSONL caching with full resume support keyed by `episode_uid`.
- Automatic hint-leak filtering and `src/verifier.py` validation on every generated row.
- Automatic retry for any missing/invalid/leaked item in a batch.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from orientation_tables import apply_flip, apply_rotate, format_ori
from verifier import check_hint_leak, verify_response

DEFAULT_DATA_ROOT = Path("/mnt/ssd/data/toyblocks")

BATCH_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "episode_uid": {"type": "string"},
                    "think": {"type": "string"},
                },
                "required": ["episode_uid", "think"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

TEACHER_SYSTEM_INSTRUCTIONS = """\
You are writing concise spatial planning chains of thought for a robot tabletop block-stacking planner.
Do NOT run any shell commands or tools. Reply ONLY with the requested JSON object matching the schema.

For each episode below, you are given:
- The exact tabletop scene state (goal, PDDL, workspace bounds, block positions, discrete orientations `ori=oK (up=..., front=..., align=...)`, stacking relations, and clear status).
- A valid sequence of actions (`stack`, `place_on_table`, `flip`, `rotate`) that solves the goal.

For EACH episode, write 2 to 4 concise, concrete sentences for the `think` field explaining how to solve the task from the initial state:
1. Identify which goal blocks are currently blocked (if any) and must be cleared first.
2. For any `place_on_table` step, briefly justify why the chosen `(x, y)` spot is clear of nearby table blocks and within workspace bounds.
3. For any `flip` or `rotate` step, briefly note the block's initial orientation (`oK`, up/front faces) and how the flip/rotate sequence reaches the goal orientation (while on the table and clear).
4. Explain the bottom-up stacking order that satisfies all PDDL goal predicates.

STRICT CONSTRAINTS:
- Write from first-person / direct planning perspective as if deriving the plan from scratch.
- NEVER mention "given plan", "reference plan", "expert", "hint", "provided actions", or "demonstration".
- Do NOT include `<think>` tags or JSON code blocks inside the `think` string (plain prose only, 2-4 concise sentences).
- Return one entry in `items` for EVERY input `episode_uid`, preserving the exact `episode_uid` string.
"""


def find_codex_binary(explicit: str | None = None) -> str:
    if explicit:
        if Path(explicit).is_file():
            return explicit
        raise FileNotFoundError(f"Explicit codex binary not found: {explicit}")
    which_bin = shutil.which("codex")
    if which_bin:
        return which_bin
    candidates: list[str] = []
    for pattern in [
        os.path.expanduser("~/.cursor/extensions/openai.chatgpt-*/bin/linux-x86_64/codex"),
        os.path.expanduser("~/.vscode/extensions/openai.chatgpt-*/bin/linux-x86_64/codex"),
        os.path.expanduser("~/.antigravity/extensions/openai.chatgpt-*/bin/linux-x86_64/codex"),
    ]:
        candidates.extend(glob.glob(pattern))
    candidates = [c for c in candidates if os.access(c, os.X_OK)]
    if not candidates:
        raise FileNotFoundError("Could not find `codex` binary in PATH or IDE extensions.")
    # Prefer newest mtime
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


def build_reorient_trace(ep: dict[str, Any]) -> str:
    """Compute exact deterministic orientation transitions for flip/rotate steps so teacher CoTs stay 100% factual."""
    oris = {b: info.get("ori") for b, info in ep["initial_state"]["blocks"].items()}
    lines: list[str] = []
    for idx, act in enumerate(ep["expert_plan"], 1):
        skill = act["skill"]
        blk = act["block"]
        if skill == "flip":
            before = oris[blk]
            after = apply_flip(before, act["direction"])
            oris[blk] = after
            lines.append(f"  step {idx}: flip({blk}, {act['direction']}): {format_ori(before)} -> {format_ori(after)}")
        elif skill == "rotate":
            before = oris[blk]
            after = apply_rotate(before, act["direction"])
            oris[blk] = after
            lines.append(f"  step {idx}: rotate({blk}, {act['direction']}): {format_ori(before)} -> {format_ori(after)}")
    return "\n".join(lines)


def build_batch_prompt(batch: list[dict[str, Any]]) -> str:
    sections = [TEACHER_SYSTEM_INSTRUCTIONS, "\n--- EPISODES ---"]
    for idx, ep in enumerate(batch, 1):
        re_trace = build_reorient_trace(ep)
        trace_block = f"Exact orientation transitions:\n{re_trace}\n" if re_trace else ""
        sections.append(
            f"\n### Episode {idx}\n"
            f"episode_uid: {ep['episode_uid']}\n"
            f"Scene:\n{ep['serialized_state']}\n"
            f"Target action sequence:\n{json.dumps(ep['expert_plan'])}\n"
            f"{trace_block}"
        )
    return "\n".join(sections)


def call_codex_batch(
    batch: list[dict[str, Any]],
    codex_bin: str,
    model: str,
    reasoning_effort: str,
    schema_path: Path,
    timeout_s: int = 180,
) -> dict[str, str]:
    prompt = build_batch_prompt(batch)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", dir="/mnt/ssd/data/toyblocks/intermediate", delete=False) as tf:
        out_path = Path(tf.name)
    try:
        cmd = [
            codex_bin,
            "exec",
            "-m",
            model,
            "-c",
            f'model_reasoning_effort="{reasoning_effort}"',
            "--ephemeral",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "--output-schema",
            str(schema_path),
            "-o",
            str(out_path),
            "-",
        ]
        proc = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"codex exec failed (rc={proc.returncode}): {proc.stderr[-500:] or proc.stdout[-500:]}"
            )
        raw = out_path.read_text().strip()
        parsed = json.loads(raw)
        return {
            item["episode_uid"]: item["think"].strip()
            for item in parsed.get("items", [])
            if isinstance(item, dict) and "episode_uid" in item and "think" in item
        }
    finally:
        if out_path.exists():
            out_path.unlink()


def call_openai_batch(
    batch: list[dict[str, Any]],
    model: str,
    base_url: str | None,
    api_key: str | None,
) -> dict[str, str]:
    from openai import OpenAI

    client = OpenAI(base_url=base_url or None, api_key=api_key or os.environ.get("OPENAI_API_KEY"))
    prompt = build_batch_prompt(batch)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Return strict JSON matching {\"items\": [{\"episode_uid\": str, \"think\": str}]}."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
    )
    raw = resp.choices[0].message.content or "{}"
    parsed = json.loads(raw)
    return {
        item["episode_uid"]: item["think"].strip()
        for item in parsed.get("items", [])
        if isinstance(item, dict) and "episode_uid" in item and "think" in item
    }


def sanitize_think(text: str) -> str:
    # Strip accidental <think> wrappers if model added them
    t = text.strip()
    if t.startswith("<think>"):
        t = t[len("<think>") :]
    if t.endswith("</think>"):
        t = t[: -len("</think>")]
    return " ".join(t.strip().split())


def format_assistant_completion(think: str, plan: list[dict[str, Any]]) -> str:
    return f"<think>{think}</think>\n```json\n{json.dumps(plan)}\n```"


def select_pilot_episodes(episodes: list[dict[str, Any]], max_distill: int, pilot_balanced: bool) -> list[dict[str, Any]]:
    if max_distill <= 0 or max_distill >= len(episodes):
        return episodes
    if not pilot_balanced:
        return episodes[:max_distill]
    # For small pilots, take a clean 50/50 mix of pick/place and reorient (including rotate cases!)
    re_rot = [e for e in episodes if e.get("has_rotate")]
    re_flip_only = [e for e in episodes if e.get("has_reorient") and not e.get("has_rotate")]
    no_re = [e for e in episodes if not e.get("has_reorient")]

    n_re = min(max_distill // 2, len(re_rot) + len(re_flip_only))
    n_rot = min(max(2, n_re // 3), len(re_rot))
    n_flip = n_re - n_rot
    n_no_re = max_distill - n_re

    chosen = no_re[:n_no_re] + re_flip_only[:n_flip] + re_rot[:n_rot]
    return chosen[:max_distill]


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 3a: Distill spatial CoT via Codex (gpt-6-astra) or OpenAI API.")
    parser.add_argument("--split", choices=["train", "val", "test_ood"], default="train")
    parser.add_argument("--episodes", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--backend", choices=["codex", "openai"], default="codex")
    parser.add_argument("--codex-bin", type=str, default=None)
    parser.add_argument("--model", type=str, default="gpt-6-astra")
    parser.add_argument("--reasoning-effort", type=str, default="low")
    parser.add_argument("--api-base-url", type=str, default=os.environ.get("API_BASE_URL"))
    parser.add_argument("--api-key", type=str, default=os.environ.get("API_KEY"))
    parser.add_argument("--max-distill", type=int, default=20, help="Max episodes to distill (0 = all)")
    parser.add_argument("--pilot-balanced", action="store_true", help="Select 50/50 pick-place & flip/rotate mix for small pilots")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--min-interval", type=float, default=3.0, help="Minimum seconds between requests")
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--rate-limit-backoff", type=float, default=60.0, help="Initial sleep (s) on HTTP 429")
    args = parser.parse_args()

    inter_dir = DEFAULT_DATA_ROOT / "intermediate"
    episodes_path = args.episodes or (inter_dir / f"{args.split}_verified_episodes.jsonl")
    output_path = args.output or (inter_dir / f"{args.split}_distilled_cot.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    codex_bin = find_codex_binary(args.codex_bin) if args.backend == "codex" else ""
    if args.backend == "codex":
        print(f"[distill] Using Codex binary: {codex_bin} | model={args.model} | effort={args.reasoning_effort}")

    all_eps = [json.loads(line) for line in open(episodes_path)]
    target_eps = select_pilot_episodes(all_eps, args.max_distill, args.pilot_balanced)

    # Load existing cache for resume support
    cached_uids: set[str] = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    cached_uids.add(rec["episode_uid"])

    pending = [ep for ep in target_eps if ep["episode_uid"] not in cached_uids]
    print(
        f"[distill] Split={args.split} | target={len(target_eps)} | cached={len(cached_uids)} | "
        f"pending={len(pending)} | batch_size={args.batch_size} | workers={args.workers}"
    )

    if not pending:
        print("[distill] Nothing pending — all target episodes already cached!")
        return

    schema_path = inter_dir / "distill_batch_schema.json"
    schema_path.write_text(json.dumps(BATCH_OUTPUT_SCHEMA, indent=2))

    write_lock = threading.Lock()
    rate_lock = threading.Lock()
    rate_state = {"next_allowed_ts": 0.0}
    stats = {"ok": 0, "failed": 0, "retried": 0, "leaked_rejected": 0, "rate_limited": 0}
    t0 = time.time()

    def wait_for_slot() -> None:
        while True:
            with rate_lock:
                now = time.time()
                wait_s = rate_state["next_allowed_ts"] - now
                if wait_s <= 0:
                    rate_state["next_allowed_ts"] = now + args.min_interval
                    return
            time.sleep(min(wait_s, 5.0))

    def trigger_cooldown(sleep_s: float) -> None:
        with rate_lock:
            target = time.time() + sleep_s
            if target > rate_state["next_allowed_ts"]:
                rate_state["next_allowed_ts"] = target

    def process_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        remaining = list(batch)
        accepted: list[dict[str, Any]] = []
        for attempt in range(args.max_retries):
            if not remaining:
                break
            if attempt > 0:
                stats["retried"] += len(remaining)
            wait_for_slot()
            try:
                if args.backend == "codex":
                    mapping = call_codex_batch(
                        remaining, codex_bin, args.model, args.reasoning_effort, schema_path
                    )
                else:
                    mapping = call_openai_batch(
                        remaining, args.model, args.api_base_url, args.api_key
                    )
            except Exception as exc:
                err_str = str(exc)
                if "429" in err_str or "Too Many Requests" in err_str or "rate" in err_str.lower():
                    stats["rate_limited"] += 1
                    cool = min(600.0, args.rate_limit_backoff * (2**attempt))
                    print(
                        f"  [429 rate-limit attempt {attempt+1}/{args.max_retries}] "
                        f"pausing all workers for {cool:.0f}s ...",
                        flush=True,
                    )
                    trigger_cooldown(cool)
                else:
                    cool = min(30.0, 5.0 * (attempt + 1))
                    print(f"  [batch attempt {attempt+1}/{args.max_retries}] error: {err_str[-250:]} (sleep {cool:.0f}s)", flush=True)
                    time.sleep(cool)
                continue

            next_remaining: list[dict[str, Any]] = []
            for ep in remaining:
                uid = ep["episode_uid"]
                raw_think = mapping.get(uid, "")
                think = sanitize_think(raw_think)
                if not think or len(think) < 20:
                    next_remaining.append(ep)
                    continue
                if check_hint_leak(think):
                    stats["leaked_rejected"] += 1
                    next_remaining.append(ep)
                    continue
                assistant_text = format_assistant_completion(think, ep["expert_plan"])
                gt = {
                    "initial_state": ep["initial_state"],
                    "pddl_goal": ep["pddl_goal"],
                    "expert_steps": ep["num_skill_steps"],
                }
                vr = verify_response(assistant_text, gt)
                if not (vr.format_valid and vr.goal_success and not vr.has_hint_leak):
                    next_remaining.append(ep)
                    continue
                accepted.append(
                    {
                        **ep,
                        "teacher_model": args.model,
                        "teacher_backend": args.backend,
                        "think": think,
                        "assistant_content": assistant_text,
                        "verifier_reward": vr.reward,
                    }
                )
            remaining = next_remaining

        if remaining:
            stats["failed"] += len(remaining)
            print(
                f"  [warn] Failed to distill {len(remaining)} episodes after {args.max_retries} attempts: "
                f"{[e['episode_uid'] for e in remaining[:3]]}",
                flush=True,
            )
        return accepted

    batches = [pending[i : i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
    done_batches = 0

    with open(output_path, "a") as out_f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_batch, b) for b in batches]
        for fut in as_completed(futs):
            rows = fut.result()
            with write_lock:
                for row in rows:
                    out_f.write(json.dumps(row) + "\n")
                out_f.flush()
                stats["ok"] += len(rows)
                done_batches += 1
                elapsed = time.time() - t0
                rate = stats["ok"] / max(elapsed, 0.1)
                if done_batches % 2 == 0 or done_batches == len(batches):
                    print(
                        f"  [batch {done_batches}/{len(batches)}] ok={stats['ok']}/{len(pending)} "
                        f"failed={stats['failed']} leaked_rej={stats['leaked_rejected']} "
                        f"({rate:.2f} eps/s, elapsed={elapsed:.1f}s)",
                        flush=True,
                    )

    print(f"\n[distill] Finished! Added {stats['ok']} verified CoT rows to {output_path} in {time.time()-t0:.1f}s.")
    print(f"  Stats: {stats}")


if __name__ == "__main__":
    main()
