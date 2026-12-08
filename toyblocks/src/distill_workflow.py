"""Dynamic workflow script for batched, resumable privileged CoT distillation via Gemini Pro agents.

Invoked via `run_workflow(ScriptPath=..., Args={"split": "val"|"train", ...})`.
Checkpoints verified JSONL rows after every wave so interrupted runs resume with zero lost work.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

# Make repo src/ importable (both orientation_tables and verifier are pure stdlib)
SRC_DIR = Path(WORKSPACES[0]) / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from orientation_tables import apply_flip, apply_rotate, format_ori  # noqa: E402
from verifier import check_hint_leak, verify_response  # noqa: E402

DATA_ROOT = Path(args.get("data_root", "/mnt/ssd/data/toyblocks"))
SPLIT = str(args.get("split", "val"))
MODEL = str(args.get("model", "pro"))
BATCH_SIZE = int(args.get("batch_size", 20))
WAVE_SIZE = int(args.get("wave_size", 6))
MAX_DISTILL = int(args.get("max_distill", 0))  # 0 = all
MAX_RETRY_PASSES = int(args.get("max_retry_passes", 3))
OVERWRITE_EXISTING = bool(args.get("overwrite_existing", False))

BATCH_SCHEMA: dict[str, Any] = {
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
            },
        }
    },
    "required": ["items"],
}

SYSTEM_INSTRUCTIONS = """\
You are writing concise, mathematically exact spatial planning chains of thought for a robot tabletop block-stacking planner.
IMPORTANT: Do NOT call any tools other than `finish`. Do NOT read files or run shell commands. Everything you need is provided below.

For each episode below, you are given:
- The tabletop scene state (goal, PDDL, workspace bounds, block positions, discrete orientations `ori=oK (up=..., front=..., align=...)`, stacking relations, and clear status).
- A verified action sequence (`stack`, `place_on_table`, `flip`, `rotate`) that solves the goal.
- Exact orientation transitions for any `flip`/`rotate` steps (if present).

For EACH episode, write 2 to 4 concise, concrete sentences for the `think` field explaining how to solve the task from the initial state:
1. Identify which goal blocks are currently blocked (if any) and must be cleared first.
2. For any `place_on_table` step, briefly justify why the chosen `(x, y)` coordinate lies inside the workspace and clears nearby table blocks.
3. For any `flip` or `rotate` step, cite the exact initial orientation (`oK`, up/front faces) and how the flip/rotate transitions reach the exact target orientation while clear on the table.
4. Explain the bottom-up stacking order that satisfies all PDDL goal predicates.

STRICT RULES:
- Write from direct first-person planning perspective as if solving from scratch.
- NEVER mention "given plan", "reference plan", "expert", "hint", "provided actions", "target action sequence", or "demonstration".
- Plain prose only inside `think` (no `<think>` tags, no JSON, no markdown fences).
- Return one entry in `items` for EVERY input `episode_uid`, preserving the exact `episode_uid` string, then immediately call `finish`.
"""


def build_reorient_trace(ep: dict[str, Any]) -> str:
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


def build_prompt(batch: list[dict[str, Any]]) -> str:
    sections = [SYSTEM_INSTRUCTIONS, "\n--- EPISODES ---"]
    for idx, ep in enumerate(batch, 1):
        re_trace = build_reorient_trace(ep)
        trace_block = f"Exact orientation transitions:\n{re_trace}\n" if re_trace else ""
        sections.append(
            f"\n### Episode {idx}\n"
            f"episode_uid: {ep['episode_uid']}\n"
            f"Scene:\n{ep['serialized_state']}\n"
            f"Solved action sequence:\n{json.dumps(ep['expert_plan'])}\n"
            f"{trace_block}"
        )
    return "\n".join(sections)


def sanitize_think(text: str) -> str:
    t = text.strip()
    if t.startswith("<think>"):
        t = t[len("<think>") :]
    if t.endswith("</think>"):
        t = t[: -len("</think>")]
    return " ".join(t.strip().split())


def format_assistant(think: str, plan: list[dict[str, Any]]) -> str:
    return f"<think>{think}</think>\n```json\n{json.dumps(plan)}\n```"


async def run_one_batch(item: tuple[int, int, list[dict[str, Any]]]) -> dict[str, Any]:
    wave_idx, batch_idx, batch = item
    prompt = build_prompt(batch)
    role = f"{SPLIT} w{wave_idx} b{batch_idx} ({len(batch)} eps)"
    try:
        res = await agent(prompt, schema=BATCH_SCHEMA, role=role, model=MODEL)
        return {"batch": batch, "result": res, "error": None}
    except Exception as exc:
        return {"batch": batch, "result": None, "error": str(exc)}


phase(f"Setup ({SPLIT}, model={MODEL})")
inter_dir = DATA_ROOT / "intermediate"
episodes_path = inter_dir / f"{SPLIT}_verified_episodes.jsonl"
output_path = inter_dir / f"{SPLIT}_distilled_cot.jsonl"

all_eps = [json.loads(line) for line in open(episodes_path) if line.strip()]
if MAX_DISTILL > 0:
    target_eps = all_eps[:MAX_DISTILL]
else:
    target_eps = all_eps

if OVERWRITE_EXISTING and output_path.exists():
    output_path.unlink()

cached_uids: set[str] = set()
if output_path.exists():
    with open(output_path) as f:
        for line in f:
            if line.strip():
                cached_uids.add(json.loads(line)["episode_uid"])

pending = [ep for ep in target_eps if ep["episode_uid"] not in cached_uids]
log(
    f"Split={SPLIT} | model={MODEL} | total_target={len(target_eps)} | "
    f"already_cached={len(cached_uids)} | pending={len(pending)} | "
    f"batch_size={BATCH_SIZE} | wave_size={WAVE_SIZE}"
)

t0 = time.time()
total_added = 0
total_leaked_rej = 0
total_batch_errors = 0

for pass_idx in range(1, MAX_RETRY_PASSES + 1):
    if not pending:
        break
    eff_batch_size = BATCH_SIZE if pass_idx == 1 else max(5, BATCH_SIZE // (2 ** (pass_idx - 1)))
    batches = [pending[i : i + eff_batch_size] for i in range(0, len(pending), eff_batch_size)]
    num_waves = (len(batches) + WAVE_SIZE - 1) // WAVE_SIZE
    phase(f"Distill {SPLIT} pass {pass_idx} ({len(pending)} eps, {len(batches)} batches, {num_waves} waves)")
    log(f"Pass {pass_idx}: {len(pending)} pending -> {len(batches)} batches (size={eff_batch_size}) in {num_waves} waves")

    next_pending: list[dict[str, Any]] = []
    for w in range(num_waves):
        wave_batches = batches[w * WAVE_SIZE : (w + 1) * WAVE_SIZE]
        work_items = [(w + 1, w * WAVE_SIZE + j + 1, b) for j, b in enumerate(wave_batches)]
        wave_outputs = await parallel(work_items, run_one_batch)

        wave_accepted: list[dict[str, Any]] = []
        wave_missed = 0
        for out in wave_outputs:
            batch = out["batch"]
            if out["error"] is not None or not isinstance(out["result"], dict):
                total_batch_errors += 1
                next_pending.extend(batch)
                wave_missed += len(batch)
                log(f"  [wave {w+1}] batch error: {out['error']}")
                continue

            raw_items = out["result"].get("items", [])
            by_uid = {
                str(it["episode_uid"]): str(it["think"])
                for it in raw_items
                if isinstance(it, dict) and "episode_uid" in it and "think" in it
            }

            for ep in batch:
                uid = ep["episode_uid"]
                think = sanitize_think(by_uid.get(uid, ""))
                if not think or len(think) < 20:
                    next_pending.append(ep)
                    wave_missed += 1
                    continue
                if check_hint_leak(think):
                    total_leaked_rej += 1
                    next_pending.append(ep)
                    wave_missed += 1
                    continue
                assistant_content = format_assistant(think, ep["expert_plan"])
                gt = {
                    "initial_state": ep["initial_state"],
                    "pddl_goal": ep["pddl_goal"],
                    "expert_steps": ep["num_skill_steps"],
                }
                vr = verify_response(assistant_content, gt)
                if not (vr.format_valid and vr.goal_success and not vr.has_hint_leak):
                    next_pending.append(ep)
                    wave_missed += 1
                    continue
                wave_accepted.append(
                    {
                        **ep,
                        "teacher_model": f"gemini-{MODEL}",
                        "teacher_backend": "run_workflow",
                        "think": think,
                        "assistant_content": assistant_content,
                        "verifier_reward": vr.reward,
                    }
                )

        if wave_accepted:
            with open(output_path, "a") as f:
                for row in wave_accepted:
                    f.write(json.dumps(row) + "\n")
                f.flush()
            total_added += len(wave_accepted)

        elapsed = time.time() - t0
        rate = total_added / max(elapsed, 0.1)
        log(
            f"  [pass {pass_idx} wave {w+1}/{num_waves}] +{len(wave_accepted)} ok, "
            f"{wave_missed} retry | cum_added={total_added}/{len(target_eps)-len(cached_uids)} "
            f"({rate:.2f} eps/s, elapsed={elapsed:.0f}s)"
        )

    pending = next_pending

summary = {
    "split": SPLIT,
    "model": MODEL,
    "output_path": str(output_path),
    "target_total": len(target_eps),
    "previously_cached": len(cached_uids),
    "added_this_run": total_added,
    "final_cached_total": len(cached_uids) + total_added,
    "remaining_failed": len(pending),
    "leaked_rejected": total_leaked_rej,
    "batch_errors": total_batch_errors,
    "elapsed_seconds": round(time.time() - t0, 1),
}
log(f"DONE: {json.dumps(summary)}")
print(json.dumps(summary, indent=2))
