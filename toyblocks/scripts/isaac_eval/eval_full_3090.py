#!/usr/bin/env python3
"""Fast batched local RTX 3090 full evaluation on all 426 held-out test_ood episodes.

Evaluates BOTH open-loop (Turn 1) AND closed-loop (up to max_turns=4) in one pass!
Uses left-padded batched generation in bfloat16 (~6-10x faster than batch=1 on RTX 3090).

Usage:
    HF_HOME=/mnt/ssd/data/hf_cache /mnt/ssd/data/venvs/gemma4-3090/bin/python \
        scripts/gemma4_demo/eval_full_3090.py \
        --model /mnt/ssd/data/checkpoints/gemma-4-e2b-toyblocks-grpo \
        --dataset /mnt/ssd/data/toyblocks/processed/halo_grpo_test_ood.jsonl \
        --batch-size 12 --max-turns 4 --temperature 0.2 --seed 42 \
        --out /mnt/ssd/data/toyblocks_videos/eval_full_3090_mt4.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", "/mnt/ssd/data/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HALO_TOYBLOCKS_SRC = Path(__file__).resolve().parents[2] / "src"
if not HALO_TOYBLOCKS_SRC.exists():
    HALO_TOYBLOCKS_SRC = Path("/home/pcmachine/Documents/halo-private/toyblocks/src")
if str(HALO_TOYBLOCKS_SRC) not in sys.path:
    sys.path.insert(0, str(HALO_TOYBLOCKS_SRC))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sim_env import MULTI_TURN_SYSTEM_PROMPT, ToyBlocksSim
from verifier import parse_model_response


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"count": 0}
        return {
            "count": n,
            "turn1_success_rate": round(sum(r["turn1_success"] for r in sub) / n, 4),
            "closed_loop_success_rate": round(sum(r["goal_success"] for r in sub) / n, 4),
            "mean_reward": round(sum(r["reward"] for r in sub) / n, 4),
            "avg_turns": round(sum(r["turns_used"] for r in sub) / n, 3),
        }

    pnp = [r for r in records if not r["has_reorient"]]
    reo = [r for r in records if r["has_reorient"]]
    rot = [r for r in records if r["has_rotate"]]
    s26 = [r for r in records if r["expert_steps"] <= 6]
    s78 = [r for r in records if r["expert_steps"] >= 7]

    by_subset: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_subset.setdefault(r["subset"], []).append(r)

    turn_hist = Counter(r["turns_used"] for r in records)
    fail_reasons = Counter(r["last_failure_reason"] for r in records if not r["goal_success"])

    return {
        "overall": _agg(records),
        "pnp": _agg(pnp),
        "reorient": _agg(reo),
        "rotate": _agg(rot),
        "steps_2_6": _agg(s26),
        "steps_7_8": _agg(s78),
        "by_subset": {k: _agg(v) for k, v in sorted(by_subset.items())},
        "turns_histogram": {str(k): v for k, v in sorted(turn_hist.items())},
        "failure_reasons": dict(fail_reasons.most_common(15)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/ssd/data/checkpoints/gemma-4-e2b-toyblocks-grpo")
    ap.add_argument("--dataset", default="/mnt/ssd/data/toyblocks/processed/halo_grpo_test_ood.jsonl")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.dataset) if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    n_total = len(rows)
    print(f"[Eval3090] Loaded {n_total} episodes from {args.dataset}", flush=True)

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    print(
        f"[Eval3090] Loaded model in {time.time() - t0:.1f}s | "
        f"VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB | "
        f"GPU: {torch.cuda.get_device_name(0)}",
        flush=True,
    )

    sims = [ToyBlocksSim(r["ground_truth"], max_turns=args.max_turns) for r in rows]
    convos: list[list[dict[str, str]]] = [
        [
            {"role": "system", "content": MULTI_TURN_SYSTEM_PROMPT},
            {"role": "user", "content": r["prompt"][1]["content"]},
        ]
        for r in rows
    ]
    executed_plans: list[list[dict[str, Any]]] = [[] for _ in rows]
    total_gen_tokens = 0
    eval_start = time.time()

    for turn in range(args.max_turns):
        active_indices = [i for i, s in enumerate(sims) if not s.done]
        if not active_indices:
            break
        turn_start = time.time()
        turn_bs = max(4, args.batch_size // (turn + 1))
        print(
            f"[Eval3090] Turn {turn + 1}/{args.max_turns}: {len(active_indices)} active episodes "
            f"(batch_size={turn_bs})",
            flush=True,
        )

        # Sort active episodes by prompt length so batched padding overhead is minimal!
        prompts = [
            tokenizer.apply_chat_template(convos[i], tokenize=False, add_generation_prompt=True)
            for i in active_indices
        ]
        order = sorted(range(len(active_indices)), key=lambda k: len(prompts[k]))
        ordered_idx = [active_indices[k] for k in order]
        ordered_prompts = [prompts[k] for k in order]

        torch.manual_seed(args.seed + turn * 1000)
        for b0 in range(0, len(ordered_idx), turn_bs):
            b_idx = ordered_idx[b0 : b0 + turn_bs]
            b_prompts = ordered_prompts[b0 : b0 + turn_bs]

            enc = tokenizer(
                b_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=7168,
            ).to(model.device)
            in_len = enc["input_ids"].shape[1]

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": args.max_new_tokens,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if args.temperature > 0.0:
                gen_kwargs.update({"do_sample": True, "temperature": args.temperature, "top_p": 0.95})
            else:
                gen_kwargs["do_sample"] = False

            with torch.inference_mode():
                out_ids = model.generate(**enc, **gen_kwargs)

            gen_only = out_ids[:, in_len:]
            decoded = tokenizer.batch_decode(gen_only, skip_special_tokens=True)
            for row_i, text, tok_row in zip(b_idx, decoded, gen_only):
                total_gen_tokens += int((tok_row != tokenizer.pad_token_id).sum().item())
                sim = sims[row_i]
                valid_blocks = set(sim.blocks.keys())
                fmt_ok, actions, _, _ = parse_model_response(text, valid_blocks)
                step_res = sim.step(text)
                if fmt_ok and actions and step_res.actions_executed > 0:
                    executed_plans[row_i].extend(actions[: step_res.actions_executed])
                convos[row_i].append({"role": "assistant", "content": text})
                if not step_res.done:
                    convos[row_i].append({"role": "user", "content": step_res.observation})

            del enc, out_ids, gen_only
            torch.cuda.empty_cache()

            done_so_far = sum(1 for s in sims if s.goal_success)
            if ((b0 // turn_bs) + 1) % 5 == 0 or (b0 + turn_bs >= len(ordered_idx)):
                elapsed = time.time() - eval_start
                print(
                    f"  Turn {turn + 1} batch {b0 + len(b_idx):3d}/{len(ordered_idx)} | "
                    f"solved={done_so_far}/{n_total} ({100.0 * done_so_far / n_total:.2f}%) | "
                    f"elapsed={elapsed:.1f}s | {total_gen_tokens / max(elapsed, 1e-6):.1f} tok/s",
                    flush=True,
                )

        print(
            f"[Eval3090] Turn {turn + 1} finished in {time.time() - turn_start:.1f}s | "
            f"cum solved={sum(s.goal_success for s in sims)}/{n_total}",
            flush=True,
        )

    total_wall = time.time() - eval_start
    episode_records: list[dict[str, Any]] = []
    for row, sim, plan in zip(rows, sims, executed_plans):
        gt = row["ground_truth"]
        reward, breakdown = sim.score_episode()
        episode_records.append(
            {
                "episode_uid": gt["episode_uid"],
                "subset": gt["subset"],
                "source_problem": gt["source_problem"],
                "has_reorient": bool(gt.get("has_reorient")),
                "has_flip": bool(gt.get("has_flip")),
                "has_rotate": bool(gt.get("has_rotate")),
                "expert_steps": int(gt.get("expert_steps", 1)),
                "turn1_success": bool(sim.turn1_success),
                "goal_success": bool(sim.goal_success),
                "turns_used": int(sim.turns_used),
                "total_executed_actions": int(sim.total_executed_actions),
                "reward": reward,
                "breakdown": breakdown,
                "last_failure_reason": sim.last_failure_reason,
                "executed_actions": plan,
                "pddl_goal": gt["pddl_goal"],
                "initial_state": gt["initial_state"],
            }
        )

    summary = summarize_results(episode_records)
    payload = {
        "model": args.model,
        "dataset": args.dataset,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "bfloat16",
        "max_turns": args.max_turns,
        "temperature": args.temperature,
        "seed": args.seed,
        "wall_s": round(total_wall, 2),
        "total_generated_tokens": total_gen_tokens,
        "throughput_tok_per_s": round(total_gen_tokens / max(total_wall, 1e-6), 1),
        "summary": summary,
        "episodes": episode_records,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print("\n================ FULL RTX 3090 EVAL SUMMARY ================")
    print(json.dumps(summary, indent=2))
    print(f"Wall: {total_wall:.1f}s | Throughput: {payload['throughput_tok_per_s']} tok/s | Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
