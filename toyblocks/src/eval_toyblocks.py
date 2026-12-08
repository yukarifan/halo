#!/usr/bin/env python3
"""Reproducible multi-seed evaluator for ToyBlocks pure-text spatial planning models.

Scores any HuggingFace checkpoint (local transformers backend) or OpenAI-compatible vLLM server
on `akse/llm4toyblocks:grpo` (`validation` or `test_ood`, or a local JSONL file) using the
deterministic verifier in `toyblocks/src/verifier.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verifier import verify_response


def load_eval_rows(dataset: str, split: str, max_samples: int) -> list[dict[str, Any]]:
    p = Path(dataset)
    if p.exists() and p.is_file():
        rows = [json.loads(line) for line in open(p) if line.strip()]
    else:
        from datasets import load_dataset

        repo_id, config = dataset.rsplit(":", 1) if ":" in dataset else (dataset, "grpo")
        ds = load_dataset(repo_id, config, split=split)
        rows = [dict(r) for r in ds]
    if max_samples > 0:
        rows = rows[:max_samples]
    return rows


def generate_openai_compatible(
    rows: list[dict[str, Any]],
    model: str,
    base_url: str,
    api_key: str,
    seed: int,
    temperature: float,
    max_tokens: int,
    concurrency: int,
) -> list[str]:
    from concurrent.futures import ThreadPoolExecutor

    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)

    def _one(row: dict[str, Any]) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=row["prompt"],
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        return resp.choices[0].message.content or ""

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(_one, rows))


def generate_hf(
    rows: list[dict[str, Any]],
    model_path: str,
    seed: int,
    temperature: float,
    max_tokens: int,
    batch_size: int,
) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    prompts = [
        tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        for r in rows
    ]
    outputs: list[str] = []
    do_sample = temperature > 0.0
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                pad_token_id=tokenizer.pad_token_id,
            )
        in_len = enc["input_ids"].shape[1]
        for seq in gen:
            outputs.append(tokenizer.decode(seq[in_len:], skip_special_tokens=True))
    return outputs


def score_predictions(rows: list[dict[str, Any]], completions: list[str], clearance: float) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = {
        "overall": [],
        "pick_place": [],
        "reorient": [],
        "rotate": [],
        "steps_2_6": [],
        "steps_7_8": [],
    }
    fail_reasons: Counter[str] = Counter()

    for row, comp in zip(rows, completions, strict=True):
        gt = row["ground_truth"]
        vr = verify_response(comp, gt, clearance=clearance)
        item = {
            "goal_success": vr.goal_success,
            "format_valid": vr.format_valid,
            "all_steps_valid": vr.all_steps_valid,
            "reward": vr.reward,
        }
        buckets["overall"].append(item)
        if gt.get("has_reorient"):
            buckets["reorient"].append(item)
        else:
            buckets["pick_place"].append(item)
        if gt.get("has_rotate"):
            buckets["rotate"].append(item)
        if int(gt.get("expert_steps", 0)) <= 6:
            buckets["steps_2_6"].append(item)
        else:
            buckets["steps_7_8"].append(item)
        if not vr.goal_success:
            tag = (vr.failure_reason or "goal_not_satisfied").split(":")[0]
            fail_reasons[tag] += 1

    metrics = {}
    for name, items in buckets.items():
        n = len(items)
        metrics[name] = {
            "n": n,
            "goal_success_rate": round(sum(x["goal_success"] for x in items) / n, 4) if n else None,
            "format_valid_rate": round(sum(x["format_valid"] for x in items) / n, 4) if n else None,
            "all_steps_valid_rate": round(sum(x["all_steps_valid"] for x in items) / n, 4) if n else None,
            "mean_reward": round(mean(x["reward"] for x in items), 4) if n else None,
        }
    return {"metrics": metrics, "failure_reasons": dict(fail_reasons.most_common())}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a model on ToyBlocks GRPO splits.")
    parser.add_argument("--model", type=str, required=True, help="HF model ID/path or served vLLM model name")
    parser.add_argument("--dataset", type=str, default="akse/llm4toyblocks:grpo", help="HF dataset:config or local JSONL")
    parser.add_argument("--split", type=str, default="test_ood", help="Split name when loading from HF Hub")
    parser.add_argument("--backend", choices=["hf", "openai"], default="hf")
    parser.add_argument("--base-url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--clearance", type=float, default=0.005)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    rows = load_eval_rows(args.dataset, args.split, args.max_samples)
    per_seed = []
    for seed in args.seeds:
        if args.backend == "openai":
            comps = generate_openai_compatible(
                rows, args.model, args.base_url, args.api_key, seed, args.temperature, args.max_tokens, args.concurrency
            )
        else:
            comps = generate_hf(rows, args.model, seed, args.temperature, args.max_tokens, args.batch_size)
        scored = score_predictions(rows, comps, args.clearance)
        per_seed.append({"seed": seed, **scored})
        ov = scored["metrics"]["overall"]
        print(
            f"[seed={seed}] goal_success={ov['goal_success_rate']*100:.2f}% | "
            f"format={ov['format_valid_rate']*100:.2f}% | mean_reward={ov['mean_reward']:.4f}"
        )

    agg_success = round(mean(s["metrics"]["overall"]["goal_success_rate"] for s in per_seed), 4)
    agg_reward = round(mean(s["metrics"]["overall"]["mean_reward"] for s in per_seed), 4)
    report = {
        "model": args.model,
        "dataset": args.dataset,
        "split": args.split,
        "num_samples": len(rows),
        "seeds": args.seeds,
        "temperature": args.temperature,
        "mean_goal_success_rate": agg_success,
        "mean_reward": agg_reward,
        "per_seed": per_seed,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(f"Saved evaluation report to {args.output}")
    print(f"=== AGGREGATE ({len(args.seeds)} seeds): goal_success={agg_success*100:.2f}%, mean_reward={agg_reward:.4f} ===")


if __name__ == "__main__":
    main()
