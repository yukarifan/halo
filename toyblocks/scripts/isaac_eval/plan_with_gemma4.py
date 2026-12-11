#!/usr/bin/env python3
"""Run local Gemma 4 E2B (Halo GRPO checkpoint) on RTX 3090 to generate ToyBlocks plans.

Supports:
  1. --mode pddl      : Plan for one or more ToyBlocks PDDL problem files (or live IsaacLab scene JSON).
  2. --mode test_ood  : Quick local RTX 3090 evaluation on held-out `test_ood` episodes.
  3. --mode serve     : Minimal HTTP JSON server (`POST /plan`) for live closed-loop replanning.

Run inside `/mnt/ssd/data/venvs/gemma4-3090`:
    HF_HOME=/mnt/ssd/data/hf_cache /mnt/ssd/data/venvs/gemma4-3090/bin/python \
        scripts/gemma4_demo/plan_with_gemma4.py --mode pddl \
        --pddl src/toyblocks/tamp/blocks/problems/flip_then_pnp.pddl \
        --out /mnt/ssd/data/toyblocks_videos/plans/flip_then_pnp.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", "/mnt/ssd/data/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Reuse our exact ToyBlocks orientation tables, verifier, and closed-loop sim from halo-private
HALO_TOYBLOCKS_SRC = Path(__file__).resolve().parents[2] / "src"
if not HALO_TOYBLOCKS_SRC.exists():
    HALO_TOYBLOCKS_SRC = Path("/home/pcmachine/Documents/halo-private/toyblocks/src")
if str(HALO_TOYBLOCKS_SRC) not in sys.path:
    sys.path.insert(0, str(HALO_TOYBLOCKS_SRC))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from orientation_tables import format_ori
from sim_env import MULTI_TURN_SYSTEM_PROMPT, ToyBlocksSim
from verifier import parse_model_response, parse_pddl_goal


DEFAULT_MODEL = "/mnt/ssd/data/checkpoints/gemma-4-e2b-toyblocks-grpo"
DEFAULT_TEST_OOD = "/mnt/ssd/data/toyblocks/processed/halo_grpo_test_ood.jsonl"

OPEN_LOOP_SYSTEM_PROMPT = (
    "You are a robot tabletop spatial planner. Think briefly inside <think>...</think>, "
    "then output a JSON array of actions inside a ```json ... ``` block.\n"
    "Valid actions:\n"
    '- {"skill": "stack", "block": "<B>", "on": "<A>"}\n'
    '- {"skill": "place_on_table", "block": "<B>", "target_xy": [x, y]}\n'
    '- {"skill": "flip", "block": "<B>", "direction": "left"|"right"|"forward"|"backward"}\n'
    '- {"skill": "rotate", "block": "<B>", "direction": "cw"|"ccw"}'
)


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
            ori_blocks = {
                sub[1]
                for sub in c[1:]
                if isinstance(sub, list) and len(sub) == 3 and sub[0] == "ori_of"
            }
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


def _extract_pddl_section(text: str, section: str) -> str:
    """Extract balanced parenthesized body of `(:section ...)` from PDDL."""
    # Strip PDDL line comments
    clean = "\n".join(line.split(";", 1)[0] for line in text.splitlines())
    idx = clean.find(f"(:{section}")
    if idx < 0:
        raise ValueError(f"Section (:{section} not found in PDDL")
    depth = 0
    start = idx
    for i in range(idx, len(clean)):
        if clean[i] == "(":
            depth += 1
        elif clean[i] == ")":
            depth -= 1
            if depth == 0:
                return clean[start : i + 1]
    raise ValueError(f"Unbalanced parens in (:{section}")


def parse_pddl_problem_to_state(pddl_path: Path) -> dict[str, Any]:
    """Parse a ToyBlocks PDDL file into initial_state + pddl_goal suitable for ToyBlocksSim."""
    text = pddl_path.read_text()
    init_sec = _extract_pddl_section(text, "init")
    goal_sec = _extract_pddl_section(text, "goal")

    # Goal body inside (:goal <expr>)
    inner_goal = goal_sec[len("(:goal") : -1].strip()

    on_map: dict[str, str] = {}
    on_table: set[str] = set()
    clear_set: set[str] = set()
    ori_map: dict[str, str] = {}
    all_blocks: set[str] = set()

    for pred in re.findall(r"\([^()]+\)", init_sec):
        parts = pred.strip("()").split()
        if not parts:
            continue
        op = parts[0]
        if op == "on_table" and len(parts) >= 2:
            on_table.add(parts[1])
            all_blocks.add(parts[1])
        elif op == "on" and len(parts) == 3:
            on_map[parts[1]] = parts[2]
            all_blocks.update((parts[1], parts[2]))
        elif op == "clear" and len(parts) == 2:
            clear_set.add(parts[1])
            all_blocks.add(parts[1])
        elif op == "ori_of" and len(parts) == 3:
            ori_map[parts[1]] = parts[2]
            all_blocks.add(parts[1])

    blocked_by: dict[str, str] = {below: above for above, below in on_map.items()}
    blocks: dict[str, dict[str, Any]] = {}
    block_size = 0.042
    sorted_names = sorted(all_blocks)
    # Deterministic synthetic tabletop positions if live poses were not supplied
    for idx, bname in enumerate(sorted_names):
        px = 0.48 + 0.08 * (idx // 2)
        py = -0.14 + 0.14 * (idx % 2)
        pz = 0.021
        blocks[bname] = {
            "pos": [round(px, 3), round(py, 3), round(pz, 3)],
            "ori": ori_map.get(bname, "o1"),
            "on_table": bname in on_table and bname not in on_map,
            "on": on_map.get(bname),
            "clear": (bname in clear_set) and (bname not in blocked_by),
            "blocked_by": blocked_by.get(bname),
        }
    # Adjust stacked z/xy coordinates
    for bname, b in blocks.items():
        if b["on"] and b["on"] in blocks:
            parent = blocks[b["on"]]
            b["pos"] = [parent["pos"][0], parent["pos"][1], round(parent["pos"][2] + block_size, 3)]

    workspace = {"x_min": 0.35, "x_max": 0.68, "y_min": -0.33, "y_max": 0.33}
    return {
        "problem_name": pddl_path.stem,
        "pddl_path": str(pddl_path.resolve()),
        "pddl_goal": inner_goal,
        "initial_state": {
            "blocks": blocks,
            "workspace": workspace,
            "block_size": block_size,
        },
        "expert_steps": 4,
    }


class LocalGemma4Planner:
    def __init__(self, model_path: str, dtype: str = "bfloat16") -> None:
        t0 = time.time()
        print(f"[Gemma4] Loading {model_path} on CUDA ({dtype})...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch_dtype,
            device_map="cuda",
        )
        self.model.eval()
        alloc_gb = torch.cuda.memory_allocated() / 1e9
        print(
            f"[Gemma4] Loaded in {time.time() - t0:.1f}s | VRAM allocated: {alloc_gb:.2f} GB",
            flush=True,
        )

    @torch.inference_mode()
    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> tuple[str, dict[str, Any]]:
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        in_len = inputs["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            torch.manual_seed(seed)
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
        else:
            gen_kwargs["do_sample"] = False

        t0 = time.time()
        out_ids = self.model.generate(**inputs, **gen_kwargs)
        dt = time.time() - t0
        gen_ids = out_ids[0, in_len:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        n_tok = int(gen_ids.shape[0])
        return text, {
            "prompt_tokens": int(in_len),
            "generated_tokens": n_tok,
            "latency_s": round(dt, 3),
            "tok_per_s": round(n_tok / max(dt, 1e-6), 1),
        }

    def solve_closed_loop(
        self,
        ground_truth: dict[str, Any],
        max_turns: int = 4,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        init_state = ground_truth["initial_state"]
        user_prompt = format_serialized_prompt(
            ground_truth["pddl_goal"],
            init_state["blocks"],
            init_state["workspace"],
            init_state["block_size"],
        )
        sys_prompt = MULTI_TURN_SYSTEM_PROMPT if max_turns > 1 else OPEN_LOOP_SYSTEM_PROMPT
        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        sim = ToyBlocksSim(ground_truth, max_turns=max_turns)
        turns_log: list[dict[str, Any]] = []
        executed_actions: list[dict[str, Any]] = []
        valid_blocks = set(sim.blocks.keys())

        for turn_idx in range(max_turns):
            resp, stats = self.generate(messages, temperature=temperature, seed=seed + turn_idx)
            fmt_ok, actions, schema_err, think_text = parse_model_response(resp, valid_blocks)
            step_res = sim.step(resp)
            if fmt_ok and actions and step_res.actions_executed > 0:
                executed_actions.extend(actions[: step_res.actions_executed])
            turns_log.append(
                {
                    "turn": turn_idx + 1,
                    "response": resp,
                    "think": think_text,
                    "proposed_actions": actions or [],
                    "actions_executed": step_res.actions_executed,
                    "failure_reason": step_res.failure_reason,
                    "goal_success": step_res.goal_success,
                    "stats": stats,
                }
            )
            messages.append({"role": "assistant", "content": resp})
            if step_res.done:
                break
            messages.append({"role": "user", "content": step_res.observation})

        reward, breakdown = sim.score_episode()
        return {
            "problem_name": ground_truth.get("problem_name", ground_truth.get("episode_uid", "unknown")),
            "pddl_path": ground_truth.get("pddl_path"),
            "pddl_goal": ground_truth["pddl_goal"],
            "initial_state": init_state,
            "goal_success": sim.goal_success,
            "turns_used": sim.turns_used,
            "reward": reward,
            "breakdown": breakdown,
            "last_failure_reason": sim.last_failure_reason,
            "executed_actions": executed_actions,
            "turns": turns_log,
        }


def run_pddl_mode(args: argparse.Namespace, planner: LocalGemma4Planner) -> None:
    results = []
    if args.scene_json:
        scenes = json.loads(Path(args.scene_json).read_text())
        if isinstance(scenes, dict):
            scenes = [scenes]
        for gt in scenes:
            res = planner.solve_closed_loop(
                gt, max_turns=args.max_turns, temperature=args.temperature, seed=args.seed
            )
            results.append(res)
    else:
        for p in args.pddl:
            gt = parse_pddl_problem_to_state(Path(p))
            res = planner.solve_closed_loop(
                gt, max_turns=args.max_turns, temperature=args.temperature, seed=args.seed
            )
            results.append(res)

    for r in results:
        t1 = r["turns"][0]["stats"]
        print(
            f"[PLAN] {r['problem_name']}: success={r['goal_success']} "
            f"turns={r['turns_used']} steps={len(r['executed_actions'])} "
            f"latency={t1['latency_s']}s ({t1['tok_per_s']} tok/s)",
            flush=True,
        )
        print("  Actions:", json.dumps(r["executed_actions"]), flush=True)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results if len(results) > 1 else results[0], indent=2))
        print(f"[SAVED] {out_path}", flush=True)


def run_test_ood_mode(args: argparse.Namespace, planner: LocalGemma4Planner) -> None:
    rows = []
    with open(args.test_ood) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if args.limit > 0:
        # Stratified sample across rotate, reorient, and pnp
        rot = [r for r in rows if r["ground_truth"].get("has_rotate")]
        reo = [r for r in rows if r["ground_truth"].get("has_reorient") and not r["ground_truth"].get("has_rotate")]
        pnp = [r for r in rows if not r["ground_truth"].get("has_reorient")]
        k = max(1, args.limit // 3)
        rows = (rot[:k] + reo[:k] + pnp[: args.limit - 2 * k])[: args.limit]

    ok = 0
    t0 = time.time()
    out_rows = []
    for idx, rec in enumerate(rows):
        gt = rec["ground_truth"]
        res = planner.solve_closed_loop(
            gt, max_turns=args.max_turns, temperature=args.temperature, seed=args.seed
        )
        ok += int(res["goal_success"])
        out_rows.append(res)
        print(
            f"  [{idx+1:2d}/{len(rows)}] {gt['episode_uid']} "
            f"(rot={gt.get('has_rotate')}, reo={gt.get('has_reorient')}, expert={gt.get('expert_steps')}): "
            f"ok={res['goal_success']} turns={res['turns_used']} "
            f"steps={len(res['executed_actions'])} ({res['turns'][0]['stats']['tok_per_s']} tok/s)",
            flush=True,
        )
    dt = time.time() - t0
    print(
        f"\n[RTX 3090 TEST_OOD SUMMARY] {ok}/{len(rows)} = {100.0*ok/max(1,len(rows)):.1f}% "
        f"(max_turns={args.max_turns}, temp={args.temperature}, total={dt:.1f}s)",
        flush=True,
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_rows, indent=2))
        print(f"[SAVED] {out_path}", flush=True)


def run_serve_mode(args: argparse.Namespace, planner: LocalGemma4Planner) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/plan":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            res = planner.solve_closed_loop(
                payload["ground_truth"],
                max_turns=int(payload.get("max_turns", args.max_turns)),
                temperature=float(payload.get("temperature", args.temperature)),
                seed=int(payload.get("seed", args.seed)),
            )
            body = json.dumps(res).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *a: Any) -> None:
            print(f"[HTTP] {fmt % a}", flush=True)

    srv = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[Gemma4 Server] Listening on http://127.0.0.1:{args.port}/plan", flush=True)
    srv.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--mode", choices=("pddl", "test_ood", "serve"), default="pddl")
    ap.add_argument("--pddl", nargs="*", default=[])
    ap.add_argument("--scene-json", default=None)
    ap.add_argument("--test-ood", default=DEFAULT_TEST_OOD)
    ap.add_argument("--limit", type=int, default=15)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    planner = LocalGemma4Planner(args.model)
    if args.mode == "pddl":
        run_pddl_mode(args, planner)
    elif args.mode == "test_ood":
        run_test_ood_mode(args, planner)
    else:
        run_serve_mode(args, planner)


if __name__ == "__main__":
    main()
