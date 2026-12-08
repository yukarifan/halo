#!/usr/bin/env python3
"""Part 2: Deterministic Pure-Python PDDL + 2D Spatial + 3D Discrete Orientation Verifier.

Used both for validating extracted expert demonstrations (mandatory >=95% gate)
and as the zero-simulation reward function for Halo GRPO post-training.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from orientation_tables import (
    FLIP_DIRECTIONS,
    ROTATE_DIRECTIONS,
    apply_flip,
    apply_rotate,
)

DEFAULT_EPISODES_PATH = Path("/mnt/ssd/data/toyblocks/intermediate/clean_episodes.jsonl")
DEFAULT_VERIFIED_PATH = Path("/mnt/ssd/data/toyblocks/intermediate/verified_episodes.jsonl")
DEFAULT_REPORT_PATH = Path("reports/verifier_report.json")

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\[.*?\])\s*```", re.DOTALL)

HINT_LEAK_PATTERNS = [
    re.compile(r"\bthe\s+given\s+plan\b", re.IGNORECASE),
    re.compile(r"\bgiven\s+plan\b", re.IGNORECASE),
    re.compile(r"\bexpert(?:\s+plan|\s+demonstration|\s+solution)?\b", re.IGNORECASE),
    re.compile(r"\bhint\b", re.IGNORECASE),
    re.compile(r"\breference\s+plan\b", re.IGNORECASE),
]


@dataclass
class VerificationResult:
    reward: float
    format_valid: bool
    goal_success: bool
    all_steps_valid: bool
    valid_steps: int
    pred_steps: int
    valid_step_ratio: float
    initial_satisfied_conjuncts: int
    satisfied_conjuncts: int
    total_conjuncts: int
    failure_reason: str | None = None
    failed_step_index: int | None = None
    has_hint_leak: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def tokenize_sexpr(s: str) -> list[str]:
    return re.findall(r"\(|\)|[^\s()]+", s)


def parse_sexpr(tokens: list[str], pos: int = 0) -> tuple[Any, int]:
    if pos >= len(tokens):
        raise ValueError("Unexpected end of PDDL tokens")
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


def eval_pddl_node(node: Any, blocks: dict[str, dict[str, Any]]) -> bool:
    if not isinstance(node, list) or not node:
        return False
    op = node[0]
    if op == "and":
        return all(eval_pddl_node(child, blocks) for child in node[1:])
    if op == "or":
        return any(eval_pddl_node(child, blocks) for child in node[1:])
    if op == "not" and len(node) == 2:
        return not eval_pddl_node(node[1], blocks)
    if op == "on" and len(node) == 3:
        b, below = node[1], node[2]
        return b in blocks and blocks[b].get("on") == below
    if op == "on_table" and len(node) >= 2:
        b = node[1]
        return b in blocks and bool(blocks[b].get("on_table"))
    if op == "clear" and len(node) == 2:
        b = node[1]
        return b in blocks and bool(blocks[b].get("clear"))
    if op == "ori_of" and len(node) == 3:
        b, target_ori = node[1], node[2]
        return b in blocks and blocks[b].get("ori") == target_ori
    raise ValueError(f"Unsupported PDDL predicate in verifier: {node!r}")


def evaluate_pddl_goal(pddl_goal: str, blocks: dict[str, dict[str, Any]]) -> tuple[int, int]:
    conjuncts = parse_pddl_goal(pddl_goal)
    sat = sum(1 for c in conjuncts if eval_pddl_node(c, blocks))
    return sat, len(conjuncts)


def check_hint_leak(think_text: str) -> bool:
    return any(p.search(think_text) for p in HINT_LEAK_PATTERNS)


def validate_action_schema(actions: Any, valid_blocks: set[str]) -> tuple[bool, str | None]:
    if not isinstance(actions, list):
        return False, "actions_not_a_list"
    for i, act in enumerate(actions):
        if not isinstance(act, dict):
            return False, f"step_{i}_not_dict"
        skill = act.get("skill")
        blk = act.get("block")
        if not isinstance(blk, str) or blk not in valid_blocks:
            return False, f"step_{i}_invalid_block:{blk!r}"
        if skill == "stack":
            on = act.get("on")
            if not isinstance(on, str) or on not in valid_blocks:
                return False, f"step_{i}_invalid_on_block:{on!r}"
        elif skill == "place_on_table":
            xy = act.get("target_xy")
            if (
                not isinstance(xy, (list, tuple))
                or len(xy) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in xy)
            ):
                return False, f"step_{i}_invalid_target_xy:{xy!r}"
        elif skill == "flip":
            d = act.get("direction")
            if d not in FLIP_DIRECTIONS:
                return False, f"step_{i}_invalid_flip_direction:{d!r}"
        elif skill == "rotate":
            d = act.get("direction")
            if d not in ROTATE_DIRECTIONS:
                return False, f"step_{i}_invalid_rotate_direction:{d!r}"
        else:
            return False, f"step_{i}_unknown_skill:{skill!r}"
    return True, None


def parse_model_response(
    response_text: str, valid_blocks: set[str]
) -> tuple[bool, list[dict[str, Any]] | None, str | None, bool]:
    """Parse `<think>...</think>` + JSON action array.

    Returns (format_valid, actions, error_reason, has_hint_leak).
    """
    if not isinstance(response_text, str) or not response_text.strip():
        return False, None, "empty_response", False

    m_think = THINK_RE.search(response_text)
    if not m_think:
        return False, None, "missing_think_block", False
    think_body = m_think.group(1).strip()
    if not think_body:
        return False, None, "empty_think_block", False
    has_leak = check_hint_leak(think_body)

    after_think = response_text[m_think.end() :].strip()
    if not after_think:
        return False, None, "missing_json_after_think", has_leak

    m_fence = JSON_FENCE_RE.search(after_think)
    if m_fence:
        json_str = m_fence.group(1)
    else:
        # Try bare JSON array starting at first '[' to last ']'
        start = after_think.find("[")
        end = after_think.rfind("]")
        if start == -1 or end == -1 or end < start:
            return False, None, "no_json_array_found", has_leak
        json_str = after_think[start : end + 1]

    try:
        parsed = json.loads(json_str)
    except json.JSONDecodeError:
        return False, None, "json_decode_error", has_leak

    ok, err = validate_action_schema(parsed, valid_blocks)
    if not ok:
        return False, None, err, has_leak
    return True, parsed, None, has_leak


def verify_plan(
    actions: list[dict[str, Any]],
    initial_state: dict[str, Any],
    pddl_goal: str,
    expert_steps: int,
    *,
    clearance: float = 0.005,
    format_valid: bool = True,
    has_hint_leak: bool = False,
) -> VerificationResult:
    """Deterministically simulate `actions` from `initial_state` and compute GRPO reward."""
    blocks = copy.deepcopy(initial_state["blocks"])
    workspace = initial_state["workspace"]
    block_size = float(initial_state["block_size"])
    valid_blocks = set(blocks.keys())

    init_sat, total_conj = evaluate_pddl_goal(pddl_goal, blocks)

    if not format_valid:
        return VerificationResult(
            reward=0.0,
            format_valid=False,
            goal_success=False,
            all_steps_valid=False,
            valid_steps=0,
            pred_steps=0,
            valid_step_ratio=0.0,
            initial_satisfied_conjuncts=init_sat,
            satisfied_conjuncts=init_sat,
            total_conjuncts=total_conj,
            failure_reason="format_invalid",
            has_hint_leak=has_hint_leak,
        )

    ok_schema, schema_err = validate_action_schema(actions, valid_blocks)
    if not ok_schema:
        return VerificationResult(
            reward=0.0,
            format_valid=False,
            goal_success=False,
            all_steps_valid=False,
            valid_steps=0,
            pred_steps=len(actions) if isinstance(actions, list) else 0,
            valid_step_ratio=0.0,
            initial_satisfied_conjuncts=init_sat,
            satisfied_conjuncts=init_sat,
            total_conjuncts=total_conj,
            failure_reason=schema_err,
            has_hint_leak=has_hint_leak,
        )

    # Estimate table z from current table blocks
    table_zs = [b["pos"][2] for b in blocks.values() if b.get("on_table")]
    table_z = float(min(table_zs)) if table_zs else block_size / 2.0

    def detach(bname: str) -> None:
        parent = blocks[bname].get("on")
        if parent is not None and parent in blocks:
            blocks[parent]["clear"] = True
            blocks[parent]["blocked_by"] = None
        blocks[bname]["on"] = None

    valid_steps = 0
    failure_reason: str | None = None
    failed_step_index: int | None = None

    for idx, act in enumerate(actions):
        skill = act["skill"]
        bname = act["block"]
        b = blocks[bname]

        if not b["clear"]:
            failure_reason = f"precondition_block_not_clear:{bname}(blocked_by={b.get('blocked_by')})"
            failed_step_index = idx
            break

        if skill == "stack":
            target = act["on"]
            if target == bname:
                failure_reason = f"precondition_stack_self:{bname}"
                failed_step_index = idx
                break
            t = blocks[target]
            if not t["clear"]:
                failure_reason = f"precondition_target_not_clear:{target}(blocked_by={t.get('blocked_by')})"
                failed_step_index = idx
                break
            detach(bname)
            b["on"] = target
            b["on_table"] = False
            b["pos"] = [t["pos"][0], t["pos"][1], round(t["pos"][2] + block_size, 4)]
            t["clear"] = False
            t["blocked_by"] = bname

        elif skill == "place_on_table":
            tx, ty = float(act["target_xy"][0]), float(act["target_xy"][1])
            eps = 1e-6
            if not (
                workspace["x_min"] - eps <= tx <= workspace["x_max"] + eps
                and workspace["y_min"] - eps <= ty <= workspace["y_max"] + eps
            ):
                failure_reason = f"out_of_bounds:{bname}->{[tx, ty]}"
                failed_step_index = idx
                break

            min_sep = block_size + clearance
            collided_with = None
            for other_name, other in blocks.items():
                if other_name == bname or not other.get("on_table"):
                    continue
                ox, oy = other["pos"][0], other["pos"][1]
                chebyshev = max(abs(tx - ox), abs(ty - oy))
                if chebyshev < min_sep:
                    collided_with = (other_name, round(chebyshev, 4), round(min_sep, 4))
                    break
            if collided_with is not None:
                failure_reason = (
                    f"collision:{bname}->{[tx, ty]}_with_{collided_with[0]}"
                    f"(dist={collided_with[1]}<{collided_with[2]})"
                )
                failed_step_index = idx
                break

            detach(bname)
            b["on_table"] = True
            b["pos"] = [tx, ty, table_z]

        elif skill == "flip":
            if not b.get("on_table"):
                failure_reason = f"precondition_flip_not_on_table:{bname}(on={b.get('on')})"
                failed_step_index = idx
                break
            cur_ori = b.get("ori")
            if not cur_ori:
                failure_reason = f"missing_ori_for_flip:{bname}"
                failed_step_index = idx
                break
            b["ori"] = apply_flip(cur_ori, act["direction"])

        elif skill == "rotate":
            if not b.get("on_table"):
                failure_reason = f"precondition_rotate_not_on_table:{bname}(on={b.get('on')})"
                failed_step_index = idx
                break
            cur_ori = b.get("ori")
            if not cur_ori:
                failure_reason = f"missing_ori_for_rotate:{bname}"
                failed_step_index = idx
                break
            b["ori"] = apply_rotate(cur_ori, act["direction"])

        valid_steps += 1

    pred_steps = len(actions)
    all_steps_valid = (failure_reason is None) and (pred_steps > 0)
    valid_step_ratio = (valid_steps / pred_steps) if pred_steps > 0 else 0.0

    final_sat, _ = evaluate_pddl_goal(pddl_goal, blocks)
    goal_success = (final_sat == total_conj) and (failure_reason is None) and (pred_steps > 0)

    # Reward breakdown (max 1.00):
    # - Format validity: +0.10
    # - PDDL net goal progress (anti-no-op hacking): +0.30
    # - Exact goal success: +0.50
    # - Step efficiency bonus (when goal_success): +0.10 * min(1.0, expert_steps / pred_steps)
    reward = 0.10
    if goal_success:
        efficiency = min(1.0, expert_steps / max(1, pred_steps))
        reward += 0.30 + 0.50 + 0.10 * efficiency
    elif pred_steps > 0 and valid_steps > 0:
        remaining = max(1, total_conj - init_sat)
        net_progress = max(0.0, (final_sat - init_sat) / remaining)
        reward += 0.30 * valid_step_ratio * net_progress

    return VerificationResult(
        reward=round(reward, 6),
        format_valid=True,
        goal_success=goal_success,
        all_steps_valid=all_steps_valid,
        valid_steps=valid_steps,
        pred_steps=pred_steps,
        valid_step_ratio=round(valid_step_ratio, 4),
        initial_satisfied_conjuncts=init_sat,
        satisfied_conjuncts=final_sat,
        total_conjuncts=total_conj,
        failure_reason=failure_reason,
        failed_step_index=failed_step_index,
        has_hint_leak=has_hint_leak,
    )


def verify_response(
    response_text: str,
    ground_truth: dict[str, Any],
    *,
    clearance: float = 0.005,
) -> VerificationResult:
    """Halo GRPO entry point: parse full model completion and compute reward."""
    initial_state = ground_truth["initial_state"]
    valid_blocks = set(initial_state["blocks"].keys())
    fmt_ok, actions, err, has_leak = parse_model_response(response_text, valid_blocks)
    if not fmt_ok or actions is None:
        init_sat, total_conj = evaluate_pddl_goal(ground_truth["pddl_goal"], initial_state["blocks"])
        return VerificationResult(
            reward=0.0,
            format_valid=False,
            goal_success=False,
            all_steps_valid=False,
            valid_steps=0,
            pred_steps=0,
            valid_step_ratio=0.0,
            initial_satisfied_conjuncts=init_sat,
            satisfied_conjuncts=init_sat,
            total_conjuncts=total_conj,
            failure_reason=err,
            has_hint_leak=has_leak,
        )
    return verify_plan(
        actions=actions,
        initial_state=initial_state,
        pddl_goal=ground_truth["pddl_goal"],
        expert_steps=int(ground_truth["expert_steps"]),
        clearance=clearance,
        format_valid=True,
        has_hint_leak=has_leak,
    )


def run_self_test(
    episodes_path: Path,
    verified_out: Path | None,
    report_path: Path,
    clearance: float,
) -> dict[str, Any]:
    episodes = [json.loads(line) for line in open(episodes_path)]
    passed: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    fail_reasons: Counter[str] = Counter()

    by_group = {
        "overall": {"total": 0, "passed": 0},
        "no_reorient": {"total": 0, "passed": 0},
        "has_reorient": {"total": 0, "passed": 0},
        "has_flip": {"total": 0, "passed": 0},
        "has_rotate": {"total": 0, "passed": 0},
    }

    for ep in episodes:
        # Test full response wrapper to verify parser + simulator end-to-end
        wrapped = f"<think>Plan the required block operations cleanly.</think>\n```json\n{json.dumps(ep['expert_plan'])}\n```"
        gt = {
            "initial_state": ep["initial_state"],
            "pddl_goal": ep["pddl_goal"],
            "expert_steps": ep["num_skill_steps"],
        }
        res = verify_response(wrapped, gt, clearance=clearance)

        by_group["overall"]["total"] += 1
        key = "has_reorient" if ep["has_reorient"] else "no_reorient"
        by_group[key]["total"] += 1
        if ep.get("has_flip"):
            by_group["has_flip"]["total"] += 1
        if ep.get("has_rotate"):
            by_group["has_rotate"]["total"] += 1

        if res.goal_success:
            assert abs(res.reward - 1.0) < 1e-6, f"Expected reward 1.0 on expert plan, got {res.reward}"
            by_group["overall"]["passed"] += 1
            by_group[key]["passed"] += 1
            if ep.get("has_flip"):
                by_group["has_flip"]["passed"] += 1
            if ep.get("has_rotate"):
                by_group["has_rotate"]["passed"] += 1
            passed.append(ep)
        else:
            reason_tag = (res.failure_reason or "goal_not_satisfied").split(":")[0]
            fail_reasons[reason_tag] += 1
            failed.append(
                {
                    "episode_uid": ep["episode_uid"],
                    "subset": ep["subset"],
                    "has_reorient": ep["has_reorient"],
                    "num_skill_steps": ep["num_skill_steps"],
                    "pddl_goal": ep["pddl_goal"],
                    "expert_plan": ep["expert_plan"],
                    "result": res.to_dict(),
                }
            )

    if verified_out is not None:
        verified_out.parent.mkdir(parents=True, exist_ok=True)
        with open(verified_out, "w") as f:
            for ep in passed:
                f.write(json.dumps(ep) + "\n")

    rates = {
        k: {
            **v,
            "pass_rate": round(v["passed"] / v["total"], 4) if v["total"] else 1.0,
        }
        for k, v in by_group.items()
    }

    report = {
        "episodes_path": str(episodes_path),
        "verified_episodes_path": str(verified_out) if verified_out else None,
        "clearance_m": clearance,
        "pass_rates": rates,
        "meets_95_gate_overall": rates["overall"]["pass_rate"] >= 0.95,
        "meets_95_gate_no_reorient": rates["no_reorient"]["pass_rate"] >= 0.95,
        "meets_95_gate_has_reorient": rates["has_reorient"]["pass_rate"] >= 0.95,
        "failure_reason_counts": dict(fail_reasons.most_common()),
        "failed_samples": failed[:15],
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("=== Verifier Self-Test Results ===")
    for k, v in rates.items():
        print(f"  {k:12s}: {v['passed']}/{v['total']} ({v['pass_rate']*100:.2f}%)")
    if fail_reasons:
        print("  Failure reasons:", dict(fail_reasons.most_common()))
    print(f"Saved report to {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 2: Run pure-Python verifier self-test.")
    parser.add_argument("--episodes", type=Path, default=DEFAULT_EPISODES_PATH)
    parser.add_argument("--verified-out", type=Path, default=DEFAULT_VERIFIED_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--clearance", type=float, default=0.005)
    args = parser.parse_args()
    run_self_test(args.episodes, args.verified_out, args.report, args.clearance)


if __name__ == "__main__":
    main()
