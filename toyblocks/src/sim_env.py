#!/usr/bin/env python3
"""Stateful closed-loop ToyBlocks tabletop simulator for multi-turn RL & evaluation.

Zero external dependencies beyond the Python standard library + `toyblocks/src/{verifier,orientation_tables}.py`.
Can run 100s–1000s of parallel environments on CPU (<0.1 ms/step) inside Modal vLLM containers or Halo Ray actors.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from orientation_tables import format_ori
from verifier import (
    apply_flip,
    apply_rotate,
    eval_pddl_node,
    evaluate_pddl_goal,
    parse_model_response,
    parse_pddl_goal,
)

MULTI_TURN_SYSTEM_PROMPT = (
    "You are a robot tabletop spatial planner operating in a closed-loop simulator. "
    "On each turn, think briefly inside <think>...</think>, then output a JSON array of actions "
    "inside a ```json ... ``` block.\n"
    "Valid actions:\n"
    '- {"skill": "stack", "block": "<B>", "on": "<A>"}\n'
    '- {"skill": "place_on_table", "block": "<B>", "target_xy": [x, y]}\n'
    '- {"skill": "flip", "block": "<B>", "direction": "left"|"right"|"forward"|"backward"}\n'
    '- {"skill": "rotate", "block": "<B>", "direction": "cw"|"ccw"}\n'
    "The simulator executes your actions in order, stops on any invalid precondition/collision, "
    "and returns the updated block state if the goal is not yet satisfied so you can continue or recover."
)


def _format_pddl_node(node: Any) -> str:
    if isinstance(node, list):
        return "(" + " ".join(_format_pddl_node(x) for x in node) + ")"
    return str(node)


@dataclass
class SimStepResult:
    turn: int
    format_valid: bool
    actions_proposed: int
    actions_executed: int
    failure_reason: str | None
    goal_success: bool
    satisfied_conjuncts: int
    total_conjuncts: int
    unsatisfied_predicates: list[str] = field(default_factory=list)
    observation: str = ""
    done: bool = False


class ToyBlocksSim:
    """Deterministic closed-loop ToyBlocks simulator for a single episode."""

    def __init__(
        self,
        ground_truth: dict[str, Any],
        *,
        max_turns: int = 4,
        clearance: float = 0.005,
        max_total_actions: int = 24,
    ) -> None:
        self.ground_truth = ground_truth
        self.initial_state = ground_truth["initial_state"]
        self.pddl_goal: str = ground_truth["pddl_goal"]
        self.expert_steps: int = max(1, int(ground_truth.get("expert_steps", 1)))
        self.max_turns = max(1, int(max_turns))
        self.clearance = float(clearance)
        self.max_total_actions = max(1, int(max_total_actions))

        self.blocks: dict[str, dict[str, Any]] = copy.deepcopy(self.initial_state["blocks"])
        self.workspace: dict[str, float] = dict(self.initial_state["workspace"])
        self.block_size: float = float(self.initial_state["block_size"])
        table_zs = [b["pos"][2] for b in self.blocks.values() if b.get("on_table")]
        self.table_z: float = float(min(table_zs)) if table_zs else self.block_size / 2.0

        self.conjuncts = parse_pddl_goal(self.pddl_goal)
        self.init_sat, self.total_conj = evaluate_pddl_goal(self.pddl_goal, self.blocks)

        self.turns_used: int = 0
        self.total_executed_actions: int = 0
        self.total_proposed_actions: int = 0
        self.format_errors: int = 0
        self.execution_errors: int = 0
        self.goal_success: bool = False
        self.done: bool = False
        self.turn1_success: bool = False
        self.last_failure_reason: str | None = None
        self.history: list[SimStepResult] = []

    def _detach(self, bname: str) -> None:
        parent = self.blocks[bname].get("on")
        if parent is not None and parent in self.blocks:
            self.blocks[parent]["clear"] = True
            self.blocks[parent]["blocked_by"] = None
        self.blocks[bname]["on"] = None

    def _unsatisfied_predicates(self) -> list[str]:
        return [_format_pddl_node(c) for c in self.conjuncts if not eval_pddl_node(c, self.blocks)]

    def format_current_state(self) -> str:
        lines = [
            f"Workspace: x in [{self.workspace['x_min']:.2f}, {self.workspace['x_max']:.2f}], "
            f"y in [{self.workspace['y_min']:.2f}, {self.workspace['y_max']:.2f}], "
            f"block_size={self.block_size:.3f}m",
            "Current blocks:",
        ]
        for bname in sorted(self.blocks.keys()):
            b = self.blocks[bname]
            px, py, pz = b["pos"]
            ori_str = f", ori={format_ori(b['ori'])}" if b.get("ori") else ""
            loc_str = "on_table" if b.get("on_table") else f"on={b.get('on')}"
            clr_str = "clear=True" if b.get("clear") else f"clear=False (blocked_by={b.get('blocked_by')})"
            lines.append(f"- {bname}: pos=({px:.3f}, {py:.3f}, {pz:.3f}){ori_str}, {loc_str}, {clr_str}")
        return "\n".join(lines)

    def _execute_one(self, act: dict[str, Any]) -> str | None:
        """Execute a single validated action on `self.blocks`. Returns failure_reason or None."""
        skill = act["skill"]
        bname = act["block"]
        b = self.blocks[bname]

        if not b["clear"]:
            return f"precondition_block_not_clear:{bname}(blocked_by={b.get('blocked_by')})"

        if skill == "stack":
            target = act["on"]
            if target == bname:
                return f"precondition_stack_self:{bname}"
            t = self.blocks[target]
            if not t["clear"]:
                return f"precondition_target_not_clear:{target}(blocked_by={t.get('blocked_by')})"
            self._detach(bname)
            b["on"] = target
            b["on_table"] = False
            b["pos"] = [t["pos"][0], t["pos"][1], round(t["pos"][2] + self.block_size, 4)]
            t["clear"] = False
            t["blocked_by"] = bname
            return None

        if skill == "place_on_table":
            tx, ty = float(act["target_xy"][0]), float(act["target_xy"][1])
            eps = 1e-6
            if not (
                self.workspace["x_min"] - eps <= tx <= self.workspace["x_max"] + eps
                and self.workspace["y_min"] - eps <= ty <= self.workspace["y_max"] + eps
            ):
                return f"out_of_bounds:{bname}->{[tx, ty]}"
            min_sep = self.block_size + self.clearance
            for other_name, other in self.blocks.items():
                if other_name == bname or not other.get("on_table"):
                    continue
                ox, oy = other["pos"][0], other["pos"][1]
                chebyshev = max(abs(tx - ox), abs(ty - oy))
                if chebyshev < min_sep:
                    return (
                        f"collision:{bname}->{[tx, ty]}_with_{other_name}"
                        f"(dist={round(chebyshev, 4)}<{round(min_sep, 4)})"
                    )
            self._detach(bname)
            b["on_table"] = True
            b["pos"] = [tx, ty, self.table_z]
            return None

        if skill == "flip":
            if not b.get("on_table"):
                return f"precondition_flip_not_on_table:{bname}(on={b.get('on')})"
            cur_ori = b.get("ori")
            if not cur_ori:
                return f"missing_ori_for_flip:{bname}"
            b["ori"] = apply_flip(cur_ori, act["direction"])
            return None

        if skill == "rotate":
            if not b.get("on_table"):
                return f"precondition_rotate_not_on_table:{bname}(on={b.get('on')})"
            cur_ori = b.get("ori")
            if not cur_ori:
                return f"missing_ori_for_rotate:{bname}"
            b["ori"] = apply_rotate(cur_ori, act["direction"])
            return None

        return f"unknown_skill:{skill}"

    def step(self, response_text: str) -> SimStepResult:
        """Parse and execute one model turn against the live tabletop state."""
        if self.done:
            return self.history[-1]

        self.turns_used += 1
        valid_blocks = set(self.blocks.keys())
        fmt_ok, actions, schema_err, _ = parse_model_response(response_text, valid_blocks)

        executed = 0
        proposed = 0
        failure_reason: str | None = None

        if not fmt_ok or actions is None:
            self.format_errors += 1
            failure_reason = schema_err or "format_error"
        elif len(actions) == 0:
            self.execution_errors += 1
            failure_reason = "empty_action_list"
        else:
            proposed = len(actions)
            self.total_proposed_actions += proposed
            for idx, act in enumerate(actions):
                if self.total_executed_actions >= self.max_total_actions:
                    failure_reason = f"max_total_actions_exceeded:{self.max_total_actions}"
                    self.execution_errors += 1
                    break
                err = self._execute_one(act)
                if err is not None:
                    failure_reason = f"step_{idx}_{err}"
                    self.execution_errors += 1
                    break
                executed += 1
                self.total_executed_actions += 1
                # Stop early if goal already reached mid-plan? Keep executing full plan (faithful to robot open-loop
                # execution of the batch) — unless the action failed.

        sat, total = evaluate_pddl_goal(self.pddl_goal, self.blocks)
        unsat = self._unsatisfied_predicates()
        goal_reached = (sat == total) and (failure_reason is None) and (self.total_executed_actions > 0)

        if goal_reached:
            self.goal_success = True
            self.done = True
            if self.turns_used == 1:
                self.turn1_success = True
            obs = f"SUCCESS: All {total}/{total} PDDL goal predicates satisfied in {self.turns_used} turn(s) ({self.total_executed_actions} actions)."
        else:
            if failure_reason is None:
                failure_reason = "goal_not_satisfied"
            self.last_failure_reason = failure_reason
            turns_left = self.max_turns - self.turns_used
            if turns_left <= 0:
                self.done = True
                obs = (
                    f"EPISODE ENDED (max_turns={self.max_turns} reached). "
                    f"Last issue: {failure_reason}. Goal progress: {sat}/{total}."
                )
            else:
                if not fmt_ok:
                    status_line = (
                        f"Simulator feedback (turn {self.turns_used}/{self.max_turns}): "
                        f"Format/schema error ({failure_reason}). No actions were executed."
                    )
                elif failure_reason == "goal_not_satisfied":
                    status_line = (
                        f"Simulator feedback (turn {self.turns_used}/{self.max_turns}): "
                        f"Executed all {executed} action(s), but the goal is NOT yet satisfied."
                    )
                else:
                    status_line = (
                        f"Simulator feedback (turn {self.turns_used}/{self.max_turns}): "
                        f"Executed {executed}/{proposed} action(s), then stopped due to error: {failure_reason}."
                    )
                unsat_str = ", ".join(unsat) if unsat else "none"
                obs = (
                    f"{status_line}\n"
                    f"Goal progress: {sat}/{total} predicates satisfied.\n"
                    f"Unsatisfied goal predicates: {unsat_str}\n"
                    f"{self.format_current_state()}\n"
                    f"You have {turns_left} turn(s) left. Think briefly inside <think>...</think> and output "
                    f"ONLY the remaining JSON action array inside ```json ... ``` to satisfy the goal."
                )

        res = SimStepResult(
            turn=self.turns_used,
            format_valid=fmt_ok,
            actions_proposed=proposed,
            actions_executed=executed,
            failure_reason=None if goal_reached else failure_reason,
            goal_success=goal_reached,
            satisfied_conjuncts=sat,
            total_conjuncts=total,
            unsatisfied_predicates=unsat,
            observation=obs,
            done=self.done,
        )
        self.history.append(res)
        return res

    def score_episode(self) -> tuple[float, dict[str, float]]:
        """Return (total_reward in [0, 1], component_breakdown) for RLVR / Offline GRPO."""
        sat, total = evaluate_pddl_goal(self.pddl_goal, self.blocks)
        if self.goal_success:
            step_eff = min(1.0, self.expert_steps / max(1, self.total_executed_actions))
            # Mild turn discount (0.94^(turns-1)): Turn 1 optimal = 1.00, Turn 2 recovery = ~0.95, Turn 3 = ~0.91.
            turn_eff = 0.94 ** max(0, self.turns_used - 1)
            efficiency = round(0.15 * step_eff * turn_eff, 6)
            total_reward = round(0.85 + efficiency, 6)
            return total_reward, {
                "objective": 1.0,
                "efficiency": efficiency,
                "progress": 0.0,
            }

        # Failed episode: small anti-no-op partial credit for net PDDL progress if at least 1 valid turn occurred
        remaining = max(1, total - self.init_sat)
        net_progress = max(0.0, (sat - self.init_sat) / remaining)
        valid_turn_ratio = max(0.0, (self.turns_used - self.format_errors) / max(1, self.turns_used))
        progress = round(0.25 * valid_turn_ratio * net_progress, 6)
        fmt_bonus = 0.05 if (self.format_errors == 0 and self.total_executed_actions > 0) else 0.0
        total_reward = round(fmt_bonus + progress, 6)
        return total_reward, {
            "objective": 0.0,
            "efficiency": 0.0,
            "progress": round(fmt_bonus + progress, 6),
        }
