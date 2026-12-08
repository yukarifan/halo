"""Halo multi-turn closed-loop ToyBlocks spatial planning environment (`environment_type: toyblocks`).

Wraps `toyblocks/src/sim_env.py` (`ToyBlocksSim`) as a standard Halo `EnvironmentBase` subclass so it works with:
- Halo's Async Environmental GRPO (`scripts/training/grpo/environmental.py`)
- Halo's environment eval runner (`scripts/environments/inference/eval_env.py`)
- Batched Modal multi-turn rollouts (`toyblocks/modal_run.py::eval_multiturn`, `rollout_multiturn`)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_INVALID_KEY, EPISODE_INVALID_REASON_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory, task_prompt
from halo.inference.response import ENGINE_CUT_FINISH_REASONS
from halo.rewards.samples import CUT_TOOL_CALLS_KEY

_TOYBLOCKS_SRC = Path(__file__).resolve().parents[2] / "toyblocks" / "src"
if str(_TOYBLOCKS_SRC) not in sys.path:
    sys.path.insert(0, str(_TOYBLOCKS_SRC))

from sim_env import MULTI_TURN_SYSTEM_PROMPT, ToyBlocksSim  # noqa: E402


class ToyBlocksEnvironment(EnvironmentBase):
    """Stateful closed-loop 3D tabletop spatial manipulation simulator (24-state cube algebra + 2D collisions + PDDL)."""

    DEFAULT_MAX_TURNS: int = 4
    requires_answer: bool = True
    SHAPING_COMPONENTS: tuple[str, ...] = ("efficiency", "progress")
    system_prompt: str | None = MULTI_TURN_SYSTEM_PROMPT

    LENGTH_CUTOFF_NUDGE: str = (
        "Your previous response hit the token limit before completing the JSON action array. "
        "Keep your <think>...</think> brief and output the remaining JSON actions inside ```json ... ```."
    )
    LENGTH_CUTOFF_NUDGE_NO_REASONING: str = (
        "Your previous response hit the token limit. Output a concise JSON action array inside ```json ... ```."
    )
    EMPTY_TURN_NUDGE: str = (
        "Your previous response was empty. Think briefly inside <think>...</think> and output "
        "the JSON action array inside ```json ... ```."
    )
    EMPTY_TURN_NUDGE_NO_REASONING: str = (
        "Your previous response was empty. Output a JSON action array inside ```json ... ```."
    )

    def __init__(
        self,
        *,
        clearance: float = 0.005,
        max_total_actions: int = 24,
        system_prompt: str | None = MULTI_TURN_SYSTEM_PROMPT,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.clearance = float(clearance)
        self.max_total_actions = int(max_total_actions)
        self.system_prompt = system_prompt

    @staticmethod
    def _extract_ground_truth(context: dict[str, Any] | None) -> dict[str, Any] | None:
        ctx = context or {}
        gt = ctx.get("ground_truth") or ctx.get("answer")
        if isinstance(gt, str):
            try:
                gt = json.loads(gt)
            except json.JSONDecodeError:
                return None
        if isinstance(gt, dict) and "initial_state" in gt and "pddl_goal" in gt:
            return gt
        return None

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        user_text = task_prompt(prompt)
        gt = self._extract_ground_truth(context)
        sim = (
            ToyBlocksSim(
                gt,
                max_turns=self.max_turns,
                clearance=self.clearance,
                max_total_actions=self.max_total_actions,
            )
            if gt is not None
            else None
        )
        slices: dict[str, str] = {}
        if gt is not None:
            slices["task_type"] = "rotate" if gt.get("has_rotate") else ("reorient" if gt.get("has_reorient") else "pick_place")
            slices["horizon"] = "steps_7_8" if int(gt.get("expert_steps", 0)) >= 7 else "steps_2_6"
        return self._init_trajectory(
            user_text,
            context=context,
            system_prompt=self.system_prompt,
            extra_info={"sim": sim, "slices": slices},
        )

    def _step_single(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        ctx = context or {}
        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(trajectory, in_tool_call=bool(ctx.get(CUT_TOOL_CALLS_KEY)))
        if not action or not action.strip():
            return self._recover_empty_turn(trajectory)

        sim: ToyBlocksSim | None = trajectory.info.get("sim")
        if sim is None:
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = "missing_ground_truth"
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={"error": "missing_ground_truth"})

        step_res = sim.step(action)
        if step_res.goal_success:
            trajectory.info[COMPLETED_KEY] = True
            return StepOutcome(
                trajectory=trajectory,
                reward=0.0,
                done=True,
                truncated=False,
                info={"goal_success": True, "turns_used": sim.turns_used},
            )

        if step_res.done:
            return StepOutcome(
                trajectory=trajectory,
                reward=0.0,
                done=True,
                truncated=True,
                info={"goal_success": False, "failure_reason": step_res.failure_reason},
            )

        trajectory.add_message(Message.user(step_res.observation))
        return StepOutcome(
            trajectory=trajectory,
            reward=0.0,
            done=False,
            truncated=False,
            info={"actions_executed": step_res.actions_executed, "failure_reason": step_res.failure_reason},
        )

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        sim: ToyBlocksSim | None = trajectory.info.get("sim")
        if sim is None:
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = "missing_ground_truth"
            return EpisodeGrade(0.0)
        _, comp = sim.score_episode()
        return EpisodeGrade(
            objective=comp["objective"],
            shaping={"efficiency": comp["efficiency"], "progress": comp["progress"]},
        )

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        sim: ToyBlocksSim | None = trajectory.info.get("sim")
        if sim is not None:
            metrics["outcome/goal_success"] = 1.0 if sim.goal_success else 0.0
            metrics["outcome/turn1_success"] = 1.0 if sim.turn1_success else 0.0
            metrics["outcome/recovered"] = 1.0 if (sim.goal_success and sim.turns_used > 1) else 0.0
            metrics["episode/turns_used"] = float(sim.turns_used)
            metrics["episode/total_actions"] = float(sim.total_executed_actions)
            metrics["episode/format_errors"] = float(sim.format_errors)
        return metrics
