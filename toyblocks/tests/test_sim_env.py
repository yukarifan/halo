#!/usr/bin/env python3
"""Unit tests for closed-loop ToyBlocksSim simulator (zero external deps)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orientation_tables import apply_flip, apply_rotate
from sim_env import ToyBlocksSim


def _sample_gt() -> dict:
    # block_a at o1 (up=one, front=three, align=front) on table; block_b on top of block_a.
    # Goal: block_a rotated cw from o1 -> target_ori, and block_b stacked on block_a (clear block_b).
    target_ori = apply_rotate("o1", "cw")
    return {
        "episode_uid": "unit_test_001",
        "expert_steps": 3,
        "has_reorient": True,
        "has_flip": False,
        "has_rotate": True,
        "pddl_goal": f"(and (ori_of block_a {target_ori}) (on block_b block_a) (clear block_b))",
        "initial_state": {
            "block_size": 0.05,
            "workspace": {"x_min": 0.30, "x_max": 0.70, "y_min": -0.35, "y_max": 0.35},
            "blocks": {
                "block_a": {
                    "pos": [0.45, 0.0, 0.025],
                    "ori": "o1",
                    "on_table": True,
                    "on": None,
                    "clear": False,
                    "blocked_by": "block_b",
                },
                "block_b": {
                    "pos": [0.45, 0.0, 0.075],
                    "ori": "o1",
                    "on_table": False,
                    "on": "block_a",
                    "clear": True,
                    "blocked_by": None,
                },
            },
        },
    }


def _resp(actions: list[dict]) -> str:
    return f"<think>Execute step(s).</think>\n```json\n{json.dumps(actions)}\n```"


class TestToyBlocksSim(unittest.TestCase):
    def test_turn1_optimal_success(self):
        sim = ToyBlocksSim(_sample_gt(), max_turns=4)
        res = sim.step(
            _resp(
                [
                    {"skill": "place_on_table", "block": "block_b", "target_xy": [0.60, 0.15]},
                    {"skill": "rotate", "block": "block_a", "direction": "cw"},
                    {"skill": "stack", "block": "block_b", "on": "block_a"},
                ]
            )
        )
        self.assertTrue(res.goal_success)
        self.assertTrue(res.done)
        self.assertTrue(sim.turn1_success)
        rew, comp = sim.score_episode()
        self.assertAlmostEqual(rew, 1.0, places=5)
        self.assertEqual(comp["objective"], 1.0)

    def test_multiturn_recovery_from_wrong_rotate_direction(self):
        gt = _sample_gt()
        sim = ToyBlocksSim(gt, max_turns=4)
        # Turn 1: model unblocks block_a, mistakenly rotates ccw instead of cw, and stacks block_b!
        r1 = sim.step(
            _resp(
                [
                    {"skill": "place_on_table", "block": "block_b", "target_xy": [0.60, 0.15]},
                    {"skill": "rotate", "block": "block_a", "direction": "ccw"},
                    {"skill": "stack", "block": "block_b", "on": "block_a"},
                ]
            )
        )
        self.assertFalse(r1.goal_success)
        self.assertFalse(r1.done)
        self.assertEqual(r1.failure_reason, "goal_not_satisfied")
        self.assertIn("ori_of block_a", r1.observation)
        self.assertIn(apply_rotate("o1", "ccw"), r1.observation)

        # Turn 2: model reads simulator feedback, unblocks block_b, rotates cw twice (ccw -> o1 -> cw), re-stacks!
        r2 = sim.step(
            _resp(
                [
                    {"skill": "place_on_table", "block": "block_b", "target_xy": [0.60, 0.15]},
                    {"skill": "rotate", "block": "block_a", "direction": "cw"},
                    {"skill": "rotate", "block": "block_a", "direction": "cw"},
                    {"skill": "stack", "block": "block_b", "on": "block_a"},
                ]
            )
        )
        self.assertTrue(r2.goal_success)
        self.assertTrue(r2.done)
        self.assertFalse(sim.turn1_success)
        self.assertEqual(sim.turns_used, 2)
        rew, comp = sim.score_episode()
        self.assertGreater(rew, 0.85)
        self.assertLess(rew, 1.0)
        self.assertEqual(comp["objective"], 1.0)

    def test_multiturn_recovery_from_collision(self):
        sim = ToyBlocksSim(_sample_gt(), max_turns=4)
        # Turn 1: model tries to place block_b right on top of block_a's footprint (0.46, 0.0) -> collision!
        r1 = sim.step(
            _resp(
                [
                    {"skill": "place_on_table", "block": "block_b", "target_xy": [0.46, 0.0]},
                    {"skill": "rotate", "block": "block_a", "direction": "cw"},
                ]
            )
        )
        self.assertFalse(r1.done)
        self.assertEqual(r1.actions_executed, 0)
        self.assertIn("collision", r1.failure_reason or "")
        # State must be uncorrupted (block_b still on block_a)
        self.assertEqual(sim.blocks["block_b"]["on"], "block_a")

        # Turn 2: model moves block_b safely far away, rotates, stacks
        r2 = sim.step(
            _resp(
                [
                    {"skill": "place_on_table", "block": "block_b", "target_xy": [0.60, 0.20]},
                    {"skill": "rotate", "block": "block_a", "direction": "cw"},
                    {"skill": "stack", "block": "block_b", "on": "block_a"},
                ]
            )
        )
        self.assertTrue(r2.goal_success)
        self.assertTrue(r2.done)

    def test_format_error_recovery_and_max_turns_truncation(self):
        sim = ToyBlocksSim(_sample_gt(), max_turns=2)
        r1 = sim.step("oops no think block")
        self.assertFalse(r1.done)
        self.assertFalse(r1.format_valid)
        self.assertIn("missing_think_block", r1.observation)

        r2 = sim.step("still bad")
        self.assertTrue(r2.done)
        self.assertFalse(r2.goal_success)
        rew, comp = sim.score_episode()
        self.assertEqual(rew, 0.0)
        self.assertEqual(comp["objective"], 0.0)


if __name__ == "__main__":
    unittest.main()
