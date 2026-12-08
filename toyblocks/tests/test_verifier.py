#!/usr/bin/env python3
"""Unit tests for src/verifier.py covering format, preconditions, 2D spatial, 3D orientation, and GRPO rewards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from verifier import verify_plan, verify_response


def make_base_state():
    return {
        "blocks": {
            "block_a": {
                "pos": [0.45, -0.10, 0.02],
                "ori": "o14",  # flip right -> o2
                "on": None,
                "on_table": True,
                "clear": True,
                "blocked_by": None,
            },
            "block_b": {
                "pos": [0.55, 0.05, 0.02],
                "ori": "o1",  # rotate cw -> o2
                "on": None,
                "on_table": True,
                "clear": False,
                "blocked_by": "block_c",
            },
            "block_c": {
                "pos": [0.55, 0.05, 0.06],
                "ori": "o2",
                "on": "block_b",
                "on_table": False,
                "clear": True,
                "blocked_by": None,
            },
        },
        "workspace": {"x_min": 0.35, "x_max": 0.68, "y_min": -0.33, "y_max": 0.33},
        "block_size": 0.04,
    }


def test_format_and_hint_leak():
    state = make_base_state()
    gt = {
        "initial_state": state,
        "pddl_goal": "(and (on_table block_a workspace_table) (ori_of block_a o2))",
        "expert_steps": 1,
    }
    # Missing <think>
    r = verify_response('[{"skill": "flip", "block": "block_a", "direction": "right"}]', gt)
    assert not r.format_valid and r.reward == 0.0

    # Invalid block name
    r = verify_response('<think>ok</think>\n```json\n[{"skill": "flip", "block": "block_zzz", "direction": "right"}]\n```', gt)
    assert not r.format_valid and r.reward == 0.0

    # Hint leak detected
    r = verify_response(
        '<think>Following the given plan from the expert, flip block_a right.</think>\n'
        '```json\n[{"skill": "flip", "block": "block_a", "direction": "right"}]\n```',
        gt,
    )
    assert r.format_valid and r.goal_success and r.has_hint_leak is True


def test_preconditions_and_3d_reorient():
    state = make_base_state()
    goal = "(and (on_table block_a workspace_table) (on block_b block_a) (clear block_b) (ori_of block_a o2) (ori_of block_b o2))"

    # Illegal: trying to rotate blocked block_b before clearing block_c
    r = verify_plan([{"skill": "rotate", "block": "block_b", "direction": "cw"}], state, goal, expert_steps=4)
    assert not r.all_steps_valid and r.failed_step_index == 0 and "not_clear" in (r.failure_reason or "")

    # Illegal: trying to flip block_c while stacked on block_b (not on_table)
    r = verify_plan([{"skill": "flip", "block": "block_c", "direction": "left"}], state, goal, expert_steps=4)
    assert not r.all_steps_valid and r.failed_step_index == 0 and "not_on_table" in (r.failure_reason or "")

    # Illegal: stacking block on itself
    r = verify_plan([{"skill": "stack", "block": "block_a", "on": "block_a"}], state, goal, expert_steps=4)
    assert not r.all_steps_valid and "stack_self" in (r.failure_reason or "")

    # Legal 4-step plan: clear block_c -> flip block_a right -> rotate block_b cw -> stack block_b on block_a
    plan = [
        {"skill": "place_on_table", "block": "block_c", "target_xy": [0.45, 0.20]},
        {"skill": "flip", "block": "block_a", "direction": "right"},
        {"skill": "rotate", "block": "block_b", "direction": "cw"},
        {"skill": "stack", "block": "block_b", "on": "block_a"},
    ]
    r = verify_plan(plan, state, goal, expert_steps=4)
    assert r.goal_success and r.all_steps_valid and abs(r.reward - 1.0) < 1e-6

    # Longer valid plan gets slightly lower efficiency bonus
    longer_plan = [{"skill": "place_on_table", "block": "block_a", "target_xy": [0.46, -0.10]}] + plan
    r2 = verify_plan(longer_plan, state, goal, expert_steps=4)
    assert r2.goal_success and 0.90 < r2.reward < 1.0


def test_spatial_bounds_collision_and_self_move():
    state = make_base_state()
    goal = "(and (on_table block_c workspace_table))"

    # Out of bounds
    r = verify_plan([{"skill": "place_on_table", "block": "block_c", "target_xy": [0.99, 0.0]}], state, goal, expert_steps=1)
    assert not r.all_steps_valid and "out_of_bounds" in (r.failure_reason or "")

    # Collision with block_a at (0.45, -0.10), block_size=0.04 + 0.005 = 0.045
    r = verify_plan([{"skill": "place_on_table", "block": "block_c", "target_xy": [0.47, -0.09]}], state, goal, expert_steps=1)
    assert not r.all_steps_valid and "collision" in (r.failure_reason or "")

    # Moving block_a slightly near its OWN old position (0.45, -0.10) must NOT self-collide
    r = verify_plan([{"skill": "place_on_table", "block": "block_a", "target_xy": [0.46, -0.10]}], state, "(and (on_table block_a workspace_table))", expert_steps=1)
    assert r.all_steps_valid and r.goal_success


def test_or_disjunction_and_anti_noop_hacking():
    state = make_base_state()
    # block_a already satisfies on_table (1/3 conjuncts satisfied initially)
    goal = "(and (on_table block_a workspace_table) (or (ori_of block_a o2) (ori_of block_a o4)) (on block_c block_a))"

    # Empty plan should NOT farm partial PDDL credit from initially satisfied conjunct
    r_empty = verify_plan([], state, goal, expert_steps=2)
    assert not r_empty.goal_success and abs(r_empty.reward - 0.10) < 1e-6

    # No-op move on unrelated block should also get only 0.10 (zero net progress)
    r_noop = verify_plan([{"skill": "place_on_table", "block": "block_c", "target_xy": [0.45, 0.20]}], state, goal, expert_steps=2)
    assert not r_noop.goal_success and abs(r_noop.reward - 0.10) < 1e-6

    # Making real progress (flip block_a right -> o2 satisfies the (or ...) conjunct) gets positive partial reward
    r_prog = verify_plan([{"skill": "flip", "block": "block_a", "direction": "right"}], state, goal, expert_steps=2)
    assert not r_prog.goal_success and r_prog.reward > 0.20

    # Full success with (or ...) disjunction
    r_ok = verify_plan(
        [
            {"skill": "flip", "block": "block_a", "direction": "right"},
            {"skill": "stack", "block": "block_c", "on": "block_a"},
        ],
        state,
        goal,
        expert_steps=2,
    )
    assert r_ok.goal_success and abs(r_ok.reward - 1.0) < 1e-6


if __name__ == "__main__":
    test_format_and_hint_leak()
    test_preconditions_and_3d_reorient()
    test_spatial_bounds_collision_and_self_move()
    test_or_disjunction_and_anti_noop_hacking()
    print("ALL VERIFIER UNIT TESTS PASSED!")
