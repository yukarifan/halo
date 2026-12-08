"""Unit tests for the native Halo ToyBlocks RLVR reward term and grader."""

import json

from halo.configs.grpo_online import OnlineGRPOScriptArguments
from halo.rewards.graders.toyblocks import ToyBlocksTerm, parse_ground_truth
from halo.rewards.graders.verifiable import RLVR_GRADERS
from halo.rewards.trl_reward_functions import build_trl_reward_functions


def _sample_gt() -> dict:
    return {
        "episode_uid": "test::ep_0",
        "episode_index": 0,
        "pddl_goal": "(and (on_table block_a workspace_table) (ori_of block_a o2) (on block_b block_a) (clear block_b))",
        "expert_steps": 2,
        "initial_state": {
            "blocks": {
                "block_a": {
                    "pos": [0.45, -0.10, 0.02],
                    "ori": "o14",
                    "on": None,
                    "on_table": True,
                    "clear": True,
                    "blocked_by": None,
                },
                "block_b": {
                    "pos": [0.55, 0.08, 0.02],
                    "ori": "o2",
                    "on": None,
                    "on_table": True,
                    "clear": True,
                    "blocked_by": None,
                },
            },
            "workspace": {"x_min": 0.35, "x_max": 0.68, "y_min": -0.33, "y_max": 0.33},
            "block_size": 0.04,
        },
    }


def test_toyblocks_term_config_and_scoring():
    args = OnlineGRPOScriptArguments(rewards=[{"source": "toyblocks", "weight": 1.0, "clearance": 0.005}])
    assert [type(t) for t in args.reward_terms] == [ToyBlocksTerm]

    fns, weights = build_trl_reward_functions(args.reward_terms, RLVR_GRADERS, reference_column="answer")
    assert len(fns) == 1 and weights == [1.0]

    gt = _sample_gt()
    good = (
        '<think>Flip block_a right from o14 to o2, then stack block_b on block_a.</think>\n'
        '```json\n'
        '[{"skill": "flip", "block": "block_a", "direction": "right"}, '
        '{"skill": "stack", "block": "block_b", "on": "block_a"}]\n'
        '```'
    )
    bad = "not valid format"

    # Test both JSON string and Python dict repr string (as produced by scripts/training/grpo/online.py)
    scores = fns[0](
        prompts=["p1", "p2", "p3"],
        completions=[good, [{"role": "assistant", "content": good}], bad],
        answer=[json.dumps(gt), str(gt), str(gt)],
    )
    assert abs(scores[0] - 1.0) < 1e-6
    assert abs(scores[1] - 1.0) < 1e-6
    assert scores[2] == 0.0
    assert parse_ground_truth(str(gt))["pddl_goal"] == gt["pddl_goal"]
