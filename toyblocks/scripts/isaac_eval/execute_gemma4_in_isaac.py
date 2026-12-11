#!/usr/bin/env python3
"""Execute Gemma 4 E2B predicted ToyBlocks plans on a real Franka robot arm in Isaac Lab + cuRobo
and record front + gripper camera .mp4 videos.

Zero FF planner fallback: every skill call comes directly from Gemma 4 E2B's JSON plan!

Usage (inside /mnt/ssd/data/ToyBlocks/.venv):
    export OMNI_KIT_ACCEPT_EULA=YES
    export XDG_CACHE_HOME=/mnt/ssd/data/xdg_cache
    .venv/bin/python scripts/gemma4_demo/execute_gemma4_in_isaac.py \
        --env-path /mnt/ssd/data/toyblocks_videos/envs/flip_then_pnp \
        --pddl src/toyblocks/tamp/blocks/problems/flip_then_pnp.pddl \
        --plan-json /mnt/ssd/data/toyblocks_videos/plans/flip_then_pnp.json \
        --record /mnt/ssd/data/toyblocks_videos/recordings/flip_then_pnp \
        --episodes 2 --num-envs 1 --record-videos --enable_cameras --headless
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# Isaac Lab bootstrap — SimulationApp MUST start before any isaaclab / omni imports
if "--headless" not in sys.argv and "--no-headless" not in sys.argv:
    sys.argv.append("--headless")

from toyblocks.cli.isaac_app import launch_app

simulation_app = launch_app()

import torch  # noqa: E402

from toyblocks.tamp.blocks.template.codegen import extract_goal_block  # noqa: E402
from toyblocks.vecgen.engine import Engine, EngineConfig  # noqa: E402
from toyblocks.vecgen.geometry import Geometry  # noqa: E402
from toyblocks.vecgen.program import Program, SkillCall  # noqa: E402
from toyblocks.vecgen.recorder import LeRobotRecorder  # noqa: E402
from toyblocks.vecgen.sim import VecSim, make_env  # noqa: E402
from toyblocks.vecgen.skills.base import Skill  # noqa: E402
from toyblocks.vecgen.skills.flip import Flip  # noqa: E402
from toyblocks.vecgen.skills.pnp import Pick, Place  # noqa: E402
from toyblocks.vecgen.skills.rotate import Rotate  # noqa: E402
from toyblocks.vecgen.symbolic.pddl import parse_problem  # noqa: E402
from toyblocks.vecgen.symbolic.predicates import ORI_NAMES, classify_orientation  # noqa: E402


FLIP_DIR_TO_PDDL = {
    "left": "left_flip",
    "right": "right_flip",
    "forward": "forward",
    "backward": "backward",
    "left_flip": "left_flip",
    "right_flip": "right_flip",
}


def load_domain_transitions(domain_path: Path) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    text = domain_path.read_text()
    flip_next = {
        (d, o1): o2
        for d, o1, o2 in re.findall(r"\(flip_next\s+(\w+)\s+(\w+)\s+(\w+)\s*\)", text)
    }
    yaw_next = {
        (d, o1): o2
        for d, o1, o2 in re.findall(r"\(yaw_next\s+(\w+)\s+(\w+)\s+(\w+)\s*\)", text)
    }
    return flip_next, yaw_next


def gemma_actions_to_program(
    actions: list[dict[str, Any]],
    init_oris: dict[str, str],
    flip_next: dict[tuple[str, str], str],
    yaw_next: dict[tuple[str, str], str],
    problem_name: str,
    reset_state_id: int,
) -> Program:
    """Convert Gemma 4 E2B JSON actions directly into ToyBlocks vecgen SkillCalls."""
    oris = dict(init_oris)
    skills: list[SkillCall] = []

    for idx, act in enumerate(actions):
        skill = act["skill"]
        blk = act["block"]
        cur_ori = oris.get(blk, "o1")

        if skill == "stack":
            target = act["on"]
            skills.append(SkillCall("pick", (blk,), hl_name="pnp_table_block", hl_args=(blk, target)))
            skills.append(
                SkillCall("place_on", (blk, target, cur_ori), hl_name="pnp_table_block", hl_args=(blk, target))
            )
        elif skill == "place_on_table":
            skills.append(SkillCall("pick", (blk,), hl_name="pnp_block_table", hl_args=(blk,)))
            skills.append(
                SkillCall("place_table", (blk, cur_ori), hl_name="pnp_block_table", hl_args=(blk,))
            )
        elif skill == "flip":
            d_pddl = FLIP_DIR_TO_PDDL[act["direction"]]
            next_ori = flip_next.get((d_pddl, cur_ori))
            if next_ori is None:
                raise ValueError(f"Step {idx}: invalid flip ({d_pddl}, {cur_ori}) for {blk}")
            skills.append(
                SkillCall("flip", (blk, d_pddl, cur_ori, next_ori), hl_name="reorient", hl_args=(blk, d_pddl, cur_ori, next_ori))
            )
            oris[blk] = next_ori
        elif skill == "rotate":
            d_rot = act["direction"]
            next_ori = yaw_next.get((d_rot, cur_ori))
            if next_ori is None:
                raise ValueError(f"Step {idx}: invalid rotate ({d_rot}, {cur_ori}) for {blk}")
            skills.append(
                SkillCall("rotate", (blk, d_rot, cur_ori, next_ori), hl_name="rotate", hl_args=(blk, d_rot, cur_ori, next_ori))
            )
            oris[blk] = next_ori
        else:
            raise ValueError(f"Unsupported Gemma 4 skill: {skill}")

    return Program(skills=skills, problem_id=problem_name, reset_state_id=reset_state_id)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-path", required=True)
    ap.add_argument("--pddl", required=True)
    ap.add_argument("--domain", default="src/toyblocks/tamp/blocks/domain.pddl")
    ap.add_argument("--plan-json", required=True, help="JSON output from plan_with_gemma4.py")
    ap.add_argument("--record", required=True, help="Output LeRobot dataset/video directory")
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile", default="medium")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--record-videos", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--enable_cameras", action="store_true")
    args, _unknown = ap.parse_known_args()
    return args


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("gemma4_isaac")

    problem = parse_problem(args.pddl)
    goal_text = extract_goal_block(Path(args.pddl).read_text())
    flip_next, yaw_next = load_domain_transitions(Path(args.domain))

    plan_data = json.loads(Path(args.plan_json).read_text())
    if isinstance(plan_data, list):
        plan_data = plan_data[0]
    actions = plan_data["executed_actions"]
    log.info("Loaded Gemma 4 E2B plan (%d actions): %s", len(actions), actions)

    dev = torch.device("cuda:0")
    env = make_env(
        args.env_path,
        num_envs=args.num_envs,
        device="cuda:0",
        cameras=args.record_videos,
    )
    env.reset()
    sim = VecSim(env, dev)
    sim.set_arm_joint_friction(0.0)
    sim.set_arm_armature(0.0)
    sizes, _centre = sim.measure_block_dims()
    table_top = sim.measure_table_top()
    geo = Geometry(
        sim.num_envs,
        sim.block_names,
        sizes,
        dev,
        random_seed=args.seed,
        regions=1,
        build_slots=0,
        build_regions=0,
    )
    geo.table_top = table_top

    # Extract initial orientations from PDDL init
    init_oris = {f.args[0]: f.args[1] for f in problem.init if f.pred == "ori_of"}

    skills: dict[str, Skill] = {
        "pick": Pick(),
        "place_on": Place("on"),
        "place_table": Place("table"),
        "place_side": Place("side"),
        "flip": Flip(profile=args.profile),
        "rotate": Rotate(),
    }

    def programs_fn(env_ids: list[int], reset_state_ids: list[int]) -> list[Program | None]:
        progs: list[Program | None] = []
        poses = engine.ctx.block_poses()
        for e, rid in zip(env_ids, reset_state_ids, strict=True):
            live_oris = dict(init_oris)
            for bname, col in engine.ctx.block_index.items():
                q = poses[e : e + 1, col, 3:7]
                live_oris[bname] = ORI_NAMES[int(classify_orientation(q)[0])]
            prog = gemma_actions_to_program(
                actions, live_oris, flip_next, yaw_next, problem.name, int(rid)
            )
            log.info(
                "env %d (rid=%d) Gemma4 -> vecgen program: %s",
                e,
                rid,
                " ; ".join(str(s) for s in prog.skills),
            )
            progs.append(prog)
        return progs

    def program_fn(env_id: int, reset_state_id: int) -> Program | None:
        return gemma_actions_to_program(
            actions, init_oris, flip_next, yaw_next, problem.name, reset_state_id
        )

    cfg = EngineConfig(
        max_attempts=args.max_attempts,
        target_ff=True,
        friction_comp=False,
        profile=args.profile,
        async_workers=0,
        async_plans=False,
        async_programs=False,
        plan_gather_ticks=0,
    )

    recorder = LeRobotRecorder(
        sim,
        geo,
        args.record,
        problem.name,
        goal_text,
        record_videos=args.record_videos,
        provenance={
            "domain_pddl": args.domain,
            "ll_env_directory": args.env_path,
            "gemma4_plan_json": args.plan_json,
        },
    )

    engine = Engine(
        sim,
        geo,
        skills,
        program_fn,
        cfg,
        recorder=recorder,
        seed=args.seed,
        replan_fn=None,
        programs_fn=programs_fn,
    )
    engine.ctx.problem_goal = list(problem.goal)
    engine.ctx.problem_goals = {problem.name: list(problem.goal)}

    t0 = time.time()
    records = engine.run(args.episodes)
    wall = time.time() - t0
    recorder.finalize()

    n_ok = sum(r.success for r in records)
    reasons = {}
    for r in records:
        if not r.success:
            reasons[r.reason] = reasons.get(r.reason, 0) + 1
    out = Path(args.record)
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "problem": problem.name,
        "gemma4_actions": actions,
        "episodes": len(records),
        "success": n_ok,
        "wall_s": round(wall, 2),
        "failure_reasons": reasons,
        "records": [r.__dict__ for r in records],
    }
    (out / "gemma4_isaac_results.json").write_text(json.dumps(summary, indent=2))
    print(
        f"GEMMA4_ISAAC_RESULT problem={problem.name} episodes={len(records)} "
        f"success={n_ok}/{len(records)} wall={wall:.1f}s reasons={reasons}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    rc = 0
    try:
        rc = main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
