#!/usr/bin/env python3
"""Stitch ToyBlocks front + gripper camera LeRobot videos into a clean side-by-side showcase .mp4."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def find_video_pair(record_dir: Path) -> tuple[Path, Path | None]:
    mp4s = sorted(record_dir.rglob("*.mp4"))
    front = [p for p in mp4s if "front" in str(p) and "depth" not in str(p)]
    wrist = [p for p in mp4s if ("gripper" in str(p) or "wrist" in str(p)) and "depth" not in str(p)]
    if not front:
        # Fallback to any non-depth mp4
        non_depth = [p for p in mp4s if "depth" not in str(p)]
        if not non_depth:
            raise FileNotFoundError(f"No RGB .mp4 videos found under {record_dir}")
        return non_depth[0], (non_depth[1] if len(non_depth) > 1 else None)
    return front[0], (wrist[0] if wrist else None)


def _escape_drawtext(s: str) -> str:
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace(",", "\\,")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record-dir", required=True)
    ap.add_argument("--plan-json", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speed", type=float, default=1.5, help="Playback speed multiplier (1.5 = 1.5x)")
    args = ap.parse_args()

    rec_dir = Path(args.record_dir)
    front_mp4, wrist_mp4 = find_video_pair(rec_dir)
    plan = json.loads(Path(args.plan_json).read_text())
    if isinstance(plan, list):
        plan = plan[0]

    def _short(name: str) -> str:
        return name.removeprefix("block_")

    steps = [
        f"{'unstack' if a['skill'] == 'place_on_table' else a['skill']}({_short(a['block'])}"
        + (f"->{_short(a['on'])}" if "on" in a else "")
        + (f",{a['direction']}" if "direction" in a else "")
        + ")"
        for a in plan.get("executed_actions", [])
    ]
    steps_str = " -> ".join(steps)
    header = _escape_drawtext(f"{args.title}  |  Gemma 4 E2B (Halo GRPO)")
    sub = _escape_drawtext(f"Plan ({len(steps)} steps): {steps_str}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pts = f"setpts=PTS/{args.speed:.3f}"

    if wrist_mp4 is not None:
        fc = (
            f"[0:v]{pts},scale=640:360[v0];"
            f"[1:v]{pts},scale=640:360[v1];"
            f"[v0][v1]hstack=inputs=2,pad=1280:436:0:76:color=#111318,"
            f"drawtext=text='{header}':fontcolor=white:fontsize=19:x=16:y=12,"
            f"drawtext=text='{sub}':fontcolor=#7dd3fc:fontsize=14:x=16:y=44[vout]"
        )
        cmd = [
            "ffmpeg", "-y", "-i", str(front_mp4), "-i", str(wrist_mp4),
            "-filter_complex", fc, "-map", "[vout]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
            str(out_path),
        ]
    else:
        fc = (
            f"[0:v]{pts},scale=640:360,pad=640:430:0:70:color=#111318,"
            f"drawtext=text='{header}':fontcolor=white:fontsize=16:x=12:y=12,"
            f"drawtext=text='{sub}':fontcolor=#7dd3fc:fontsize=13:x=12:y=42[vout]"
        )
        cmd = [
            "ffmpeg", "-y", "-i", str(front_mp4),
            "-filter_complex", fc, "-map", "[vout]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
            str(out_path),
        ]

    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"[STITCHED] {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
