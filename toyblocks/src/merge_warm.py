#!/usr/bin/env python3
"""WARM linear weight interpolation between a base GRPO policy and its KL-close RL iterate.

Reproduces `akse/gemma-4-e2b-toyblocks-grpo` (93.50% 3-seed test_ood) via:
    python toyblocks/src/merge_warm.py \
      --base /mnt/halo/checkpoints/gemma-4-e2b-toyblocks-grpo-r3b/checkpoint-200 \
      --rl   /mnt/halo/checkpoints/gemma-4-e2b-toyblocks-grpo-r4/checkpoint-120 \
      --alpha 0.70 \
      --out  /mnt/halo/checkpoints/gemma-4-e2b-toyblocks-grpo-r4-warm-a70
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--rl", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.70)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for f in args.base.iterdir():
        if f.is_file() and f.name != "model.safetensors" and not f.name.endswith(".pt"):
            shutil.copy2(f, args.out / f.name)

    base_sd = load_file(str(args.base / "model.safetensors"))
    rl_sd = load_file(str(args.rl / "model.safetensors"))
    merged = {
        k: ((1.0 - args.alpha) * base_sd[k].float() + args.alpha * rl_sd[k].float()).to(base_sd[k].dtype)
        for k in base_sd
    }
    save_file(merged, str(args.out / "model.safetensors"))
    print(f"Saved WARM alpha={args.alpha:.2f} merge -> {args.out}")


if __name__ == "__main__":
    main()
