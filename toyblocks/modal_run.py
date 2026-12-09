"""Modal launcher for ToyBlocks Gemma 4 SFT, vLLM Rollout+Scoring, Offline GRPO, and 3-Seed Evaluation.

Follows Halo's Modal cookbook (`human-docs/modal.md`):
- Uses prebuilt Halo ECR images (no Docker build needed).
- Stores HuggingFace cache, rollouts, evals, and checkpoints on Modal Volume v2 (`halo-runs` -> `/mnt/halo`).
- Overlays local `toyblocks/` and `halo/rewards/graders/` changes onto `/workspace`.

Prerequisites (run once locally):
    /mnt/ssd/data/venvs/toyblocks/bin/modal setup
    /mnt/ssd/data/venvs/toyblocks/bin/modal secret create huggingface-secret HF_TOKEN=hf_...

Examples (run from /home/pcmachine/Documents/halo-private):
    # 1. Zero-shot 3-seed baseline eval on held-out test_ood (426 episodes)
    modal run toyblocks/modal_run.py::eval_model --model google/gemma-4-E4B-it --split test_ood --tag baseline-e4b

    # 2. Train Gemma 4 E4B SFT (3 epochs on 4,936 Pro CoT rows)
    modal run toyblocks/modal_run.py::train_sft --config toyblocks/configs/sft-gemma4-e4b-toyblocks.yaml \
        --output-name gemma-4-e4b-toyblocks-sft --hub-model-id akse/gemma-4-e4b-toyblocks-sft

    # 3. Evaluate SFT checkpoint
    modal run toyblocks/modal_run.py::eval_model --model /mnt/halo/checkpoints/gemma-4-e4b-toyblocks-sft \
        --split test_ood --tag sft-e4b

    # 4. Generate 8x vLLM rollouts on train prompts & score deterministically with toyblocks verifier
    modal run toyblocks/modal_run.py::rollout_and_score --model /mnt/halo/checkpoints/gemma-4-e4b-toyblocks-sft \
        --out-name round1_offline_grpo.jsonl --num-generations 8

    # 5. Train Offline GRPO from SFT checkpoint using scored rollouts
    modal run toyblocks/modal_run.py::train_offline_grpo --sft-path /mnt/halo/checkpoints/gemma-4-e4b-toyblocks-sft \
        --rollout-file /mnt/halo/rollouts/round1_offline_grpo.jsonl \
        --output-name gemma-4-e4b-toyblocks-grpo --hub-model-id akse/gemma-4-e4b-toyblocks-grpo

Set HALO_MODAL_GPU=B200 (default H100) to switch between hopper-1.3.0 (H100/H200) and blackwell-1.3.0 (B200).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import modal

GPU_SPEC = os.environ.get("HALO_MODAL_GPU", "H100")
IS_BLACKWELL = GPU_SPEC.upper().startswith(("B200", "RTX-PRO-6000", "PRO-6000"))
HALO_IMAGE_TAG = "blackwell-1.3.0" if IS_BLACKWELL else "hopper-1.3.0"
HALO_REGISTRY = f"public.ecr.aws/whitecircle/halo:{HALO_IMAGE_TAG}"
VLLM_REGISTRY = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("halo-toyblocks")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

COMMON_ENV = {
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HALO_IN_CONTAINER": "1",
    "WANDB_PROJECT": "halo-toyblocks",
}


def _overlay_local_code(img: modal.Image) -> modal.Image:
    """Mount our competition-branch halo/, scripts/, and toyblocks/ onto /workspace (keeps Modal in sync with git)."""
    ignore = ["**/__pycache__/**", "**/*.pyc"]
    return (
        img.add_local_dir(REPO_ROOT / "halo", remote_path="/workspace/halo", ignore=ignore)
        .add_local_dir(REPO_ROOT / "scripts", remote_path="/workspace/scripts", ignore=ignore)
        .add_local_dir(REPO_ROOT / "toyblocks", remote_path="/workspace/toyblocks", ignore=ignore)
    )


halo_image = _overlay_local_code(
    modal.Image.from_registry(HALO_REGISTRY)
    .entrypoint([])
    .run_commands(
        "pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env({"PYTHONPATH": "/workspace", **COMMON_ENV})
)

vllm_image = (
    modal.Image.from_registry(VLLM_REGISTRY, setup_dockerfile_commands=["ENTRYPOINT []"])
    .run_commands(
        'command -v python >/dev/null 2>&1 || ln -sf "$(command -v python3)" /usr/local/bin/python',
        "python --version",
        f"python -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets",
    )
    .env({"PYTHONPATH": "/workspace", "VLLM_SERVER_DEV_MODE": "0", **COMMON_ENV})
    .add_local_dir(REPO_ROOT / "toyblocks", remote_path="/workspace/toyblocks")
)


def _ensure_volume_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "rollouts", "evals"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


def _resolve_latest_checkpoint(path_str: str) -> str:
    """If path_str has checkpoint-* subdirs and no config.json at root, return the latest checkpoint-*."""
    p = Path(path_str)
    if p.exists() and not (p / "config.json").exists():
        ckpts = sorted(
            [d for d in p.glob("checkpoint-*") if d.is_dir()],
            key=lambda d: int(d.name.split("-")[-1]) if d.name.split("-")[-1].isdigit() else -1,
        )
        if ckpts:
            return str(ckpts[-1])
    return path_str


@app.function(
    image=halo_image,
    gpu=GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("wandb-secret"),
    ],
    timeout=4 * 3600,
)
def train_sft(
    config: str = "toyblocks/configs/sft-gemma4-e2b-toyblocks.yaml",
    output_name: str = "gemma-4-e2b-toyblocks-sft",
    hub_model_id: str = "",
    max_steps: int = -1,
    num_train_epochs: float = 3.0,
    learning_rate: float = 0.0,
    report_to: str = "wandb",
    run_name: str = "",
) -> dict[str, Any]:
    import yaml

    _ensure_volume_dirs()
    volume.reload()
    os.chdir("/workspace")
    out_dir = f"/mnt/halo/checkpoints/{output_name}"

    base_cfg = yaml.safe_load(Path(f"/workspace/{config}").read_text())
    base_cfg["output_dir"] = out_dir
    base_cfg["num_train_epochs"] = num_train_epochs
    base_cfg["report_to"] = report_to
    base_cfg["run_name"] = run_name or output_name
    if max_steps > 0:
        base_cfg["max_steps"] = max_steps
    if learning_rate > 0:
        base_cfg["learning_rate"] = learning_rate
    # Auto-resume cleanly if Modal preempted and restarted the container with existing checkpoints
    if Path(out_dir).exists() and any(Path(out_dir).glob("checkpoint-*")):
        base_cfg["resume_from_checkpoint"] = True
    if hub_model_id:
        base_cfg["push_to_hub"] = True
        base_cfg["hub_model_id"] = hub_model_id
        base_cfg["hub_private_repo"] = True

    runtime_cfg = Path(f"/mnt/halo/tmp/runtime_sft_{output_name}.yaml")
    runtime_cfg.write_text(yaml.safe_dump(base_cfg, sort_keys=False))

    cmd = ["python", "scripts/training/sft.py", str(runtime_cfg)]
    print("[Modal SFT] Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    volume.commit()
    return {"status": "ok", "output_dir": out_dir, "hub_model_id": hub_model_id or None}


@app.function(
    image=vllm_image,
    gpu=GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def eval_model(
    model: str = "google/gemma-4-E4B-it",
    dataset: str = "akse/llm4toyblocks:grpo",
    split: str = "test_ood",
    tag: str = "eval",
    seeds: str = "42,43,44",
    temperature: float = 0.2,
    max_tokens: int = 1024,
    max_samples: int = 0,
    clearance: float = 0.005,
) -> dict[str, Any]:
    import sys
    from statistics import mean

    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    _ensure_volume_dirs()
    volume.reload()
    sys.path.insert(0, "/workspace/toyblocks/src")
    from eval_toyblocks import score_predictions

    resolved_model = _resolve_latest_checkpoint(model)
    if dataset.endswith(".jsonl") and Path(dataset).exists():
        rows = [json.loads(line) for line in Path(dataset).read_text().splitlines() if line.strip()]
    else:
        repo_id, cfg_name = dataset.rsplit(":", 1) if ":" in dataset else (dataset, "grpo")
        rows = [dict(r) for r in load_dataset(repo_id, cfg_name, split=split)]
    if max_samples > 0:
        rows = rows[:max_samples]

    print(f"[Modal Eval] Loading {resolved_model} in vLLM for {len(rows)} rows ({split}) ...", flush=True)
    llm = LLM(model=resolved_model, dtype="bfloat16", max_model_len=2048, trust_remote_code=True)
    tokenizer = llm.get_tokenizer()
    formatted_prompts = [
        tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        for r in rows
    ]

    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    per_seed = []
    for seed in seed_list:
        params = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=seed)
        outputs = llm.generate(formatted_prompts, params)
        completions = [o.outputs[0].text for o in outputs]
        scored = score_predictions(rows, completions, clearance=clearance)
        per_seed.append({"seed": seed, **scored})
        ov = scored["metrics"]["overall"]
        print(
            f"  [seed={seed}] goal_success={ov['goal_success_rate']*100:.2f}% | "
            f"pick_place={scored['metrics']['pick_place']['goal_success_rate']*100:.2f}% | "
            f"reorient={scored['metrics']['reorient']['goal_success_rate']*100:.2f}% | "
            f"rotate={scored['metrics']['rotate']['goal_success_rate']*100:.2f}% | "
            f"steps_7_8={scored['metrics']['steps_7_8']['goal_success_rate']*100:.2f}% | "
            f"format={ov['format_valid_rate']*100:.2f}% | reward={ov['mean_reward']:.4f}",
            flush=True,
        )

    report = {
        "model": resolved_model,
        "dataset": dataset,
        "split": split,
        "num_samples": len(rows),
        "seeds": seed_list,
        "temperature": temperature,
        "mean_goal_success_rate": round(mean(s["metrics"]["overall"]["goal_success_rate"] for s in per_seed), 4),
        "mean_reward": round(mean(s["metrics"]["overall"]["mean_reward"] for s in per_seed), 4),
        "per_seed": per_seed,
    }
    out_path = Path(f"/mnt/halo/evals/{tag}_{split}.json")
    out_path.write_text(json.dumps(report, indent=2))
    volume.commit()
    print(f"[Modal Eval] Saved {out_path} | mean_goal_success={report['mean_goal_success_rate']*100:.2f}%")
    return report


@app.function(
    image=vllm_image,
    gpu=GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def rollout_and_score(
    model: str = "/mnt/halo/checkpoints/gemma-4-e4b-toyblocks-sft",
    dataset: str = "akse/llm4toyblocks:grpo",
    split: str = "train",
    out_name: str = "round1_offline_grpo.jsonl",
    num_generations: int = 8,
    temperature: float = 1.0,
    max_tokens: int = 1024,
    max_samples: int = 0,
    clearance: float = 0.005,
    drop_degenerate: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate N rollouts per prompt with vLLM, score deterministically via verifier.py, and write Offline GRPO JSONL."""
    import sys
    from statistics import mean

    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    _ensure_volume_dirs()
    volume.reload()
    sys.path.insert(0, "/workspace/toyblocks/src")
    from verifier import verify_response

    resolved_model = _resolve_latest_checkpoint(model)
    if dataset.endswith(".jsonl") and Path(dataset).exists():
        rows = [json.loads(line) for line in Path(dataset).read_text().splitlines() if line.strip()]
    else:
        repo_id, cfg_name = dataset.rsplit(":", 1) if ":" in dataset else (dataset, "grpo")
        rows = [dict(r) for r in load_dataset(repo_id, cfg_name, split=split)]
    if max_samples > 0:
        rows = rows[:max_samples]

    print(
        f"[Modal Rollout] Generating {num_generations}x rollouts for {len(rows)} prompts with {resolved_model} ...",
        flush=True,
    )
    llm = LLM(model=resolved_model, dtype="bfloat16", max_model_len=2048, trust_remote_code=True)
    tokenizer = llm.get_tokenizer()
    formatted_prompts = [
        tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        for r in rows
    ]

    params = SamplingParams(n=num_generations, temperature=temperature, max_tokens=max_tokens, seed=seed)
    outputs = llm.generate(formatted_prompts, params)

    out_path = Path(f"/mnt/halo/rollouts/{out_name}")
    kept = 0
    degenerate = 0
    all_rewards: list[float] = []
    all_success: list[bool] = []
    pass_at_k = 0

    with open(out_path, "w") as f:
        for row, req_out in zip(rows, outputs, strict=True):
            gt = row["ground_truth"]
            completions_msg = []
            rewards = []
            group_succ = False
            for cand in req_out.outputs:
                text = cand.text
                vr = verify_response(text, gt, clearance=clearance)
                completions_msg.append([{"role": "assistant", "content": text}])
                rewards.append(float(vr.reward))
                all_rewards.append(float(vr.reward))
                all_success.append(bool(vr.goal_success))
                if vr.goal_success:
                    group_succ = True
            if group_succ:
                pass_at_k += 1
            if len(set(rewards)) <= 1:
                degenerate += 1
                if drop_degenerate:
                    continue
            f.write(
                json.dumps(
                    {
                        "prompt": row["prompt"],
                        "completions": completions_msg,
                        "rewards": rewards,
                    }
                )
                + "\n"
            )
            kept += 1

    volume.commit()
    summary = {
        "model": resolved_model,
        "out_path": str(out_path),
        "total_prompts": len(rows),
        "kept_non_degenerate_groups": kept,
        "degenerate_groups": degenerate,
        "mean_reward": round(mean(all_rewards), 4) if all_rewards else 0.0,
        "rollout_success_rate": round(sum(all_success) / max(1, len(all_success)), 4),
        f"pass_at_{num_generations}": round(pass_at_k / max(1, len(rows)), 4),
    }
    print("[Modal Rollout] Summary:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=halo_image,
    volumes={"/mnt/halo": volume},
    timeout=30 * 60,
)
def filter_rollouts(
    in_name: str = "round1_e2b_offline_grpo.jsonl",
    out_name: str = "round1_e2b_offline_grpo_contrast.jsonl",
    min_best_reward: float = 0.90,
    max_worst_reward: float = 0.85,
    min_spread: float = 0.25,
) -> dict[str, Any]:
    """CPU-only: inspect rollout reward distribution and filter to true success-vs-failure contrast groups."""
    _ensure_volume_dirs()
    volume.reload()
    in_path = Path(f"/mnt/halo/rollouts/{in_name}")
    out_path = Path(f"/mnt/halo/rollouts/{out_name}")

    total = 0
    kept = 0
    all_success_neartie = 0
    all_fail = 0
    low_spread = 0
    total_completions = 0
    kept_successes = 0
    kept_failures = 0

    with open(in_path) as fin, open(out_path, "w") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            rewards = [float(r) for r in row["rewards"]]
            total += 1
            rmax, rmin = max(rewards), min(rewards)
            if rmin >= min_best_reward:
                all_success_neartie += 1
                continue
            if rmax < min_best_reward:
                all_fail += 1
                continue
            if rmax > max_worst_reward and rmin <= max_worst_reward and (rmax - rmin) >= min_spread:
                fout.write(line)
                kept += 1
                total_completions += len(rewards)
                kept_successes += sum(1 for r in rewards if r >= min_best_reward)
                kept_failures += sum(1 for r in rewards if r < min_best_reward)
            else:
                low_spread += 1

    volume.commit()
    summary = {
        "in_path": str(in_path),
        "out_path": str(out_path),
        "input_groups": total,
        "kept_contrast_groups": kept,
        "dropped_all_success_neartie": all_success_neartie,
        "dropped_all_fail": all_fail,
        "dropped_low_spread": low_spread,
        "kept_completions": total_completions,
        "kept_success_rate": round(kept_successes / max(1, total_completions), 4),
        "kept_failure_rate": round(kept_failures / max(1, total_completions), 4),
    }
    print("[Modal Filter Rollouts]", json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=halo_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=30 * 60,
)
def push_checkpoint(
    checkpoint_path: str,
    hub_model_id: str,
    private: bool = True,
) -> dict[str, Any]:
    """CPU-only: upload a verified checkpoint directory from Modal Volume to HuggingFace Hub."""
    from huggingface_hub import HfApi

    volume.reload()
    resolved = _resolve_latest_checkpoint(checkpoint_path)
    api = HfApi()
    api.create_repo(repo_id=hub_model_id, private=private, exist_ok=True)
    api.upload_folder(
        folder_path=resolved,
        repo_id=hub_model_id,
        ignore_patterns=["reference_logps.pt", "optimizer.pt", "scheduler.pt", "rng_state*.pth", "_reference_cache/**"],
    )
    print(f"[Modal Push] Uploaded {resolved} -> https://huggingface.co/{hub_model_id} (private={private})", flush=True)
    return {"status": "ok", "resolved": resolved, "hub_model_id": hub_model_id, "private": private}


@app.function(
    image=vllm_image,
    gpu=GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def eval_sweep(
    run_dir: str,
    dataset: str = "akse/llm4toyblocks:grpo",
    split: str = "validation",
    tag_prefix: str = "sweep",
    seed: int = 42,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    clearance: float = 0.005,
) -> dict[str, Any]:
    """Evaluate all checkpoint-* subdirs (and root if config.json exists) on validation with 1 seed in one container."""
    import gc
    import sys

    import torch
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    _ensure_volume_dirs()
    volume.reload()
    sys.path.insert(0, "/workspace/toyblocks/src")
    from eval_toyblocks import score_predictions

    root = Path(run_dir)
    candidates: list[tuple[str, str]] = []
    for d in sorted(
        [x for x in root.glob("checkpoint-*") if x.is_dir() and (x / "config.json").exists()],
        key=lambda d: int(d.name.split("-")[-1]) if d.name.split("-")[-1].isdigit() else -1,
    ):
        candidates.append((d.name, str(d)))
    if (root / "config.json").exists():
        candidates.append(("final", str(root)))

    if not candidates:
        raise ValueError(f"No checkpoints with config.json found under {run_dir}")

    repo_id, cfg_name = dataset.rsplit(":", 1) if ":" in dataset else (dataset, "grpo")
    rows = [dict(r) for r in load_dataset(repo_id, cfg_name, split=split)]
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=seed)

    results = []
    for label, ckpt_path in candidates:
        print(f"\n[Modal Sweep] Evaluating {label} ({ckpt_path}) on {split} ({len(rows)} rows, seed={seed}) ...", flush=True)
        llm = LLM(model=ckpt_path, dtype="bfloat16", max_model_len=2048, trust_remote_code=True)
        tokenizer = llm.get_tokenizer()
        formatted_prompts = [
            tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
            for r in rows
        ]
        outputs = llm.generate(formatted_prompts, params)
        completions = [o.outputs[0].text for o in outputs]
        scored = score_predictions(rows, completions, clearance=clearance)
        ov = scored["metrics"]["overall"]
        entry = {
            "label": label,
            "checkpoint": ckpt_path,
            "goal_success_rate": ov["goal_success_rate"],
            "format_valid_rate": ov["format_valid_rate"],
            "mean_reward": ov["mean_reward"],
            "pick_place": scored["metrics"]["pick_place"]["goal_success_rate"],
            "reorient": scored["metrics"]["reorient"]["goal_success_rate"],
            "rotate": scored["metrics"]["rotate"]["goal_success_rate"],
            "steps_2_6": scored["metrics"]["steps_2_6"]["goal_success_rate"],
            "steps_7_8": scored["metrics"]["steps_7_8"]["goal_success_rate"],
            "failure_reasons": scored["failure_reasons"],
        }
        results.append(entry)
        print(
            f"  [{label}] goal={entry['goal_success_rate']*100:.2f}% | fmt={entry['format_valid_rate']*100:.2f}% | "
            f"pp={entry['pick_place']*100:.2f}% | reori={entry['reorient']*100:.2f}% | "
            f"rot={entry['rotate']*100:.2f}% | 7_8={entry['steps_7_8']*100:.2f}% | rew={entry['mean_reward']:.4f}",
            flush=True,
        )
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    best = max(results, key=lambda x: (x["goal_success_rate"], x["mean_reward"]))
    summary = {"run_dir": run_dir, "split": split, "seed": seed, "best": best, "results": results}
    out_path = Path(f"/mnt/halo/evals/{tag_prefix}_{split}_sweep.json")
    out_path.write_text(json.dumps(summary, indent=2))
    volume.commit()
    print(
        f"\n[Modal Sweep] BEST: {best['label']} -> goal={best['goal_success_rate']*100:.2f}%, "
        f"fmt={best['format_valid_rate']*100:.2f}%, reward={best['mean_reward']:.4f}",
        flush=True,
    )
    return summary


@app.function(
    image=vllm_image,
    gpu=GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def eval_warm_soup(
    base_ckpt: str = "/mnt/halo/checkpoints/gemma-4-e2b-toyblocks-grpo-r3b/checkpoint-200",
    rl_ckpt: str = "/mnt/halo/checkpoints/gemma-4-e2b-toyblocks-grpo-r4/checkpoint-120",
    alphas: str = "0.25,0.4,0.55,0.7",
    out_prefix: str = "gemma-4-e2b-toyblocks-grpo-r4-warm",
    dataset: str = "akse/llm4toyblocks:grpo",
    split: str = "validation",
    seed: int = 42,
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    """WARM linear weight interpolation between a KL-close base policy and its RL iterate, evaluated on validation."""
    import gc
    import shutil
    import sys

    import torch
    from datasets import load_dataset
    from safetensors.torch import load_file, save_file
    from vllm import LLM, SamplingParams

    _ensure_volume_dirs()
    volume.reload()
    sys.path.insert(0, "/workspace/toyblocks/src")
    from eval_toyblocks import score_predictions

    base_dir = Path(base_ckpt)
    rl_dir = Path(rl_ckpt)
    base_sd = load_file(str(base_dir / "model.safetensors"))
    rl_sd = load_file(str(rl_dir / "model.safetensors"))

    repo_id, cfg_name = dataset.rsplit(":", 1) if ":" in dataset else (dataset, "grpo")
    rows = [dict(r) for r in load_dataset(repo_id, cfg_name, split=split)]
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=seed)

    alpha_list = [float(a.strip()) for a in alphas.split(",") if a.strip()]
    results = []
    for alpha in alpha_list:
        tag = f"{out_prefix}-a{int(round(alpha*100)):02d}"
        out_dir = Path(f"/mnt/halo/checkpoints/{tag}")
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in base_dir.iterdir():
            if f.is_file() and f.name != "model.safetensors" and not f.name.endswith(".pt"):
                shutil.copy2(f, out_dir / f.name)
        merged = {
            k: ((1.0 - alpha) * base_sd[k].float() + alpha * rl_sd[k].float()).to(base_sd[k].dtype)
            for k in base_sd
        }
        save_file(merged, str(out_dir / "model.safetensors"))
        del merged
        gc.collect()

        print(f"\n[Modal WARM] Evaluating alpha={alpha} ({out_dir}) on {split} ...", flush=True)
        llm = LLM(model=str(out_dir), dtype="bfloat16", max_model_len=2048, trust_remote_code=True)
        tokenizer = llm.get_tokenizer()
        formatted_prompts = [
            tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
            for r in rows
        ]
        outputs = llm.generate(formatted_prompts, params)
        completions = [o.outputs[0].text for o in outputs]
        scored = score_predictions(rows, completions, clearance=0.005)
        ov = scored["metrics"]["overall"]
        entry = {
            "alpha": alpha,
            "checkpoint": str(out_dir),
            "goal_success_rate": ov["goal_success_rate"],
            "format_valid_rate": ov["format_valid_rate"],
            "mean_reward": ov["mean_reward"],
            "pick_place": scored["metrics"]["pick_place"]["goal_success_rate"],
            "reorient": scored["metrics"]["reorient"]["goal_success_rate"],
            "rotate": scored["metrics"]["rotate"]["goal_success_rate"],
            "steps_2_6": scored["metrics"]["steps_2_6"]["goal_success_rate"],
            "steps_7_8": scored["metrics"]["steps_7_8"]["goal_success_rate"],
            "failure_reasons": scored["failure_reasons"],
        }
        results.append(entry)
        print(
            f"  [alpha={alpha:.2f}] goal={entry['goal_success_rate']*100:.2f}% | fmt={entry['format_valid_rate']*100:.2f}% | "
            f"pp={entry['pick_place']*100:.2f}% | reori={entry['reorient']*100:.2f}% | "
            f"rot={entry['rotate']*100:.2f}% | 7_8={entry['steps_7_8']*100:.2f}% | rew={entry['mean_reward']:.4f} | "
            f"fails={entry['failure_reasons']}",
            flush=True,
        )
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    best = max(results, key=lambda x: (x["goal_success_rate"], x["mean_reward"]))
    summary = {"base_ckpt": base_ckpt, "rl_ckpt": rl_ckpt, "split": split, "best": best, "results": results}
    out_json = Path(f"/mnt/halo/evals/{out_prefix}_{split}.json")
    out_json.write_text(json.dumps(summary, indent=2))
    volume.commit()
    print(f"\n[Modal WARM] BEST: alpha={best['alpha']} -> goal={best['goal_success_rate']*100:.2f}%, fmt={best['format_valid_rate']*100:.2f}%")
    return summary


@app.function(
    image=vllm_image,
    gpu=GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def eval_multiturn(
    model: str = "/mnt/halo/checkpoints/gemma-4-e2b-toyblocks-grpo-r4-warm-a70",
    dataset: str = "akse/llm4toyblocks:grpo",
    split: str = "test_ood",
    tag: str = "mt-eval",
    seeds: str = "42,43,44",
    max_turns: int = 4,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    max_samples: int = 0,
    clearance: float = 0.005,
) -> dict[str, Any]:
    """Batched closed-loop multi-turn ToyBlocks simulation eval across all episodes in parallel on 1 GPU."""
    import sys
    from collections import Counter
    from statistics import mean

    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    _ensure_volume_dirs()
    volume.reload()
    sys.path.insert(0, "/workspace/toyblocks/src")
    from sim_env import ToyBlocksSim

    resolved_model = _resolve_latest_checkpoint(model)
    repo_id, cfg_name = dataset.rsplit(":", 1) if ":" in dataset else (dataset, "grpo")
    rows = [dict(r) for r in load_dataset(repo_id, cfg_name, split=split)]
    if max_samples > 0:
        rows = rows[:max_samples]

    print(
        f"[Modal MultiTurn Eval] Loading {resolved_model} on {GPU_SPEC} for {len(rows)} eps ({split}, max_turns={max_turns}) ...",
        flush=True,
    )
    llm = LLM(model=resolved_model, dtype="bfloat16", max_model_len=8192, trust_remote_code=True)
    tokenizer = llm.get_tokenizer()

    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    per_seed = []
    for seed in seed_list:
        sims = [ToyBlocksSim(r["ground_truth"], max_turns=max_turns, clearance=clearance) for r in rows]
        convs = [[dict(m) for m in r["prompt"]] for r in rows]

        for turn in range(1, max_turns + 1):
            active_idx = [i for i, s in enumerate(sims) if not s.done]
            if not active_idx:
                break
            prompts_text = []
            valid_active = []
            for i in active_idx:
                pt = tokenizer.apply_chat_template(convs[i], tokenize=False, add_generation_prompt=True)
                if len(tokenizer.encode(pt)) <= 8192 - 256:
                    prompts_text.append(pt)
                    valid_active.append(i)
                else:
                    sims[i].done = True
                    sims[i].last_failure_reason = "context_overflow"
            if not valid_active:
                break
            params = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=seed + turn * 1000)
            outputs = llm.generate(prompts_text, params)
            for i, out in zip(valid_active, outputs, strict=True):
                reply = out.outputs[0].text
                convs[i].append({"role": "assistant", "content": reply})
                res = sims[i].step(reply)
                if not res.done:
                    convs[i].append({"role": "user", "content": res.observation})

        def _slice_stats(indices: list[int]) -> dict[str, Any]:
            n = len(indices)
            if n == 0:
                return {"n": 0, "goal_success_rate": 0.0, "turn1_success_rate": 0.0, "recovery_rate": 0.0, "mean_reward": 0.0, "avg_turns": 0.0}
            succ = sum(1 for i in indices if sims[i].goal_success)
            t1 = sum(1 for i in indices if sims[i].turn1_success)
            rec = sum(1 for i in indices if sims[i].goal_success and not sims[i].turn1_success)
            rews = [sims[i].score_episode()[0] for i in indices]
            turns = [sims[i].turns_used for i in indices]
            return {
                "n": n,
                "goal_success_rate": round(succ / n, 4),
                "turn1_success_rate": round(t1 / n, 4),
                "recovered_count": rec,
                "recovery_rate": round(rec / max(1, n - t1), 4),
                "mean_reward": round(mean(rews), 4),
                "avg_turns": round(mean(turns), 3),
            }

        all_idx = list(range(len(rows)))
        pp_idx = [i for i, r in enumerate(rows) if not r["ground_truth"]["has_reorient"]]
        reori_idx = [i for i, r in enumerate(rows) if r["ground_truth"]["has_reorient"]]
        rot_idx = [i for i, r in enumerate(rows) if r["ground_truth"]["has_rotate"]]
        s26_idx = [i for i, r in enumerate(rows) if int(r["ground_truth"]["expert_steps"]) <= 6]
        s78_idx = [i for i, r in enumerate(rows) if int(r["ground_truth"]["expert_steps"]) >= 7]

        fail_reasons = Counter(
            sims[i].last_failure_reason or "unknown" for i in all_idx if not sims[i].goal_success
        )
        metrics = {
            "overall": _slice_stats(all_idx),
            "pick_place": _slice_stats(pp_idx),
            "reorient": _slice_stats(reori_idx),
            "rotate": _slice_stats(rot_idx),
            "steps_2_6": _slice_stats(s26_idx),
            "steps_7_8": _slice_stats(s78_idx),
        }
        per_seed.append({"seed": seed, "metrics": metrics, "failure_reasons": dict(fail_reasons.most_common(15))})
        ov = metrics["overall"]
        print(
            f"  [seed={seed}] closed_loop={ov['goal_success_rate']*100:.2f}% (turn1={ov['turn1_success_rate']*100:.2f}%, "
            f"recovered={ov['recovered_count']}/{ov['n']-int(round(ov['turn1_success_rate']*ov['n']))}) | "
            f"pp={metrics['pick_place']['goal_success_rate']*100:.2f}% | "
            f"reori={metrics['reorient']['goal_success_rate']*100:.2f}% | "
            f"rot={metrics['rotate']['goal_success_rate']*100:.2f}% | "
            f"7_8={metrics['steps_7_8']['goal_success_rate']*100:.2f}% | "
            f"avg_turns={ov['avg_turns']:.2f} | rew={ov['mean_reward']:.4f}",
            flush=True,
        )

    report = {
        "model": resolved_model,
        "dataset": dataset,
        "split": split,
        "max_turns": max_turns,
        "num_samples": len(rows),
        "seeds": seed_list,
        "temperature": temperature,
        "mean_goal_success_rate": round(mean(s["metrics"]["overall"]["goal_success_rate"] for s in per_seed), 4),
        "mean_turn1_success_rate": round(mean(s["metrics"]["overall"]["turn1_success_rate"] for s in per_seed), 4),
        "mean_rotate_success_rate": round(mean(s["metrics"]["rotate"]["goal_success_rate"] for s in per_seed), 4),
        "mean_reward": round(mean(s["metrics"]["overall"]["mean_reward"] for s in per_seed), 4),
        "per_seed": per_seed,
    }
    out_path = Path(f"/mnt/halo/evals/{tag}_mt{max_turns}_{split}.json")
    out_path.write_text(json.dumps(report, indent=2))
    volume.commit()
    print(
        f"[Modal MultiTurn Eval] Saved {out_path} | closed_loop={report['mean_goal_success_rate']*100:.2f}% "
        f"(turn1={report['mean_turn1_success_rate']*100:.2f}%, rotate={report['mean_rotate_success_rate']*100:.2f}%)",
        flush=True,
    )
    return report


@app.function(
    image=vllm_image,
    gpu=GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def rollout_multiturn(
    model: str = "/mnt/halo/checkpoints/gemma-4-e2b-toyblocks-grpo-r4-warm-a70",
    dataset: str = "/mnt/halo/rollouts/grpo_train_r4_focused.jsonl",
    split: str = "train",
    out_name: str = "multiturn_e2b_r1_contrast.jsonl",
    num_generations: int = 8,
    max_recovery_branches_per_prompt: int = 2,
    temperature: float = 1.0,
    max_tokens: int = 1024,
    max_samples: int = 0,
    clearance: float = 0.005,
    seed: int = 300,
) -> dict[str, Any]:
    """Generate branched multi-turn closed-loop RLVR contrast groups (Turn-1 + Turn-2 recovery + Turn-3 recovery).

    Every output row has pure assistant-token completions sharing an identical prefix (either Turn 1 or a real
    simulator-feedback Turn-2/Turn-3 recovery prefix), filtered strictly to success-vs-failure contrast groups!
    """
    import copy
    import sys
    from statistics import mean

    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    _ensure_volume_dirs()
    volume.reload()
    sys.path.insert(0, "/workspace/toyblocks/src")
    from sim_env import ToyBlocksSim

    resolved_model = _resolve_latest_checkpoint(model)
    if dataset.endswith(".jsonl") and Path(dataset).exists():
        rows = [json.loads(line) for line in Path(dataset).read_text().splitlines() if line.strip()]
    else:
        repo_id, cfg_name = dataset.rsplit(":", 1) if ":" in dataset else (dataset, "grpo")
        rows = [dict(r) for r in load_dataset(repo_id, cfg_name, split=split)]
    if max_samples > 0:
        rows = rows[:max_samples]

    print(
        f"[Modal MultiTurn Rollout] Generating Turn-1 + Turn-2/3 branched recovery rollouts (n={num_generations}) "
        f"for {len(rows)} prompts with {resolved_model} on {GPU_SPEC} ...",
        flush=True,
    )
    llm = LLM(model=resolved_model, dtype="bfloat16", max_model_len=8192, trust_remote_code=True)
    tokenizer = llm.get_tokenizer()

    # --- TURN 1 ---
    t1_prompts_text = [
        tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        for r in rows
    ]
    t1_outputs = llm.generate(
        t1_prompts_text, SamplingParams(n=num_generations, temperature=temperature, max_tokens=max_tokens, seed=seed)
    )

    contrast_groups: list[dict[str, Any]] = []
    t2_branches: list[tuple[list[dict[str, str]], ToyBlocksSim]] = []
    t1_kept = 0
    t1_succ_total = 0
    t1_total = 0

    for row, req_out in zip(rows, t1_outputs, strict=True):
        gt = row["ground_truth"]
        comps_msg = []
        rewards = []
        failed_branches_for_row: list[tuple[list[dict[str, str]], ToyBlocksSim]] = []
        for cand in req_out.outputs:
            text = cand.text
            sim = ToyBlocksSim(gt, max_turns=4, clearance=clearance)
            res = sim.step(text)
            rew, _ = sim.score_episode()
            comps_msg.append([{"role": "assistant", "content": text}])
            rewards.append(float(rew))
            t1_total += 1
            if res.goal_success:
                t1_succ_total += 1
            elif not res.done and len(failed_branches_for_row) < max_recovery_branches_per_prompt:
                conv = [dict(m) for m in row["prompt"]]
                conv.append({"role": "assistant", "content": text})
                conv.append({"role": "user", "content": res.observation})
                failed_branches_for_row.append((conv, sim))

        t2_branches.extend(failed_branches_for_row)
        # Keep Turn-1 pure contrast group (at least 1 full success >= 0.85 and at least 1 failure < 0.80)
        if max(rewards) >= 0.85 and min(rewards) < 0.80:
            contrast_groups.append({"prompt": row["prompt"], "completions": comps_msg, "rewards": rewards})
            t1_kept += 1

    print(
        f"  [Turn 1] success={t1_succ_total/max(1,t1_total)*100:.2f}% | kept_t1_contrast={t1_kept} | "
        f"queued_t2_recovery_states={len(t2_branches)}",
        flush=True,
    )

    # --- TURN 2 BRANCHED RECOVERY ---
    t2_kept = 0
    t2_succ_total = 0
    t2_total = 0
    t3_branches: list[tuple[list[dict[str, str]], ToyBlocksSim]] = []

    if t2_branches:
        t2_valid = []
        t2_texts = []
        for conv, base_sim in t2_branches:
            pt = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            if len(tokenizer.encode(pt)) <= 8192 - 256:
                t2_valid.append((conv, base_sim))
                t2_texts.append(pt)
        t2_outputs = llm.generate(
            t2_texts, SamplingParams(n=num_generations, temperature=temperature, max_tokens=max_tokens, seed=seed + 1000)
        ) if t2_texts else []
        for (conv, base_sim), req_out in zip(t2_valid, t2_outputs, strict=True):
            comps_msg = []
            rewards = []
            added_t3 = False
            for cand in req_out.outputs:
                text = cand.text
                sim = copy.deepcopy(base_sim)
                res = sim.step(text)
                rew, _ = sim.score_episode()
                comps_msg.append([{"role": "assistant", "content": text}])
                rewards.append(float(rew))
                t2_total += 1
                if res.goal_success:
                    t2_succ_total += 1
                elif not res.done and not added_t3 and len(t3_branches) < 1500:
                    c3 = [dict(m) for m in conv]
                    c3.append({"role": "assistant", "content": text})
                    c3.append({"role": "user", "content": res.observation})
                    t3_branches.append((c3, sim))
                    added_t3 = True
            if max(rewards) >= 0.85 and min(rewards) < 0.80:
                contrast_groups.append({"prompt": conv, "completions": comps_msg, "rewards": rewards})
                t2_kept += 1

    print(
        f"  [Turn 2 Recovery] success={t2_succ_total/max(1,t2_total)*100:.2f}% | kept_t2_contrast={t2_kept} | "
        f"queued_t3_recovery_states={len(t3_branches)}",
        flush=True,
    )

    # --- TURN 3 BRANCHED RECOVERY ---
    t3_kept = 0
    t3_succ_total = 0
    t3_total = 0
    if t3_branches:
        t3_valid = []
        t3_texts = []
        for conv, base_sim in t3_branches:
            pt = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            if len(tokenizer.encode(pt)) <= 8192 - 256:
                t3_valid.append((conv, base_sim))
                t3_texts.append(pt)
        t3_outputs = llm.generate(
            t3_texts, SamplingParams(n=num_generations, temperature=temperature, max_tokens=max_tokens, seed=seed + 2000)
        ) if t3_texts else []
        for (conv, base_sim), req_out in zip(t3_valid, t3_outputs, strict=True):
            comps_msg = []
            rewards = []
            for cand in req_out.outputs:
                text = cand.text
                sim = copy.deepcopy(base_sim)
                res = sim.step(text)
                rew, _ = sim.score_episode()
                comps_msg.append([{"role": "assistant", "content": text}])
                rewards.append(float(rew))
                t3_total += 1
                if res.goal_success:
                    t3_succ_total += 1
            if max(rewards) >= 0.85 and min(rewards) < 0.80:
                contrast_groups.append({"prompt": conv, "completions": comps_msg, "rewards": rewards})
                t3_kept += 1

    out_path = Path(f"/mnt/halo/rollouts/{out_name}")
    with open(out_path, "w") as f:
        for grp in contrast_groups:
            f.write(json.dumps(grp) + "\n")
    volume.commit()

    summary = {
        "model": resolved_model,
        "out_path": str(out_path),
        "total_prompts": len(rows),
        "t1_success_rate": round(t1_succ_total / max(1, t1_total), 4),
        "t1_kept_contrast": t1_kept,
        "t2_branches": len(t2_branches),
        "t2_success_rate": round(t2_succ_total / max(1, t2_total), 4),
        "t2_kept_contrast": t2_kept,
        "t3_branches": len(t3_branches),
        "t3_success_rate": round(t3_succ_total / max(1, t3_total), 4),
        "t3_kept_contrast": t3_kept,
        "total_contrast_groups": len(contrast_groups),
        "mean_reward_all_kept": round(
            mean(r for g in contrast_groups for r in g["rewards"]), 4
        ) if contrast_groups else 0.0,
    }
    print("[Modal MultiTurn Rollout] Summary:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=halo_image,
    gpu=GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("wandb-secret"),
    ],
    timeout=6 * 3600,
)
def train_offline_grpo(
    config: str = "toyblocks/configs/offline-grpo-gemma4-e2b-toyblocks.yaml",
    sft_path: str = "/mnt/halo/checkpoints/gemma-4-e2b-toyblocks-sft",
    rollout_file: str = "/mnt/halo/rollouts/round1_e2b_offline_grpo_contrast.jsonl",
    output_name: str = "gemma-4-e2b-toyblocks-grpo-r2",
    hub_model_id: str = "",
    learning_rate: float = 0.0,
    kl_beta: float = -1.0,
    num_train_epochs: float = 1.0,
    max_steps: int = -1,
    save_steps: int = 0,
    batch_size: int = 0,
    grad_accum: int = 0,
    loss_type: str = "",
    advantage_method: str = "",
    best_completion_emphasis: float = 0.0,
    report_to: str = "wandb",
    run_name: str = "",
) -> dict[str, Any]:
    import yaml

    _ensure_volume_dirs()
    volume.reload()
    os.chdir("/workspace")

    resolved_sft = _resolve_latest_checkpoint(sft_path)
    out_dir = f"/mnt/halo/checkpoints/{output_name}"

    base_cfg = yaml.safe_load(Path(f"/workspace/{config}").read_text())
    base_cfg["model_name_or_path"] = resolved_sft
    base_cfg["dataset"] = [rollout_file]
    base_cfg["output_dir"] = out_dir
    base_cfg["num_train_epochs"] = num_train_epochs
    base_cfg["report_to"] = report_to
    base_cfg["run_name"] = run_name or output_name
    if learning_rate > 0:
        base_cfg["learning_rate"] = learning_rate
    if kl_beta >= 0:
        base_cfg["kl_beta"] = kl_beta
    if max_steps > 0:
        base_cfg["max_steps"] = max_steps
    if save_steps > 0:
        base_cfg["save_steps"] = save_steps
    if batch_size > 0:
        base_cfg["per_device_train_batch_size"] = batch_size
        base_cfg["per_device_eval_batch_size"] = batch_size
    if grad_accum > 0:
        base_cfg["gradient_accumulation_steps"] = grad_accum
    if loss_type:
        base_cfg["loss_type"] = loss_type
    if advantage_method:
        base_cfg["advantage_method"] = advantage_method
    if best_completion_emphasis > 1.0:
        base_cfg["best_completion_emphasis"] = best_completion_emphasis
    # Auto-resume cleanly if Modal preempted and restarted the container with existing checkpoints
    if Path(out_dir).exists() and any(Path(out_dir).glob("checkpoint-*")):
        base_cfg["resume_from_checkpoint"] = True
    if hub_model_id:
        base_cfg["push_to_hub"] = True
        base_cfg["hub_model_id"] = hub_model_id
        base_cfg["hub_private_repo"] = True

    runtime_cfg = Path(f"/mnt/halo/tmp/runtime_{output_name}.yaml")
    runtime_cfg.write_text(yaml.safe_dump(base_cfg, sort_keys=False))

    cmd = ["python", "scripts/training/grpo/offline.py", str(runtime_cfg)]
    print("[Modal Offline GRPO] Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    volume.commit()
    return {"status": "ok", "output_dir": out_dir, "hub_model_id": hub_model_id or None}
