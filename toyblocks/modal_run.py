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
IS_BLACKWELL = GPU_SPEC.upper().startswith("B200")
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
}


def _overlay_local_code(img: modal.Image) -> modal.Image:
    """Mount our ToyBlocks pipeline, configs, and native Halo reward grader onto /workspace."""
    return (
        img.add_local_dir(REPO_ROOT / "toyblocks", remote_path="/workspace/toyblocks")
        .add_local_file(
            REPO_ROOT / "halo/rewards/graders/toyblocks.py",
            remote_path="/workspace/halo/rewards/graders/toyblocks.py",
        )
        .add_local_file(
            REPO_ROOT / "halo/rewards/graders/verifiable.py",
            remote_path="/workspace/halo/rewards/graders/verifiable.py",
        )
        .add_local_file(
            REPO_ROOT / "halo/configs/grpo_online.py",
            remote_path="/workspace/halo/configs/grpo_online.py",
        )
        .add_local_file(
            REPO_ROOT / "halo/entrypoints/offline_reward_scoring.py",
            remote_path="/workspace/halo/entrypoints/offline_reward_scoring.py",
        )
    )


halo_image = _overlay_local_code(
    modal.Image.from_registry(HALO_REGISTRY)
    .entrypoint([])
    .run_commands(
        "pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env({"PYTHONPATH": "/workspace", **COMMON_ENV})
)

# Per human-docs/modal.md: vLLM image needs modal installed into its own Python so PYTHONPATH stays intact.
vllm_image = (
    modal.Image.from_registry(VLLM_REGISTRY)
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets")
    .env({"VLLM_SERVER_DEV_MODE": "0", **COMMON_ENV})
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
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft(
    config: str = "toyblocks/configs/sft-gemma4-e4b-toyblocks.yaml",
    output_name: str = "gemma-4-e4b-toyblocks-sft",
    hub_model_id: str = "",
    max_steps: int = -1,
    num_train_epochs: float = 3.0,
    learning_rate: float = 0.0,
) -> dict[str, Any]:
    _ensure_volume_dirs()
    os.chdir("/workspace")
    out_dir = f"/mnt/halo/checkpoints/{output_name}"

    cmd = [
        "python",
        "scripts/training/sft.py",
        config,
        f"--output_dir={out_dir}",
        f"--num_train_epochs={num_train_epochs}",
        "--report_to=none",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    if learning_rate > 0:
        cmd.append(f"--learning_rate={learning_rate}")
    if hub_model_id:
        cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}", "--hub_private_repo=true"])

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
    gpu=GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_offline_grpo(
    sft_path: str = "/mnt/halo/checkpoints/gemma-4-e4b-toyblocks-sft",
    rollout_file: str = "/mnt/halo/rollouts/round1_offline_grpo.jsonl",
    output_name: str = "gemma-4-e4b-toyblocks-grpo",
    hub_model_id: str = "",
    learning_rate: float = 5.0e-06,
    num_train_epochs: float = 1.0,
    max_steps: int = -1,
) -> dict[str, Any]:
    import yaml

    _ensure_volume_dirs()
    volume.reload()
    os.chdir("/workspace")

    resolved_sft = _resolve_latest_checkpoint(sft_path)
    out_dir = f"/mnt/halo/checkpoints/{output_name}"

    base_cfg = yaml.safe_load(
        Path("/workspace/toyblocks/configs/offline-grpo-gemma4-e4b-toyblocks.yaml").read_text()
    )
    base_cfg["model_name_or_path"] = resolved_sft
    base_cfg["dataset"] = [rollout_file]
    base_cfg["output_dir"] = out_dir
    base_cfg["learning_rate"] = learning_rate
    base_cfg["num_train_epochs"] = num_train_epochs
    if max_steps > 0:
        base_cfg["max_steps"] = max_steps
    if hub_model_id:
        base_cfg["push_to_hub"] = True
        base_cfg["hub_model_id"] = hub_model_id
        base_cfg["hub_private_repo"] = True

    runtime_cfg = Path("/mnt/halo/tmp/runtime_offline_grpo.yaml")
    runtime_cfg.write_text(yaml.safe_dump(base_cfg, sort_keys=False))

    cmd = ["python", "scripts/training/grpo/offline.py", str(runtime_cfg)]
    print("[Modal Offline GRPO] Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    volume.commit()
    return {"status": "ok", "output_dir": out_dir, "hub_model_id": hub_model_id or None}
