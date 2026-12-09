# Submission

<!-- Draft ready for review (final_review: false). Update writeup/post/public links and set final_review: true before pushing to public fork. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E2B-it`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `modal`
- Team lead: `@yukarifan`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `google/gemma-4-E2B-it` with **Halo** on a single **Modal H100** to solve 3D tabletop spatial manipulation planning from [`allenai/toyblocks-data`](https://huggingface.co/datasets/allenai/toyblocks-data) purely in text (`stack`, `place_on_table`, `flip`, and `rotate` across 2–8 skill steps and 24-state cube orientations):

1. **Zero-video pure-text dataset & verifier (`toyblocks/src/`):** Extracted 4,936 train / 426 validation / 426 held-out unseen-block `test_ood` episodes without downloading any `.mp4` videos, reconciled glyph-swapped block names via `block_variable_map`, serialized both `ori=oK` and human-readable face descriptors `(up=..., front=..., align=...)`, distilled 100%-verified CoT traces, and mined an additional 2,232 leakage-free `Hard_Train`/`Medium_Train` `rotate` and `7–8`-step RLVR prompts (`7,168` total RLVR prompts, zero `episode_uid` or val/test `source_problem` overlap).
2. **Native Halo RLVR reward grader (`halo/rewards/graders/toyblocks.py`, `source: toyblocks`):** Deterministic pure-Python PDDL (`and`/`or`) + 2D workspace bounds/collision + exact 24-state cube `flip`/`rotate` group-algebra simulator with anti-no-op reward shaping (`0.10` format + `0.30` net goal progress + `0.50` goal success + `0.10` step efficiency).
3. **Single-H100 Iterative Offline GRPO recipe (`toyblocks/configs/offline-grpo-gemma4-e2b-toyblocks.yaml`, `toyblocks/modal_run.py`):** Systematic ablations resolved offline GRPO format/JSON collapse (`r1` → `r2` → `r3` → `r3b`) via:
   - `64`-row global batch (`batch_size=4 × grad_accum=16 = 8` groups/step) with `use_chunked_grpo_logprobs: true`,
   - filtering out all-success near-tie groups so valid solutions never receive negative advantages,
   - `loss_type: grpo` + `advantage_method: z_norm` + `min_log_prob: -3.0` for length-balanced zero-sum updates on shared tokens, and
   - `kl_beta: 0.10`, `lr: 1.0e-6`, and **`best_completion_emphasis: 1.3`** to give strictly positive net gradient on valid `<think>` and JSON syntax while strongly penalizing spatial/orientation planning errors.

## Result

All results are 3-seed means (`seeds=[42, 43, 44]`, `temperature=0.2`, `max_tokens=1024`, vLLM bf16) on the held-out unseen-block `test_ood` split (`426` episodes, `akse/llm4toyblocks:grpo`):

| Stage (`google/gemma-4-E2B-it`) | Overall | Format | Pick & Place | Reorient | **Rotate** | Steps 2–6 | **Steps 7–8** | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot Baseline | 0.94% | 7.36% | 1.82% | 0.00% | 0.00% | 1.23% | 0.00% | 0.0169 |
| 3-Epoch SFT (`akse/gemma-4-e2b-toyblocks-sft`) | 87.17% | 99.53% | 98.49% | 75.08% | 46.26% | 92.43% | 70.00% | 0.9027 |
| Offline GRPO r1 (uncalibrated ablation: `batch=8, lr=5e-6, kl=0.02, quantile_norm`) | 26.13% | 27.62% | 12.27% | 40.94% | 27.89% | 24.54% | 31.33% | 0.2654 |
| Offline GRPO r2 (`batch=64, lr=1.5e-6, kl=0.08, z_norm+grpo, contrast-filtered`) | 89.83% | 99.38% | 98.64% | 80.42% | 59.86% | 93.46% | 78.00% | 0.9212 |
| Iterative Offline GRPO r3b (`+2,232` hard RLVR prompts, `kl=0.10, lr=1e-6, emphasis=1.3`) | 92.88% | 99.30% | 98.94% | 86.41% | 66.67% | 95.50% | 84.33% | 0.9421 |
| Iterative GRPO r4 + WARM `α=0.40` (`+2,200` more `rotate` prompts, `3,983` total `rotate`) | 93.19% | 99.53% | 99.24% | 86.73% | 65.31% | 96.01% | 84.00% | 0.9452 |
| Iterative GRPO r4 + WARM `α=0.70` (`0.30·r3b_200 + 0.70·r4_120`, single-turn) | 93.50% | 97.42% | 99.39% | 87.21% | 72.79% | 97.14% | 81.67% | 0.9432 |
| Multi-Turn Closed-Loop GRPO r1 (`ckpt-300`, single-turn eval, `akse/gemma-4-e2b-toyblocks-grpo`) | 93.43% | 96.32% | 99.40% | 87.05% | 70.07% | 97.24% | 81.00% | 0.9409 |
| Zero-shot Closed-Loop (`r4-warm-a70` in `ToyBlocksEnv`, `max_turns=4`) | 94.21% | — | 99.85% | 88.19% | 75.51% | 97.75% | 82.67% | 0.9435 |
| **Multi-Turn Closed-Loop GRPO r1 (`ckpt-300` in `ToyBlocksEnv`, `max_turns=4`, avg 1.15 turns)** | **95.38%** | — | **99.70%** | **90.78%** | **76.87%** | **97.55%** | **88.33%** | **0.9545** |

- **Total improvement over base model:** `+92.49` pts single-turn (`0.94%` → `93.43%`) and **`+94.44` pts closed-loop (`0.94%` → `95.38%`, seeds `94.84% / 95.54% / 95.77%`)**!
- **Pure RLVR + Closed-Loop gain over SFT:** `+8.21` pts overall (`87.17%` → `95.38%`), **`+15.70` pts on `reorient` (`90.78%`)**, **`+30.61` pts on `rotate` (`76.87%`)**, and **`+18.33` pts on `7–8`-step plans (`88.33%`)**, with `goal_not_satisfied` dropping to **`0, 0, 2` out of `426` unseen-block episodes**!
- **Closed-loop Halo environment (`halo/environments/toyblocks.py`, `environment_type: toyblocks`):** Stateful pure-Python tabletop simulator (`toyblocks/src/sim_env.py`) trained on Modal **`RTX-PRO-6000` (96 GB Blackwell)** via branched multi-turn recovery rollouts (`6,548` pure contrast groups including `1,729` Turn-2/Turn-3 self-correction groups from real Turn-1 failures) and `OfflineGRPOTrainer` (`max_prompt_length=2560`).
- Final checkpoint: `akse/gemma-4-e2b-toyblocks-grpo` (currently private; will be made public before cutoff).

## How to reproduce

All training, rollout scoring, and evaluation runs executed on a **single H100** via Modal (`toyblocks/modal_run.py`) or standard single-GPU Halo CLI:

```bash
# 1. Stage 1 — 3-epoch SFT on distilled verified CoT traces
modal run toyblocks/modal_run.py::train_sft \
  --config toyblocks/configs/sft-gemma4-e2b-toyblocks.yaml \
  --output-name gemma-4-e2b-toyblocks-sft

# 2. Stage 2 — Round 2 Offline GRPO (8x vLLM rollouts -> contrast filter -> KL-anchored Offline GRPO)
modal run toyblocks/modal_run.py::rollout_and_score \
  --model /mnt/halo/checkpoints/gemma-4-e2b-toyblocks-sft \
  --out-name round1_e2b_offline_grpo.jsonl --num-generations 8
modal run toyblocks/modal_run.py::filter_rollouts \
  --in-name round1_e2b_offline_grpo.jsonl \
  --out-name round1_e2b_offline_grpo_contrast.jsonl
modal run toyblocks/modal_run.py::train_offline_grpo \
  --config toyblocks/configs/offline-grpo-gemma4-e2b-toyblocks.yaml \
  --sft-path /mnt/halo/checkpoints/gemma-4-e2b-toyblocks-sft \
  --rollout-file /mnt/halo/rollouts/round1_e2b_offline_grpo_contrast.jsonl \
  --output-name gemma-4-e2b-toyblocks-grpo-r2 --learning-rate 1.5e-6 --kl-beta 0.08

# 3. Stage 3 — Round 3b Iterative Offline GRPO on hard-mined RLVR prompts (7,168 prompts)
modal run toyblocks/modal_run.py::rollout_and_score \
  --model /mnt/halo/checkpoints/gemma-4-e2b-toyblocks-grpo-r2/checkpoint-200 \
  --dataset /mnt/halo/rollouts/grpo_train_plus_hard.jsonl \
  --out-name round3_e2b_hard_offline_grpo.jsonl --num-generations 8 --seed 100
modal run toyblocks/modal_run.py::filter_rollouts \
  --in-name round3_e2b_hard_offline_grpo.jsonl \
  --out-name round3_e2b_hard_offline_grpo_contrast.jsonl
modal run toyblocks/modal_run.py::train_offline_grpo \
  --config toyblocks/configs/offline-grpo-gemma4-e2b-toyblocks.yaml \
  --sft-path /mnt/halo/checkpoints/gemma-4-e2b-toyblocks-grpo-r2/checkpoint-200 \
  --rollout-file /mnt/halo/rollouts/round3_e2b_hard_offline_grpo_contrast.jsonl \
  --output-name gemma-4-e2b-toyblocks-grpo-r3b --learning-rate 1.0e-6 \
  --kl-beta 0.10 --best-completion-emphasis 1.3 --max-steps 250 --save-steps 50

# 4. Standalone 3-seed evaluation on held-out unseen blocks (test_ood)
python toyblocks/src/eval_toyblocks.py \
  --model akse/gemma-4-e2b-toyblocks-grpo \
  --dataset akse/llm4toyblocks:grpo --split test_ood --seeds 42 43 44
```

## Platforms used

- **Modal (`modal` partner track):** All GPU training, vLLM rollout generation, validation checkpoint sweeps, and 3-seed `test_ood` evaluations ran on a **single H100** via `toyblocks/modal_run.py` using Halo's prebuilt ECR images (`hopper-1.3.0` and `vllm-0.32.0-1.3.0`) and Modal Volume v2 (`halo-runs`) for shared checkpoint/rollout persistence across training and vLLM inference containers.
- **Weights & Biases:** Tracked SFT and Offline GRPO loss, KL divergence, and log-probability diagnostics across all iterations.
- **HuggingFace Hub:** Hosts the processed pure-text dataset (`akse/llm4toyblocks`) and trained checkpoints (`akse/gemma-4-e2b-toyblocks-sft`, `akse/gemma-4-e2b-toyblocks-grpo`).

## What it builds on

- [`allenai/toyblocks-data`](https://huggingface.co/datasets/allenai/toyblocks-data) (LeRobot v3 tabletop manipulation demonstrations and PDDL task definitions)
- [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it)

## Limits

- Pure-text symbolic/3D-coordinate planning without raw RGB/depth perception; assumes accurate block state estimation upstream.
- Filtered to `2 <= num_skill_steps <= 8` where expert demonstrations are mathematically consistent under deterministic symbolic execution (longer 10+ step episodes in raw simulation largely reflect physics slip retries).
- `rotate` episodes remain the hardest category (`66.67%` on unseen blocks, up from `46.26%` SFT) and would likely benefit further from scaling to `google/gemma-4-E4B-it` or additional iterative RLVR rounds.

## Acknowledgment

- Rules read and accepted by: @yukarifan, 2026-12-07
