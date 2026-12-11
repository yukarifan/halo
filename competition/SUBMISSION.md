# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E2B-it`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `modal`
- Team lead: `@yukarifan`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `google/gemma-4-E2B-it` with **Halo** on single **Modal** GPUs (`1x H100` and `1x RTX-PRO-6000`) to perform 3D tabletop robot manipulation planning from [`allenai/toyblocks-data`](https://huggingface.co/datasets/allenai/toyblocks-data) purely in text (`stack`, `place_on_table`, `flip`, and `rotate` across 2–8 skill steps and the 24-state 3D cube rotation group $O_{24}$), then validated the resulting 2B planner end-to-end on a simulated Franka DROID robot arm in [`allenai/ToyBlocks`](https://github.com/allenai/ToyBlocks) (**Isaac Lab + cuRobo v2**) on a local consumer **RTX 3090 (24 GB)**:

1. **Zero-video pure-text dataset & verifier (`toyblocks/src/`):** Extracted 4,936 train / 426 validation / 426 held-out unseen-block `test_ood` episodes from `allenai/toyblocks-data` without downloading any `.mp4` videos, reconciled glyph-swapped block names via `block_variable_map`, serialized both discrete orientations (`ori=oK`) and face descriptors `(up=..., front=..., align=...)`, distilled 100%-verified CoT traces, and mined `+4,432` additional leakage-free `Hard_Train`/`Medium_Train` `rotate` and `7–8`-step RLVR prompts (`3,983` total `rotate` prompts, zero `episode_uid` or val/test `source_problem` overlap). We also extracted a `300`-episode random `8–12` step unseen `Test` split (`halo_grpo_test_ood_random300_8plus.jsonl`) from all 91 official `Test` shards to evaluate out-of-distribution horizon generalization beyond the `8`-step training ceiling.
2. **Native Halo RLVR grader & stateful closed-loop environment (`halo/rewards/graders/toyblocks.py`, `halo/environments/toyblocks.py`, `toyblocks/src/sim_env.py`):** Deterministic pure-Python PDDL (`and`/`or`) + 2D workspace bounds/collision + exact 24-state cube `flip`/`rotate` group-algebra simulator (<0.1 ms/step) registered natively in Halo as `source: toyblocks` and `environment_type: toyblocks`.
3. **Iterative Offline GRPO + WARM + Branched Multi-Turn Closed-Loop RLVR (`toyblocks/configs/`, `toyblocks/modal_run.py`):** Systematic ablations resolved offline GRPO format/JSON collapse (`r1` → `r2` → `r3b` → `r4+WARM` → `MT-GRPO r1`) via:
   - `64`-row global batch (`8` groups/step) with `use_chunked_grpo_logprobs: true`,
   - strict contrast filtering (`max(r) >= 0.90 and min(r) < 0.85`) removing all-success near-tie groups so valid plans are never penalized,
   - `loss_type: grpo` + `advantage_method: z_norm` + `min_log_prob: -3.0`,
   - `kl_beta: 0.10`, `lr: 1.0e-6`, and **`best_completion_emphasis: 1.3–1.35`** to maintain positive net gradient on valid `<think>` and JSON syntax tokens,
   - WARM linear weight interpolation (`0.30 * r3b_200 + 0.70 * r4_120`), and
   - **branched multi-turn closed-loop RLVR** (`6,548` contrast groups including `1,729` Turn-2/Turn-3 recovery groups cloned from failed Turn-1 simulator states on a single Modal `RTX-PRO-6000`).

## Results

### 1. Training Progression & Ablations (Modal 3-Seed Mean on Held-Out Unseen Blocks `test_ood`, `426` Episodes)
All runs evaluated across `seeds=[42, 43, 44]`, `temperature=0.2`, `max_tokens=1024`, vLLM `bf16`:

| Stage (`google/gemma-4-E2B-it`) | Mode | Overall | Pick & Place | Reorient | **Rotate** | Steps 2–6 | **Steps 7–8** | Mean Reward |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot Baseline | Open-loop (1 turn) | 0.94% | 1.82% | 0.00% | 0.00% | 1.23% | 0.00% | 0.0169 |
| 3-Epoch SFT (`akse/gemma-4-e2b-toyblocks-sft`) | Open-loop (1 turn) | 87.17% | 98.49% | 75.08% | 46.26% | 92.43% | 70.00% | 0.9027 |
| Offline GRPO r1 (uncalibrated ablation) | Open-loop (1 turn) | 26.13% | 12.27% | 40.94% | 27.89% | 24.54% | 31.33% | 0.2654 |
| Offline GRPO r2 (`ckpt-200`) | Open-loop (1 turn) | 89.83% | 98.64% | 80.42% | 59.86% | 93.46% | 78.00% | 0.9212 |
| Offline GRPO r3b (`+2,232` hard RLVR prompts) | Open-loop (1 turn) | 92.88% | 98.94% | 86.41% | 66.67% | 95.50% | 84.33% | 0.9421 |
| Offline GRPO r4 + WARM `a=0.40` | Open-loop (1 turn) | 93.19% | 99.24% | 86.73% | 65.31% | 96.01% | 84.00% | 0.9452 |
| Offline GRPO r4 + WARM `a=0.70` | Open-loop (1 turn) | 93.50% | 99.39% | 87.21% | 72.79% | 97.14% | 81.67% | 0.9432 |
| MT-GRPO r1 (`ckpt-300`, `akse/gemma-4-e2b-toyblocks-grpo`) | Open-loop (1 turn) | 93.43% | 99.40% | 87.05% | 70.07% | 97.24% | 81.00% | 0.9409 |
| Zero-shot Closed-Loop (`r4-warm-a70`, `max_turns=4`) | Closed-loop | 94.21% | 99.85% | 88.19% | 75.51% | 97.75% | 82.67% | 0.9435 |
| **MT-GRPO r1 (`ckpt-300`, `max_turns=4`, avg `1.15` turns)** | **Closed-loop** | **95.38%** | **99.70%** | **90.78%** | **76.87%** | **97.55%** | **88.33%** | **0.9545** |

### 2. Local RTX 3090 Apples-to-Apples Comparison (`426` Unseen `test_ood` Episodes, `max_turns=4`, `temp=0.2`, `seed=42`)
Running locally in `bf16` (`10.21 GB` VRAM, `~300 tok/s` batched on a single consumer RTX 3090):

| Slice (`426` unseen `test_ood`) | Base (`gemma-4-E2B-it`) | Pre-GRPO SFT | **Post-GRPO (Ours)** | Δ vs SFT |
|---|---:|---:|---:|---:|
| **Overall Closed-Loop (`MT4`)** | 3.99% (17/426) | 89.44% (381/426) | **96.48%** (411/426) | **+7.04 pts** (-66.7% error) |
| Turn-1 Open-Loop | 0.23% (1/426) | 85.92% (366/426) | **92.72%** (395/426) | **+6.80 pts** |
| `Easy_Test_1k` (191) | 7.33% | 96.34% | **99.48%** | +3.14 pts |
| `Medium_Test_1k` (126) | 0.79% | 95.24% | **100.00%** | +4.76 pts |
| **`Hard_Test_1k` (109)** | 1.83% | 70.64% | **87.16%** | **+16.52 pts** |
| **Rotate (49)** | 0.00% | 48.98% | **79.59%** | **+30.61 pts** |
| **Steps 7–8 (100)** | 0.00% | 80.00% | **91.00%** | **+11.00 pts** |
| Turn 2–4 Recovery Rate | 3.8% (16/425) | 25.0% (15/60) | **51.6%** (16/31) | **2.06x** |

### 3. Real-Physics Isaac Lab + cuRobo Franka Robot Execution (`30` Shared Unseen Scenes × `2` Trials = `60` Rollouts Each)
Unbiased deterministic stride (`10 Easy + 10 Medium + 10 Hard`, zero cherry-picking, identical initial spawns across all 3 models, zero FF planner fallback):

| Slice (Episode Pass ≥1/2 Physics Trials) | Scenes | Base | Pre-GRPO SFT | **Post-GRPO (Ours)** | Δ vs SFT |
|---|---:|---:|---:|---:|---:|
| **Overall Real-Physics Pass** | **30** | 3.3% (1/30) | 73.3% (22/30) | **80.0%** (24/30) | **+6.7 pts** |
| `Easy_Test_1k` / Pick & Place | 10 / 12 | 10.0% / 8.3% | 100.0% / 100.0% | **100.0% / 100.0%** | 0.0 |
| **`Hard_Test_1k`** | 10 | 0.0% (0/10) | 50.0% (5/10) | **70.0%** (7/10) | **+20.0 pts** |
| **Reorient / Flip** | 18 | 0.0% (0/18) | 55.6% (10/18) | **66.7%** (12/18) | **+11.1 pts** |
| **Steps 7–8 (Long-Horizon)** | 10 | 0.0% (0/10) | 30.0% (3/10) | **50.0%** (5/10) | **+20.0 pts** |

80% of remaining failed physical trials (16/20) were low-level PhysX contact flip bounces rather than planning errors; all 28 symbolically valid Post-GRPO plans translated cleanly into executable cuRobo robot trajectories.

### 4. Out-of-Distribution Horizon Generalization (`300` Random Unseen `8–12` Step Episodes, Training Ceiling = `8` Steps)
Sampled randomly (`seed=2026`) from all 448 verified `8+`-step episodes across all 91 official `Test` shards (`100%` Reorient, `56%` Rotate):

| Slice (`max_turns=4`, `max_new_tokens=1536`) | Episodes | Base (`n=100`) | Pre-GRPO SFT | **Post-GRPO (Ours)** | Δ vs SFT |
|---|---:|---:|---:|---:|---:|
| **Overall (`8+` steps)** | **300** | 0.00% | 51.00% (153/300) | **62.67%** (188/300) | **+11.67 pts** |
| **`Hard_Test_1k`** | 219 | 0.00% | 37.44% | **53.88%** | **+16.44 pts** |
| **Rotate** | 168 | 0.00% | 33.33% | **49.40%** | **+16.07 pts** |
| 8 Steps (training ceiling) | 146 | 0.0% | 71.2% | **76.7%** | +5.5 pts |
| **Strict OOD `9+` Steps Combined** | **154** | 0.0% | 31.8% (49/154) | **49.4%** (76/154) | **+17.6 pts** (1.55x) |
| ↳ 9 Steps / 10 Steps / 12 Steps | 87 / 49 / 6 | 0% / 0% / 0% | 34.5% / 28.6% / 16.7% | **52.9% / 49.0% / 33.3%** | **+18.4 / +20.4 / +16.6** |
| **Shorter-than-FF-Expert Plans** | — | 0 | 72 / 153 (47.1%) | **105 / 188 (55.9%)** | **+33 wins** |

### 5. Comparison Against Zero-Shot `gemini-4-hydrogen-xhigh` (`60` Matched Unseen `test_ood` Puzzles)

| Model (`20 Easy + 20 Medium + 20 Hard`) | 1-Shot (Turn 1) | 4-Turn Closed-Loop | Flip/Rotate (Turn 1) | Avg Turns | Mean Reward | Time / Puzzle |
|---|---:|---:|---:|---:|---:|---:|
| Base `gemma-4-E2B-it` (2B) | 0.0% | 3.3% | 0.0% | 3.97 | 0.050 | ~6.0s |
| Pre-GRPO SFT (2B) | 86.7% | 91.7% | 77.8% | 1.33 | 0.921 | ~1.5s |
| **Post-GRPO Nano (2B, Ours)** | **93.3%** | **95.0%** | **91.7%** | **1.18** | **0.954** | **~1.5s** |
| `gemini-4-hydrogen-xhigh` (zero-shot) | 63.3% | 98.3% | 38.9% | 1.40 | 0.960 | ~195s |

Public writeup with embedded Isaac Lab robot rollout videos: https://huggingface.co/spaces/akse/gemma4-toyblocks-halo

## How to reproduce

```bash
# 1. Stage 1 — 3-epoch SFT on distilled verified CoT traces (single Modal H100)
modal run toyblocks/modal_run.py::train_sft \
  --config toyblocks/configs/sft-gemma4-e2b-toyblocks.yaml \
  --output-name gemma-4-e2b-toyblocks-sft

# 2. Stage 2 — Iterative Offline GRPO (r2 -> r3b -> r4 + WARM a=0.70)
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

# 3. Stage 3 — Multi-Turn Branched Closed-Loop Offline GRPO (Modal RTX-PRO-6000)
HALO_MODAL_GPU=RTX-PRO-6000 modal run toyblocks/modal_run.py::rollout_multiturn \
  --model /mnt/halo/checkpoints/gemma-4-e2b-toyblocks-grpo-r4-warm-a70 \
  --dataset /mnt/halo/rollouts/grpo_train_r4_focused.jsonl \
  --out-name multiturn_e2b_r1_contrast.jsonl --max-turns 3
HALO_MODAL_GPU=RTX-PRO-6000 modal run toyblocks/modal_run.py::train_offline_grpo \
  --config toyblocks/configs/offline-grpo-gemma4-e2b-multiturn.yaml \
  --sft-path /mnt/halo/checkpoints/gemma-4-e2b-toyblocks-grpo-r4-warm-a70 \
  --rollout-file /mnt/halo/rollouts/multiturn_e2b_r1_contrast.jsonl \
  --output-name gemma-4-e2b-toyblocks-mt-grpo-r1

# 4. Standalone 3-seed open-loop eval (or local RTX 3090 4-turn closed-loop eval)
python toyblocks/src/eval_toyblocks.py \
  --model akse/gemma-4-e2b-toyblocks-grpo \
  --dataset akse/llm4toyblocks:grpo --split test_ood --seeds 42 43 44
python toyblocks/scripts/isaac_eval/eval_full_3090.py \
  --model akse/gemma-4-e2b-toyblocks-grpo --max-turns 4 --temperature 0.2 --seed 42 --out eval_mt4.json
```

## Platforms used

| Platform | What we used it for |
|---|---|
| **Modal (`modal` partner track)** | All cloud GPU training, 8× vLLM open-loop & branched multi-turn rollout generation, validation checkpoint sweeps, WARM weight interpolation, and 3-seed `test_ood` evaluations on single `1x H100` (`hopper-1.3.0`) and `1x RTX-PRO-6000` (`blackwell-1.3.0`, `vllm-0.32.0-1.3.0`) containers via `toyblocks/modal_run.py` (~18 GPU-hours total). |
| **Weights & Biases** | Logged SFT and Offline GRPO loss, KL divergence, reward trajectories, and log-probability diagnostics across all iterations. |
| **HuggingFace Hub & Spaces** | Hosted the pure-text dataset + eval artifacts (`akse/llm4toyblocks`), trained checkpoints (`akse/gemma-4-e2b-toyblocks-sft`, `akse/gemma-4-e2b-toyblocks-grpo`), and public writeup Space with embedded Isaac Lab robot videos. |
| **Local RTX 3090 (24 GB) + Isaac Lab / cuRobo** | Ran full local consumer-GPU inference benchmarks (`426` `test_ood`, `300` random `8+`-step horizon generalization), 180 real-physics Franka DROID robot arm rollouts (`30` shared scenes × `2` trials × `3` models), and rendered front + wrist camera showcase videos. |

## What it builds on

- [`whitecircle/halo`](https://github.com/whitecircle/halo) (competition branch `d1828363`, Halo License)
- [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) (Gemma License)
- [`allenai/toyblocks-data`](https://huggingface.co/datasets/allenai/toyblocks-data) (ODC-BY; LeRobot v3 tabletop manipulation demonstrations and PDDL task definitions)
- [`allenai/ToyBlocks`](https://github.com/allenai/ToyBlocks) (Apache-2.0; Isaac Sim 5.1 / Isaac Lab 2.3.2 / cuRobo v2 robot simulation environment used for real-physics validation and video rendering)

## Limits

- Pure-text symbolic/3D-coordinate planning without raw RGB/depth perception; assumes accurate upstream block pose and orientation estimation.
- Training was capped at `2–8` skill steps; on strict OOD `9–12` step horizons closed-loop accuracy reaches `49.4%` (up `+17.6 pts` from `31.8%` SFT), and extending multi-turn RLVR data to `9–12` steps is a clear next step.
- In real-physics Isaac Lab execution, `80%` of failed rollouts on `Medium`/`Hard` scenes stem from low-level PhysX contact flip bounces; wiring live closed-loop replanning directly into Isaac Lab's `replan_fn` would recover those physical slips online.

## Acknowledgment

- Rules read and accepted by: @yukarifan, 2026-12-10
