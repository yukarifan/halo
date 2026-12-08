# ToyBlocks Pure-Text Data Pipeline & Verifier Plan (for Halo Post-Training)

> **Execution target:** Designed to be handed directly to a local coding agent (e.g., Codex, Mistral Vibe, Claude Code) to build, run, and verify the end-to-end data pipeline before launching [Halo](https://github.com/whitecircle/halo) post-training on [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) / [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) (`text_only_model: true`).

## 1. Scope & Hard Constraints

- **Source dataset:** [`allenai/toyblocks-data`](https://huggingface.co/datasets/allenai/toyblocks-data) (LeRobot v3 format, ~8.85 TB total).
- **Strict bandwidth & storage rule:** **NEVER** download video files (`videos/*.mp4`). Only download `meta/*` and selected `data/**/*.parquet` shards incrementally ("part by part"). Because local `/` storage is constrained, **all** dataset files and HuggingFace/package caches live under `/mnt/ssd/data/`:
  - Data root: `/mnt/ssd/data/toyblocks/` (`raw_meta/`, `raw_parquet/`, `intermediate/`, `processed/`)
  - Caches: `HF_HOME=/mnt/ssd/data/hf_cache`, `UV_CACHE_DIR=/mnt/ssd/data/uv_cache`
- **Modality:** Pure text only (no camera images, no raw quaternions in prompts). All inputs are derived from structured 3D block positions, discrete symbolic orientations (for `flip`/`rotate`), and PDDL goals; all outputs are structured spatial reasoning (`<think>...</think>`) plus a JSON action plan.
- **Task filter (pick/place + controlled `flip`/`rotate`):** Keep episodes with `2 <= num_skill_steps <= 6`, including both pure pick/place/stack/unstack/clearing episodes and a controlled mix of `flip` / `rotate` reorientation episodes (tagged with `has_reorient: true/false` for balanced sampling and separate evaluation). Exclude unsupported skills (e.g., continuous pushing) if present, confirmed during Part 0 schema discovery.
- **Target outputs:**
  1. A verified, zero-simulation Python verifier (`src/verifier.py`) for PDDL goal checking (stacking, table/relative predicates as supported, and 24-state discrete cube orientations) + 2D spatial collision/bounds checking.
  2. Halo-ready SFT JSONL/Parquet splits (`/mnt/ssd/data/toyblocks/processed/halo_sft_{train,val}.jsonl`).
  3. Halo-ready GRPO JSONL/Parquet splits (`/mnt/ssd/data/toyblocks/processed/halo_grpo_{train,val,test_ood}.jsonl`).

## 2. Project Directory & Environment Setup

Keep code and lightweight reports in `/home/pcmachine/Documents/toyblocks-data-prepare` and all large data/caches under `/mnt/ssd/data/`:

```text
/home/pcmachine/Documents/toyblocks-data-prepare/
├── pyproject.toml
├── toyblocks_data_pipeline_plan.md
├── src/
│   ├── inspect_schema.py       # Part 0: Inspect 1 parquet shard + meta files
│   ├── extract_episodes.py     # Part 1: Download parquets incrementally, filter, serialize states
│   ├── verifier.py             # Part 2: Pure-Python PDDL + 2D spatial + 3D discrete orientation verifier
│   ├── distill_cot.py          # Part 3a: Pilot + async teacher CoT distillation
│   └── export_halo.py          # Part 3b: Episode-level split & Halo SFT/GRPO export
└── reports/
    ├── schema_report.json      # Part 0 schema, predicates, skills, orientation stats
    └── pipeline_summary.json   # Automated QC metrics

/mnt/ssd/data/
├── hf_cache/                   # HF_HOME (keeps ~/.cache off /)
├── uv_cache/                   # UV_CACHE_DIR
└── toyblocks/
    ├── raw_meta/               # Downloaded meta/* files only
    ├── raw_parquet/            # Downloaded data/**/*.parquet shards only (incremental)
    ├── intermediate/           # Filtered episodes + teacher CoT cache (JSONL)
    └── processed/              # Final Halo SFT and GRPO datasets
```

Install minimal dependencies (using `uv`, Python >= 3.11, with `UV_CACHE_DIR=/mnt/ssd/data/uv_cache`):

```bash
export HF_HOME=/mnt/ssd/data/hf_cache
export UV_CACHE_DIR=/mnt/ssd/data/uv_cache
uv venv /mnt/ssd/data/venvs/toyblocks --python 3.11
uv pip install --python /mnt/ssd/data/venvs/toyblocks/bin/python huggingface_hub pyarrow pandas numpy pydantic openai tqdm
```

## 3. Part-by-Part Execution Specification

### Part 0: Schema Discovery & Smoke Inspection (`src/inspect_schema.py`)

Do **not** hardcode column names before verifying the live schema of [`allenai/toyblocks-data`](https://huggingface.co/datasets/allenai/toyblocks-data) (reference: [ToyBlocks Recorded Dataset Fields](https://allenai.github.io/ToyBlocks/docs/user_guide/workflows/datagen/dataset_fields.html)).

1. Use `huggingface_hub.HfApi().list_repo_files("allenai/toyblocks-data", repo_type="dataset")` to enumerate files under `meta/` and `data/`. Confirm zero files under `videos/` are queued.
2. Download `meta/*` (e.g., `meta/info.json`, `meta/tasks.parquet`, `meta/episodes/*` if present) and **1 single** parquet shard under `data/` into `/mnt/ssd/data/toyblocks/raw_meta` and `/mnt/ssd/data/toyblocks/raw_parquet`.
3. Print and save to `reports/schema_report.json`:
   - All column names and dtypes.
   - Exact column names for: episode ID (`episode_index`), frame flags (`is_first`, `is_last`), validity flag (`action.is_valid`), PDDL goal (`pddl_goal`), glyph/variable rewrite maps (`block_variable_map` or glyph swap map), object poses (`observation.state.object_pose.<name>`), block size (`cube_scale`), high-level action/args (`action.high_level_action`, `action.high_level_args`), and skill annotation text (`goal.action`).
   - Exact distribution of PDDL predicates (`on`, `on_table`, `ori_of`, `on_right`, `on_front`, `next_to`, etc.), skill types (`pick`, `place`, `flip*`, `rotate*`, `push*`), discrete orientation codes (`o0..o23`) + observed `flip`/`rotate` transitions, and episode step-length histograms (both raw and fused macro-steps).
   - Sample values from the first 3 episodes (plus at least 1 `flip`/`rotate` episode if present in shard 0).

### Part 1: Incremental Parquet Download, Filtering & Serialization (`src/extract_episodes.py`)

1. Download parquet shards incrementally into `/mnt/ssd/data/toyblocks/raw_parquet` (start with `--max-shards 5` to `10` for the MVP batch before scaling to `--target-episodes 4000`).
2. Group rows by `episode_index` and apply these exact filters:
   - **Success filter:** Keep only episodes that achieved their PDDL goal (exclude `"failed"` episodes or terminal success flag `False`).
   - **Valid-row filter:** Use `action.is_valid == True` for active steps (retain the terminal row only to verify the final state and read `pddl_goal`).
   - **Skill segmentation:** Detect skill transitions along the episode's high-level action / annotation skill column to extract the ordered list of high-level skills and the keyframe state at the start/end of each skill.
   - **Skill support filter:** Keep pick/place/stack/unstack/clearing episodes AND supported `flip`/`rotate` reorientation episodes (tagged with `has_reorient: bool` so we can control their mix, e.g., 25–40%). Drop episodes with unsupported continuous skills (e.g., `push`) or unsupported PDDL predicates identified in Part 0.
   - **Length filter:** Keep only episodes with `2 <= num_skill_steps <= 6` (exact definition — fused macro-steps vs. raw skills — locked after Part 0 histogram review).
3. **Name reconciliation (critical):** `pddl_goal` and task text use rewritten/swapped glyph names, while `observation.state.object_pose.<name>` retains original block names. Use each episode's glyph-swap / `block_variable_map` JSON to map every pose column to the exact canonical block name used in `pddl_goal`.
4. **Structured Pure-Text State & Action Serialization (no raw quaternions):**
   - **Derive symbolic relations from 3D `(x, y, z)` poses:**
     - Estimate `block_size` from `cube_scale` (typically 0.031–0.050 m) or `2 * z_min`.
     - `on(B, A)` if `|x_B - x_A| < 0.6 * block_size`, `|y_B - y_A| < 0.6 * block_size`, and `0.6 * block_size < (z_B - z_A) < 1.4 * block_size`.
     - `on_table` if no block is beneath it; `clear=True` iff no block `B` satisfies `on(B, A)`.
   - **Derive discrete orientation from pose / PDDL state (for `flip`/`rotate` episodes):**
     - Map each block's 3D rotation to its discrete cube orientation code (`o0..o23`) and/or human-readable face axes (verified against ToyBlocks' own `ori_of` / `action.high_level_args` in Part 0).
   - **Clean discrete action schema:**
     - `{"skill": "stack", "block": "<B>", "on": "<A>"}`
     - `{"skill": "place_on_table", "block": "<B>", "target_xy": [x, y]}`
     - `{"skill": "flip", "block": "<B>", "direction": "<dir>"}` *(exact direction vocabulary confirmed in Part 0)*
     - `{"skill": "rotate", "block": "<B>", "direction": "<dir>"}` *(exact direction vocabulary confirmed in Part 0)*
   - **Standardized prompt format:**

```text
Goal: <parsed PDDL goal, e.g. Stack blocks so on(A, C), on(T, A), and ori_of(T, o2)>
PDDL: <raw pddl_goal string>
Workspace: x in [x_min, x_max], y in [y_min, y_max], block_size=<s:.3f>m
Blocks:
- C: pos=(0.420, -0.100, 0.020), ori=o0, on_table, clear=False (blocked_by=D)
- D: pos=(0.420, -0.100, 0.060), ori=o4, on=C, clear=True
- A: pos=(0.500, 0.080, 0.020), ori=o0, on_table, clear=True
- T: pos=(0.360, 0.150, 0.020), ori=o7, on_table, clear=True
```

Save extracted episodes to `/mnt/ssd/data/toyblocks/intermediate/clean_episodes.jsonl`.

### Part 2: Pure-Python PDDL + 2D Spatial + 3D Discrete Orientation Verifier (`src/verifier.py`)

Build a deterministic verifier that scores any predicted plan (used both to validate the extracted dataset and as the reward function for Halo GRPO):

| Check | Rule | Reward / Penalty |
| --- | --- | --- |
| Format validity | Valid `<think>...</think>` + parseable JSON list of actions with valid block names and skill schemas | `+0.10` if valid; `0.0` (early exit) if unparseable |
| Precondition validity | Moved/reoriented `block` must have `clear=True`; `stack` target `on` must have `clear=True` and `on != block`; `flip`/`rotate` requires `block` to be `on_table` and `clear=True` | Abort rollout on first illegal step; record `valid_step_ratio` |
| Spatial collision & bounds | For `place_on_table`, `target_xy` must lie inside workspace bounds and satisfy `max(|x - bx|, |y - by|) >= block_size + 0.005` against all *other* table blocks (excluding the moved block's previous position) | Abort on collision or out-of-bounds |
| Orientation transitions | Apply exact 24-state cube rotation group transition table for `flip`/`rotate` (verified against empirical transitions from Part 0) | Deterministic state update of `ori` |
| PDDL goal progress | Evaluate every conjunct in `pddl_goal` (e.g., `on_table`, `on`, `ori_of`, plus relative predicates if kept) on final state, gated against no-op reward hacking when conjuncts start satisfied | `+0.30 * progress_score` (only if `pred_steps > 0` and `valid_step_ratio > 0`) |
| Exact goal success | All PDDL conjuncts satisfied | `+0.50` |
| Step efficiency bonus | Only awarded when `goal_success == True` | `+0.10 * min(1.0, expert_steps / pred_steps)` |

**Mandatory self-test before proceeding:** Run `src/verifier.py` across all expert plans in `/mnt/ssd/data/toyblocks/intermediate/clean_episodes.jsonl`. Verify that **>= 95%** of extracted expert plans pass with `goal_success == True` (reported both overall and separately for `has_reorient == False` vs. `has_reorient == True`). Tune tolerances or fix transition mappings if below 95%, and drop any remaining non-passing episodes.

### Part 3a: Privileged Teacher CoT Distillation (`src/distill_cot.py`)

Use an OpenAI-compatible API client (configured via env vars `API_BASE_URL`, `API_KEY`, `TEACHER_MODEL` so it works seamlessly with OpenAI, Mistral, or OpenRouter credits):

1. **Pilot first:** Run on `--max-distill 20` (mixing pick/place and `flip`/`rotate` episodes) and manually inspect quality, token length, and verifier pass rate before scaling up to `--max-distill 3000`.
2. Prompt the teacher model with:
   - The exact serialized text state from Part 1.
   - The verified expert JSON plan as privileged reference.
3. Instruct the teacher to write **2–4 concise sentences** of spatial reasoning inside `<think>...</think>` explaining:
   - Which goal blocks are currently blocked and must be cleared first.
   - Any required `flip`/`rotate` sequence to reach target orientations.
   - Why each `place_on_table` coordinate avoids existing blocks.
   - The bottom-up stacking order.
   - **Strict negative constraint:** Never mention "the given plan", "expert", or "hint" inside `<think>`.
4. Append the exact verified JSON plan after `</think>`, cache every response incrementally to `/mnt/ssd/data/toyblocks/intermediate/distilled_cot.jsonl` (with resume support), and re-verify every generated row with `src/verifier.py`.

### Part 3b: Leakage-Free Splits & Halo Export (`src/export_halo.py`)

1. Split strictly by `episode_index` (and group identical `(scene_id, pddl_goal)` pairs in the same split to prevent memorization leakage), stratified by `has_reorient`:
   - `train`: 90%
   - `val`: 5%
   - `test_ood`: 5% (preferentially holding out unseen goal combinations or longer 5–6 step plans if available).
2. Export two Halo-compatible datasets to `/mnt/ssd/data/toyblocks/processed/` (following [Halo SFT Docs](https://whitecircle.com/halo/docs/training-methods/sft) and [Halo Training Methods](https://github.com/whitecircle/halo/blob/main/agent-docs/training-methods/README.md)):
   - **SFT (`/mnt/ssd/data/toyblocks/processed/halo_sft_{train,val}.jsonl`):**
     ```json
     {
       "messages": [
         {"role": "system", "content": "You are a robot tabletop spatial planner. Think briefly inside <think>...</think>, then output a JSON array of valid stacking, clearing, and reorientation actions."},
         {"role": "user", "content": "<serialized_state>"},
         {"role": "assistant", "content": "<think>...</think>\n```json\n[...]\n```"}
       ]
     }
     ```
   - **GRPO (`/mnt/ssd/data/toyblocks/processed/halo_grpo_{train,val,test_ood}.jsonl`):**
     ```json
     {
       "prompt": [
         {"role": "system", "content": "..."},
         {"role": "user", "content": "<serialized_state>"}
       ],
       "ground_truth": {
         "episode_index": 123,
         "has_reorient": true,
         "pddl_goal": "(and ...)",
         "initial_state": {"blocks": {}, "workspace": {}, "block_size": 0.04},
         "expert_steps": 3
       }
     }
     ```

## 4. Automated Verification Checklist (Must Pass Before Stopping)

The agent must execute all scripts and write `reports/pipeline_summary.json` confirming every check below:

- [ ] **Zero video downloads & SSD hygiene:** `/mnt/ssd/data/toyblocks/` contains 0 `.mp4` files, and `/` disk usage is unaffected (caches under `/mnt/ssd/data/`).
- [ ] **Filter purity:** All episodes in `clean_episodes.jsonl` have `2 <= num_skill_steps <= 6`, only supported skills/predicates, and logged `has_reorient` ratio.
- [ ] **Verifier fidelity:** Expert plan pass rate on `src/verifier.py` is **>= 95%** overall and per subset (pick/place vs. flip/rotate), and 100% of exported rows pass.
- [ ] **Zero split leakage:** Intersection of `episode_index` across `train`, `val`, and `test_ood` is empty.
- [ ] **Format compliance:** 100% of rows in `halo_sft_*.jsonl` parse cleanly via `verifier.py`, have token length safely below `max_length: 2048`, and contain no leaked hint phrases (`"expert"`, `"given plan"`, `"hint"`).
- [ ] **Zero-shot baseline ready:** Print summary stats (episode count, step distribution, `has_reorient` breakdown, average block count, verifier pass rate) so the next stage can immediately run `google/gemma-4-E2B-it` / `E4B-it` baseline eval and Halo SFT/GRPO.
