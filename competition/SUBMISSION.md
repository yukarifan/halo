# Submission

<!-- Draft in progress (final_review: false). Keep in step with competition/submission.yaml before final push. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: none (update if partner platforms are used for training/hosting)
- Team lead: `@yukarifan`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We built an end-to-end pure-text tabletop spatial planning dataset and deterministic verifier from `allenai/toyblocks-data` (zero video downloads, 4,936 train / 426 val / 426 held-out-block `test_ood` episodes across 2–8 skill steps covering `stack`, `place_on_table`, `flip`, and `rotate`), reconciled glyph-swapped block names via `block_variable_map`, and distilled verified spatial CoT traces with exact 24-state cube orientation transitions. We integrated the deterministic PDDL + 2D spatial collision + 24-state cube orientation verifier natively into Halo's RLVR reward registry (`halo/rewards/graders/toyblocks.py`, `source: toyblocks`) alongside Gemma 4 SFT/GRPO configs (`toyblocks/configs/`) and a multi-seed evaluator (`toyblocks/src/eval_toyblocks.py`).

## Result

- Pending baseline, SFT, and GRPO training runs (will report 3-seed `goal_success_rate` and reward breakdowns on `akse/llm4toyblocks:grpo` `test_ood` before final submission).

## How to reproduce

```bash
python scripts/training/sft.py toyblocks/configs/sft-gemma4-e4b-toyblocks.yaml
```

*(Update with final SFT + Online GRPO + evaluation commands and GPU hardware/runtime once training finishes.)*

## What it builds on

- [`allenai/toyblocks-data`](https://huggingface.co/datasets/allenai/toyblocks-data) (LeRobot v3 tabletop manipulation demonstrations and PDDL task definitions)

## Limits

- Pure-text symbolic/3D-coordinate planning without raw RGB/depth perception; assumes accurate block state estimation upstream.
- Filtered to `2 <= num_skill_steps <= 8` where expert demonstrations are mathematically consistent under deterministic symbolic execution (longer 10+ step episodes in raw simulation largely reflect physics slip retries).

## Acknowledgment

- Rules read and accepted by: @yukarifan, 2026-12-07
