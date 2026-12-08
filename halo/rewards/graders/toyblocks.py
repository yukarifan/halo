"""Deterministic ToyBlocks PDDL + 2D spatial + 24-state cube orientation RLVR grader for Halo GRPO."""

from __future__ import annotations

import ast
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from halo.config_validation import require_finite
from halo.rewards.terms import RewardTerm

_TOYBLOCKS_SRC = Path(__file__).resolve().parents[3] / "toyblocks" / "src"
if str(_TOYBLOCKS_SRC) not in sys.path:
    sys.path.insert(0, str(_TOYBLOCKS_SRC))

from verifier import verify_response  # noqa: E402


def _completion_text(completion: Any) -> str:
    if isinstance(completion, list):
        return str(completion[-1]["content"]) if completion else ""
    return str(completion)


def parse_ground_truth(raw_gt: Any) -> dict[str, Any]:
    """Parse ToyBlocks ground_truth from a dict, JSON string, or Python literal string."""
    if isinstance(raw_gt, Mapping):
        return dict(raw_gt)
    text = str(raw_gt).strip()
    if not text:
        raise ValueError("Empty ToyBlocks ground_truth")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = ast.literal_eval(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected dict for ToyBlocks ground_truth, got {type(parsed).__name__}")
    return parsed


@dataclass(frozen=True, kw_only=True)
class ToyBlocksTerm(RewardTerm):
    """Deterministic PDDL + 2D spatial bounds/collision + 24-state orientation verifier score in [0, 1]."""

    source: ClassVar[str] = "toyblocks"

    name: str = "toyblocks"
    clearance: float = 0.005

    def __post_init__(self) -> None:
        super().__post_init__()
        require_finite(self.owner, ge=0, clearance=self.clearance)

    @property
    def reads_answer(self) -> bool:
        return True


def _toyblocks_grader(term: ToyBlocksTerm):
    clearance = float(term.clearance)

    def grader(completions: Sequence[Any], answer: Sequence[Any], **kwargs: Any) -> list[float]:
        scores: list[float] = []
        for completion, raw_gt in zip(completions, answer, strict=True):
            try:
                gt = parse_ground_truth(raw_gt)
                res = verify_response(_completion_text(completion), gt, clearance=clearance)
                scores.append(max(0.0, min(1.0, float(res.reward))))
            except Exception:
                scores.append(0.0)
        return scores

    return grader
