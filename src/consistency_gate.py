"""Consistency-gated memory consolidation for LoopNav.

The detector/object matcher proposes an association first.  This module then
implements Eq. (4) from the LoopNav paper: semantic, visual, and spatial
consistency are normalized independently, combined by a weighted average, and
compared with a gate threshold before an observation may update long-term
memory.  It deliberately contains no simulator dependencies so the numerical
logic can be tested in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp
import re
from typing import Any, Mapping, Optional

import numpy as np


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _as_float(value: Any) -> float:
    """Convert a scalar from NumPy/Torch/Python without importing torch."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _tokens(text: Any) -> set[str]:
    return set(_TOKEN_RE.findall(str(text or "").lower()))


def _token_similarity(left: Any, right: Any) -> float:
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def semantic_consistency(
    observation: Mapping[str, Any],
    memory: Mapping[str, Any],
    goal_text: Optional[str],
) -> float:
    """Goal-conditioned semantic consistency ``S_sem`` in ``[0, 1]``.

    Category agreement is the main term.  Goal relevance modulates the last
    quarter of the score, so two observations of the same goal-related class
    receive 1.0 while consistent non-goal context can still be consolidated.
    """
    obs_label = observation.get("class_name", "")
    mem_label = memory.get("class_name", "")
    if str(obs_label).strip().lower() == str(mem_label).strip().lower():
        label_agreement = 1.0
    else:
        label_agreement = _token_similarity(obs_label, mem_label)

    if not goal_text:
        return _clip01(label_agreement)

    goal_tokens = _tokens(goal_text)
    label_tokens = _tokens(obs_label) | _tokens(mem_label)
    goal_relevance = (
        len(goal_tokens & label_tokens) / len(label_tokens) if label_tokens else 0.0
    )
    return _clip01(label_agreement * (0.75 + 0.25 * goal_relevance))


def normalize_visual_similarity(raw_similarity: Any) -> float:
    """Map CLIP cosine similarity from ``[-1, 1]`` to ``[0, 1]``."""
    return _clip01((_as_float(raw_similarity) + 1.0) / 2.0)


def normalize_spatial_similarity(raw_similarity: Any, similarity_type: str) -> float:
    """Normalize overlap/IoU/GIoU similarities to ``[0, 1]``."""
    value = _as_float(raw_similarity)
    if "giou" in str(similarity_type).lower():
        value = (value + 1.0) / 2.0
    return _clip01(value)


@dataclass(frozen=True)
class ConsistencyGateConfig:
    threshold: float = 0.60
    semantic_weight: float = 0.40
    visual_weight: float = 0.30
    spatial_weight: float = 0.30

    def normalized_weights(self) -> tuple[float, float, float]:
        weights = np.asarray(
            [self.semantic_weight, self.visual_weight, self.spatial_weight],
            dtype=float,
        )
        if np.any(weights < 0) or float(weights.sum()) <= 0:
            raise ValueError("Consistency weights must be non-negative and not all zero")
        weights /= weights.sum()
        return tuple(float(value) for value in weights)


@dataclass(frozen=True)
class ConsistencyScore:
    semantic: float
    visual: float
    spatial: float
    score: float
    likelihood: float
    accepted: bool


def calculate_consistency(
    observation: Mapping[str, Any],
    memory: Mapping[str, Any],
    visual_similarity: Any,
    spatial_similarity: Any,
    spatial_similarity_type: str,
    goal_text: Optional[str],
    config: ConsistencyGateConfig,
) -> ConsistencyScore:
    """Calculate Eq. (4) and the consistency-gating decision.

    ``likelihood`` is the unnormalised exponential likelihood in Eq. (4).
    ``score`` is the normalized weighted average used by the paper's gate.
    """
    semantic = semantic_consistency(observation, memory, goal_text)
    visual = normalize_visual_similarity(visual_similarity)
    spatial = normalize_spatial_similarity(
        spatial_similarity, spatial_similarity_type
    )
    ws, wv, wp = config.normalized_weights()
    score = ws * semantic + wv * visual + wp * spatial
    return ConsistencyScore(
        semantic=semantic,
        visual=visual,
        spatial=spatial,
        score=score,
        likelihood=exp(score),
        accepted=score >= float(config.threshold),
    )
