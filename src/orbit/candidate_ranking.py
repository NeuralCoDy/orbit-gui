"""Composite scoring and ranking shared by orbit.motion_selection and
orbit.denoising_selection.

Each of those modules turns its raw metrics into a few score components
where higher is always better (its candidate_score_components and
DEFAULT_WEIGHTS). This module then ranks a candidate list by a weighted
average of those components after min-max rescaling each one across the
list. The rescaling, weighting and sorting do not depend on what the
components mean.
"""

from __future__ import annotations

from typing import Callable


def _minmax_normalize(values: list[float]) -> list[float]:
    """Min-max rescales the values to [0, 1]. Returns 0.5 for every value
    when they are all equal (including a single value), since then there is
    nothing to prefer one over another."""
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [0.5] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def rank_candidates(
    candidates: list[dict], score_components: Callable[[dict], dict], default_weights: dict,
    weights: dict | None = None,
) -> list[dict]:
    """Ranks ``candidates`` (each a dict of metrics, e.g. one algorithm
    or parameter combination's run) by a composite score.

    ``score_components(candidate)`` maps each candidate to a dict of named
    quantities where higher is always better. Each quantity is min-max
    rescaled to [0, 1] across this candidate list only. The question is
    always which of these candidates is best for this data, so there is no
    fixed threshold to calibrate against (it would vary by dataset anyway).

    ``weights`` defaults to ``default_weights``. Pass a dict to change which
    components contribute. A component with weight 0, or left out, is still
    computed and reported in "score_components" but does not enter the
    score. The score is the weighted average of the rescaled components
    (divided by the sum of absolute weights), so it stays near [0, 1] no
    matter how many components are weighted.

    Returns a new list sorted by score, highest first. Each entry is a
    shallow copy of the input candidate (the input is not modified) with
    "score_components", "score" and a 1-based "rank" added."""
    if not candidates:
        raise ValueError("rank_candidates requires at least one candidate")

    weights = dict(default_weights) if weights is None else weights
    active_weights = {key: w for key, w in weights.items() if w != 0}
    if not active_weights:
        raise ValueError("rank_candidates requires at least one nonzero weight")

    components = [score_components(c) for c in candidates]
    normalized = {key: _minmax_normalize([comp[key] for comp in components]) for key in active_weights}
    weight_sum = sum(abs(w) for w in active_weights.values())

    scored = []
    for i, (candidate, comp) in enumerate(zip(candidates, components)):
        score = sum(active_weights[key] * normalized[key][i] for key in active_weights) / weight_sum
        scored.append({**candidate, "score_components": comp, "score": score})

    scored.sort(key=lambda c: c["score"], reverse=True)
    for rank, c in enumerate(scored, start=1):
        c["rank"] = rank
    return scored
