"""Generic composite-scoring/ranking shared by orbit.motion_selection and
orbit.denoising_selection: each domain turns its own raw metrics into a
few direction-corrected, comparable score components (its own
candidate_score_components + DEFAULT_WEIGHTS), then this module ranks a
candidate list by a weighted, per-list-normalized composite of those
components -- the normalizing/weighting/sorting mechanics don't depend
on what the components mean.
"""

from __future__ import annotations

from typing import Callable


def _minmax_normalize(values: list[float]) -> list[float]:
    """Rescales to [0, 1] across the given values -- a constant 0.5 for
    every value when they're all equal (including a single value), since
    there is then no information to prefer one over another."""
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

    ``score_components(candidate)`` maps each candidate to its own dict
    of named, direction-corrected quantities (higher is always better)
    -- these get min-max normalized across just this candidate list,
    since the question is always relative (which of these candidates is
    best for this data), not calibrated against some universal
    threshold that would in any case vary by dataset.

    ``weights`` defaults to ``default_weights``; pass a dict to change
    which components contribute (a component with weight 0, or left out
    entirely, is still computed and reported in score_components, just
    excluded from the score itself). The composite score is the
    weighted average of the normalized components, so it stays on
    roughly a [0, 1] scale regardless of how many components are
    weighted in.

    Returns a new list (candidates themselves are shallow-copied, not
    mutated), sorted by score descending, each with "score_components",
    "score", and a 1-based "rank" added -- every other key from the
    input candidate is carried through unchanged."""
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
