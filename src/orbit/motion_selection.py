"""Scoring and ranking for motion-correction candidates -- turns the raw
metrics in orbit.motion_metrics into a single composite score so that
multiple candidates (different methods, or the same method with
different parameters) can be ranked against each other, rather than
read one at a time.

``metrics`` throughout this module is the same dict orbitapp's
_run_and_assess/_run_and_assess_3d already produce: mmd, mcm_before,
mcm_after, ecc, sv_before, sv_after (extra keys, e.g. the registered
movie itself, are ignored by candidate_score_components and passed
through unchanged by rank_candidates).
"""

from __future__ import annotations

import numpy as np

# Equal weight across the three metrics that measure registration
# quality itself. ecc is deliberately not included here: it measures
# how similar the initial and final registration *templates* are to
# each other (a signal of convergence stability), not how well the
# movie was registered in the same sense as the other three -- pass a
# custom weights dict including "ecc" to opt it into the composite.
DEFAULT_WEIGHTS = {"mmd_score": 1.0, "mcm_gain": 1.0, "svd_tightness_ratio": 1.0}


def participation_ratio(singular_values: np.ndarray) -> float:
    """Effective number of components in a singular-value spectrum --
    (sum(s))**2 / sum(s**2). 1.0 when all variance sits in a single
    component (the tightest possible spectrum); grows toward len(s) as
    variance spreads evenly across every component, which is what
    residual motion does. 0.0 for an all-zero spectrum (no signal)."""
    s = np.asarray(singular_values, dtype=np.float64)
    denom = float((s**2).sum())
    if denom <= 0:
        return 0.0
    return float(s.sum()) ** 2 / denom


def svd_tightness_ratio(sv_before: np.ndarray, sv_after: np.ndarray) -> float:
    """participation_ratio(before) / participation_ratio(after) -- >1
    means registration concentrated variance into fewer components
    (tighter spectrum, less residual motion); <1 means it got worse. A
    small epsilon guards a degenerate, all-zero ``sv_after`` from
    producing an infinite ratio."""
    pr_before = participation_ratio(sv_before)
    pr_after = participation_ratio(sv_after)
    return pr_before / (pr_after + 1e-12)


def candidate_score_components(metrics: dict) -> dict:
    """The direction-corrected, cross-candidate-comparable quantities
    rank_candidates combines, keyed by what its weights dict expects:

    - mmd_score = -mmd (mmd itself improves as it becomes more negative)
    - mcm_gain = mcm_after - mcm_before -- the actual improvement,
      comparable across datasets with different baseline correlation,
      rather than mcm_after's raw, dataset-dependent value
    - svd_tightness_ratio: see that function
    - ecc: passed through unchanged (already in [-1, 1], higher
      better) -- see DEFAULT_WEIGHTS for why it's excluded by default
    """
    return {
        "mmd_score": -metrics["mmd"],
        "mcm_gain": metrics["mcm_after"] - metrics["mcm_before"],
        "svd_tightness_ratio": svd_tightness_ratio(metrics["sv_before"], metrics["sv_after"]),
        "ecc": metrics["ecc"],
    }


def _minmax_normalize(values: list[float]) -> list[float]:
    """Rescales to [0, 1] across the given values -- a constant 0.5 for
    every value when they're all equal (including a single value), since
    there is then no information to prefer one over another."""
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [0.5] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def rank_candidates(candidates: list[dict], weights: dict | None = None) -> list[dict]:
    """Ranks motion-correction candidates by a composite score.

    Each candidate's score_components (see candidate_score_components)
    are min-max normalized across just this candidate list -- the
    question is always relative (which of these candidates is best for
    this data), not calibrated against some universal threshold that
    would in any case vary by modality, SNR, and motion severity.

    ``weights`` defaults to DEFAULT_WEIGHTS; pass a dict to change which
    components contribute (a component with weight 0, or left out
    entirely when not in the dict, is still computed and reported in
    score_components, just excluded from the score itself). The
    composite score is the weighted average of the normalized
    components, so it stays on roughly a [0, 1] scale regardless of how
    many components are weighted in.

    Returns a new list (candidates themselves are shallow-copied, not
    mutated), sorted by score descending, each with "score_components",
    "score", and a 1-based "rank" added -- every other key from the
    input candidate (method, params, the registered movie itself, ...)
    is carried through unchanged."""
    if not candidates:
        raise ValueError("rank_candidates requires at least one candidate")

    weights = dict(DEFAULT_WEIGHTS) if weights is None else weights
    active_weights = {key: w for key, w in weights.items() if w != 0}
    if not active_weights:
        raise ValueError("rank_candidates requires at least one nonzero weight")

    components = [candidate_score_components(c) for c in candidates]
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
