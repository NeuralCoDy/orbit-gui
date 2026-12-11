"""Scoring and ranking for motion-correction candidates -- turns the raw
metrics in orbit.motion_metrics into a single composite score so that
multiple candidates (different methods, or the same method with
different parameters) can be ranked against each other, rather than
read one at a time. The normalize/weight/sort mechanics this needs are
generic (see orbit.candidate_ranking, shared with orbit.denoising_selection);
this module only supplies motion correction's own score components.

``metrics`` throughout this module is the same dict orbitapp's
_run_and_assess/_run_and_assess_3d already produce: mmd, mcm_before,
mcm_after, ecc, sv_before, sv_after (extra keys, e.g. the registered
movie itself, are ignored by candidate_score_components and passed
through unchanged by rank_candidates).
"""

from __future__ import annotations

import numpy as np

from .candidate_ranking import rank_candidates as _rank_candidates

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


def rank_candidates(candidates: list[dict], weights: dict | None = None) -> list[dict]:
    """Ranks motion-correction candidates by a composite score -- see
    orbit.candidate_ranking.rank_candidates for the full contract
    (per-list min-max normalization, weighted average defaulting to
    DEFAULT_WEIGHTS, "score"/"rank"/"score_components" added to a
    shallow copy of each candidate, every other key carried through
    unchanged)."""
    return _rank_candidates(candidates, candidate_score_components, DEFAULT_WEIGHTS, weights)
