"""Scoring and ranking for motion-correction candidates. Turns the metrics
in orbit.motion_metrics into one composite score so several candidates
(different methods, or one method with different parameters) can be ranked
instead of compared one metric at a time. The rescaling, weighting and
sorting live in orbit.candidate_ranking (shared with
orbit.denoising_selection). This module only supplies motion correction's
score components.

``metrics`` in this module is the dict that orbitapp's _run_and_assess and
_run_and_assess_3d produce: mmd, mcm_before, mcm_after, ecc, sv_before,
sv_after. Extra keys (e.g. the registered movie) are ignored by
candidate_score_components and kept unchanged by rank_candidates.
"""

from __future__ import annotations

import numpy as np

from .candidate_ranking import rank_candidates as _rank_candidates

# Equal weight on the three metrics that measure registration quality.
# ecc is left out on purpose. It measures how similar the initial and final
# registration templates are (a sign of stable convergence), not how well
# the movie itself was registered. Pass a weights dict that includes "ecc"
# to use it.
DEFAULT_WEIGHTS = {"mmd_score": 1.0, "mcm_gain": 1.0, "svd_tightness_ratio": 1.0}


def participation_ratio(singular_values: np.ndarray) -> float:
    """Effective number of components in a singular-value spectrum,
    (sum(s))**2 / sum(s**2). Equals 1.0 when one singular value is nonzero
    (the most concentrated spectrum) and grows toward len(s) as the
    singular values become equal, which is what residual motion does.
    Returns 0.0 for an all-zero spectrum."""
    s = np.asarray(singular_values, dtype=np.float64)
    denom = float((s**2).sum())
    if denom <= 0:
        return 0.0
    return float(s.sum()) ** 2 / denom


def svd_tightness_ratio(sv_before: np.ndarray, sv_after: np.ndarray) -> float:
    """participation_ratio(before) / participation_ratio(after). Above 1
    means registration concentrated variance into fewer components (less
    residual motion), and below 1 means it got worse. A small epsilon
    keeps an all-zero ``sv_after`` from giving an infinite ratio."""
    pr_before = participation_ratio(sv_before)
    pr_after = participation_ratio(sv_after)
    return pr_before / (pr_after + 1e-12)


def candidate_score_components(metrics: dict) -> dict:
    """The quantities rank_candidates combines, all with higher meaning
    better, keyed by the names its weights dict uses:

    - mmd_score = -mmd (mmd improves as it becomes more negative).
    - mcm_gain = mcm_after - mcm_before. Unlike mcm_after alone, it does
      not depend on the dataset's baseline correlation.
    - svd_tightness_ratio (see that function).
    - ecc, unchanged (already in [-1, 1]). See DEFAULT_WEIGHTS for why it
      is not weighted by default.
    """
    return {
        "mmd_score": -metrics["mmd"],
        "mcm_gain": metrics["mcm_after"] - metrics["mcm_before"],
        "svd_tightness_ratio": svd_tightness_ratio(metrics["sv_before"], metrics["sv_after"]),
        "ecc": metrics["ecc"],
    }


def rank_candidates(candidates: list[dict], weights: dict | None = None) -> list[dict]:
    """Ranks motion-correction candidates by a composite score, with
    weights defaulting to DEFAULT_WEIGHTS. See
    orbit.candidate_ranking.rank_candidates for details."""
    return _rank_candidates(candidates, candidate_score_components, DEFAULT_WEIGHTS, weights)
