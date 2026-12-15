"""Scoring and ranking for denoising candidates, the counterpart of
orbit.motion_selection for motion correction. Turns the metrics from
DenoisingTab's assessment functions into one composite score so several
candidates (e.g. one algorithm with different parameters) can be ranked.
The rescaling, weighting and sorting live in orbit.candidate_ranking. This
module only supplies denoising's score components.

``metrics`` in this module is the dict that orbitapp.tabs.denoising_tab's
assessment functions produce: corr_before, corr_after, ljung_box_failed,
ljung_box_total, residual_energy_fraction. Extra keys (e.g. the denoised
movie) are ignored by candidate_score_components and kept unchanged by
rank_candidates.
"""

from __future__ import annotations

from .candidate_ranking import rank_candidates as _rank_candidates

# Equal weight on the two metrics where the better direction is clear.
# residual_energy_fraction is left out on purpose because neither a low nor
# a high value is reliably better (too low means denoising did nothing, too
# high means it removed real signal). Pass a weights dict that includes it
# to use it.
DEFAULT_WEIGHTS = {"corr_gain": 1.0, "ljung_box_pass_rate": 1.0}


def candidate_score_components(metrics: dict) -> dict:
    """The quantities rank_candidates combines (higher is better for the
    first two):

    - corr_gain = corr_after - corr_before. The gain in mean local pixel
      correlation. Unlike corr_after alone, it does not depend on the
      dataset's baseline correlation.
    - ljung_box_pass_rate = 1 - ljung_box_failed / ljung_box_total.
      Higher means fewer pixels show signs that real signal was removed.
    - residual_energy_fraction, unchanged (see DEFAULT_WEIGHTS for why it
      is not weighted by default).
    """
    total = metrics["ljung_box_total"]
    pass_rate = 1.0 - metrics["ljung_box_failed"] / total if total else 1.0
    return {
        "corr_gain": metrics["corr_after"] - metrics["corr_before"],
        "ljung_box_pass_rate": pass_rate,
        "residual_energy_fraction": metrics["residual_energy_fraction"],
    }


def rank_candidates(candidates: list[dict], weights: dict | None = None) -> list[dict]:
    """Ranks denoising candidates by a composite score, with weights
    defaulting to DEFAULT_WEIGHTS. See
    orbit.candidate_ranking.rank_candidates for details."""
    return _rank_candidates(candidates, candidate_score_components, DEFAULT_WEIGHTS, weights)
