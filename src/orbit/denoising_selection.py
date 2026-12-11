"""Scoring and ranking for denoising candidates -- mirrors
orbit.motion_selection's split for motion correction: turns the raw
metrics DenoisingTab's own assessment functions already produce into a
single composite score, so multiple candidates (same algorithm,
different parameters) can be ranked against each other. The normalize/
weight/sort mechanics live in orbit.candidate_ranking, shared with
orbit.motion_selection; this module only supplies denoising's own score
components.

``metrics`` throughout this module is the same dict orbitapp.tabs.
denoising_tab's own assessment functions produce: corr_before,
corr_after, ljung_box_failed, ljung_box_total, residual_energy_fraction
(extra keys, e.g. the denoised movie itself, are ignored by
candidate_score_components and passed through unchanged by
rank_candidates).
"""

from __future__ import annotations

from .candidate_ranking import rank_candidates as _rank_candidates

# Equal weight across the two metrics with an unambiguous "better"
# direction. residual_energy_fraction is deliberately excluded: neither
# a very low nor a very high value is reliably better (too low means
# denoising did nothing; too high means it removed real signal, not
# just noise) -- pass a custom weights dict including it to opt it in.
DEFAULT_WEIGHTS = {"corr_gain": 1.0, "ljung_box_pass_rate": 1.0}


def candidate_score_components(metrics: dict) -> dict:
    """The direction-corrected, cross-candidate-comparable quantities
    rank_candidates combines:

    - corr_gain = corr_after - corr_before -- the actual gain in mean
      local-pixel correlation, comparable across datasets with
      different baseline correlation, rather than corr_after's raw,
      dataset-dependent value
    - ljung_box_pass_rate = 1 - ljung_box_failed / ljung_box_total --
      higher means fewer pixels show evidence that real signal, not
      just noise, was removed there
    - residual_energy_fraction: passed through unchanged (see
      DEFAULT_WEIGHTS for why it's excluded by default)
    """
    total = metrics["ljung_box_total"]
    pass_rate = 1.0 - metrics["ljung_box_failed"] / total if total else 1.0
    return {
        "corr_gain": metrics["corr_after"] - metrics["corr_before"],
        "ljung_box_pass_rate": pass_rate,
        "residual_energy_fraction": metrics["residual_energy_fraction"],
    }


def rank_candidates(candidates: list[dict], weights: dict | None = None) -> list[dict]:
    """Ranks denoising candidates by a composite score -- see
    orbit.candidate_ranking.rank_candidates for the full contract
    (per-list min-max normalization, weighted average defaulting to
    DEFAULT_WEIGHTS, "score"/"rank"/"score_components" added to a
    shallow copy of each candidate, every other key carried through
    unchanged)."""
    return _rank_candidates(candidates, candidate_score_components, DEFAULT_WEIGHTS, weights)
