import numpy as np
import pytest

from orbit.motion_selection import (
    candidate_score_components,
    participation_ratio,
    rank_candidates,
    svd_tightness_ratio,
)


def _metrics(mmd=0.0, mcm_before=0.5, mcm_after=0.5, ecc=0.5, sv_before=(1.0,), sv_after=(1.0,)):
    return {
        "mmd": mmd,
        "mcm_before": mcm_before,
        "mcm_after": mcm_after,
        "ecc": ecc,
        "sv_before": np.array(sv_before),
        "sv_after": np.array(sv_after),
    }


def test_participation_ratio_is_one_for_single_nonzero_component():
    assert participation_ratio(np.array([5.0, 0.0, 0.0])) == pytest.approx(1.0)


def test_participation_ratio_equals_length_for_equal_components():
    assert participation_ratio(np.array([2.0, 2.0, 2.0, 2.0])) == pytest.approx(4.0)


def test_participation_ratio_zero_for_all_zero_spectrum():
    assert participation_ratio(np.zeros(5)) == 0.0


def test_svd_tightness_ratio_greater_than_one_when_after_is_tighter():
    before = np.array([2.0, 2.0, 2.0, 2.0])  # participation ratio 4
    after = np.array([5.0, 0.0, 0.0, 0.0])  # participation ratio 1

    assert svd_tightness_ratio(before, after) > 1.0


def test_svd_tightness_ratio_less_than_one_when_after_is_worse():
    before = np.array([5.0, 0.0, 0.0, 0.0])
    after = np.array([2.0, 2.0, 2.0, 2.0])

    assert svd_tightness_ratio(before, after) < 1.0


def test_svd_tightness_ratio_handles_all_zero_after_without_raising():
    ratio = svd_tightness_ratio(np.array([5.0, 0.0]), np.zeros(2))

    assert np.isfinite(ratio)


def test_candidate_score_components_signs_and_passthrough():
    metrics = _metrics(mmd=-1.5, mcm_before=0.3, mcm_after=0.8, ecc=0.9, sv_before=(4.0, 0.0), sv_after=(2.0, 2.0))

    comp = candidate_score_components(metrics)

    assert comp["mmd_score"] == pytest.approx(1.5)
    assert comp["mcm_gain"] == pytest.approx(0.5)
    assert comp["ecc"] == pytest.approx(0.9)
    assert comp["svd_tightness_ratio"] == pytest.approx(svd_tightness_ratio(metrics["sv_before"], metrics["sv_after"]))


def test_rank_candidates_orders_best_first():
    worse = _metrics(mmd=0.0, mcm_before=0.5, mcm_after=0.5, sv_before=(2.0, 2.0), sv_after=(2.0, 2.0))
    better = _metrics(mmd=-2.0, mcm_before=0.3, mcm_after=0.9, sv_before=(2.0, 2.0), sv_after=(5.0, 0.0))

    ranked = rank_candidates([worse, better])

    assert ranked[0]["rank"] == 1
    assert ranked[1]["rank"] == 2
    assert ranked[0]["score"] > ranked[1]["score"]
    # the better candidate's mmd is the distinctive one -- confirm it's first
    assert ranked[0]["mmd"] == -2.0


def test_rank_candidates_excludes_ecc_by_default():
    low_ecc = _metrics(ecc=0.1)
    high_ecc = _metrics(ecc=0.9)

    ranked = rank_candidates([low_ecc, high_ecc])

    assert ranked[0]["score"] == pytest.approx(ranked[1]["score"])


def test_rank_candidates_can_opt_ecc_into_the_score():
    low_ecc = _metrics(ecc=0.1)
    high_ecc = _metrics(ecc=0.9)

    ranked = rank_candidates([low_ecc, high_ecc], weights={"ecc": 1.0})

    assert ranked[0]["ecc"] == 0.9
    assert ranked[0]["score"] > ranked[1]["score"]


def test_rank_candidates_preserves_extra_keys_without_mutating_input():
    candidate = _metrics()
    candidate["method"] = "rigid"
    candidate["params"] = {"max_shift": 15.0}

    ranked = rank_candidates([candidate, _metrics(mmd=-1.0)])

    assert any(c.get("method") == "rigid" for c in ranked)
    assert "score" not in candidate  # the input dict itself was not mutated


def test_rank_candidates_raises_on_empty_list():
    with pytest.raises(ValueError, match="at least one candidate"):
        rank_candidates([])


def test_rank_candidates_raises_when_all_weights_zero():
    with pytest.raises(ValueError, match="nonzero weight"):
        rank_candidates([_metrics()], weights={"mmd_score": 0.0})


def test_rank_candidates_handles_identical_candidates_without_nan():
    ranked = rank_candidates([_metrics(), _metrics()])

    assert np.isfinite(ranked[0]["score"])
    assert np.isfinite(ranked[1]["score"])
