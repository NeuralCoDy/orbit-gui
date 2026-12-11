import pytest

from orbit.denoising_selection import candidate_score_components, rank_candidates


def _metrics(corr_before=0.5, corr_after=0.5, ljung_box_failed=0, ljung_box_total=100, residual_energy_fraction=0.1):
    return {
        "corr_before": corr_before,
        "corr_after": corr_after,
        "ljung_box_failed": ljung_box_failed,
        "ljung_box_total": ljung_box_total,
        "residual_energy_fraction": residual_energy_fraction,
    }


def test_candidate_score_components_signs_and_passthrough():
    comp = candidate_score_components(_metrics(corr_before=0.3, corr_after=0.8, ljung_box_failed=10, ljung_box_total=100))

    assert comp["corr_gain"] == pytest.approx(0.5)
    assert comp["ljung_box_pass_rate"] == pytest.approx(0.9)
    assert comp["residual_energy_fraction"] == pytest.approx(0.1)


def test_candidate_score_components_pass_rate_is_one_when_ljung_box_total_is_zero():
    comp = candidate_score_components(_metrics(ljung_box_failed=0, ljung_box_total=0))

    assert comp["ljung_box_pass_rate"] == 1.0


def test_rank_candidates_orders_best_first():
    worse = _metrics(corr_before=0.5, corr_after=0.5, ljung_box_failed=50, ljung_box_total=100)
    better = _metrics(corr_before=0.3, corr_after=0.9, ljung_box_failed=5, ljung_box_total=100)

    ranked = rank_candidates([worse, better])

    assert ranked[0]["rank"] == 1
    assert ranked[0]["score"] > ranked[1]["score"]
    assert ranked[0]["corr_after"] == 0.9


def test_rank_candidates_excludes_residual_energy_fraction_by_default():
    low = _metrics(residual_energy_fraction=0.1)
    high = _metrics(residual_energy_fraction=0.9)

    ranked = rank_candidates([low, high])

    assert ranked[0]["score"] == pytest.approx(ranked[1]["score"])


def test_rank_candidates_can_opt_residual_energy_fraction_into_the_score():
    low = _metrics(residual_energy_fraction=0.1)
    high = _metrics(residual_energy_fraction=0.9)

    ranked = rank_candidates([low, high], weights={"residual_energy_fraction": 1.0})

    assert ranked[0]["residual_energy_fraction"] == 0.9
    assert ranked[0]["score"] > ranked[1]["score"]


def test_rank_candidates_preserves_extra_keys_without_mutating_input():
    candidate = _metrics()
    candidate["algorithm"] = "gaussian"
    candidate["params"] = {"spatial_sigma": 2.0}

    ranked = rank_candidates([candidate, _metrics(corr_after=0.9)])

    assert any(c.get("algorithm") == "gaussian" for c in ranked)
    assert "score" not in candidate  # the input dict itself was not mutated


def test_rank_candidates_raises_on_empty_list():
    with pytest.raises(ValueError, match="at least one candidate"):
        rank_candidates([])
