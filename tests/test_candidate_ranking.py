import numpy as np
import pytest

from orbit.candidate_ranking import rank_candidates

# A toy score_components: every candidate carries its own "good" and
# "bad" numbers directly, so a test can set up exact scores without any
# domain-specific metrics getting in the way.
_WEIGHTS = {"good": 1.0, "bad": 1.0}


def _components(candidate: dict) -> dict:
    return {"good": candidate["good"], "bad": -candidate["bad"]}


def _rank(candidates, weights=None):
    return rank_candidates(candidates, _components, _WEIGHTS, weights)


def test_rank_candidates_orders_best_first():
    worse = {"good": 0.0, "bad": 1.0}
    better = {"good": 1.0, "bad": 0.0}

    ranked = _rank([worse, better])

    assert ranked[0]["rank"] == 1
    assert ranked[1]["rank"] == 2
    assert ranked[0]["score"] > ranked[1]["score"]
    assert ranked[0]["good"] == 1.0


def test_rank_candidates_can_exclude_a_component_via_zero_weight():
    low = {"good": 0.1, "bad": 0.0}
    high = {"good": 0.9, "bad": 0.0}

    ranked = rank_candidates([low, high], _components, _WEIGHTS, weights={"good": 0.0, "bad": 1.0})

    assert ranked[0]["score"] == pytest.approx(ranked[1]["score"])


def test_rank_candidates_can_opt_a_component_back_in():
    low = {"good": 0.1, "bad": 0.0}
    high = {"good": 0.9, "bad": 0.0}

    ranked = _rank([low, high], weights={"good": 1.0})

    assert ranked[0]["good"] == 0.9
    assert ranked[0]["score"] > ranked[1]["score"]


def test_rank_candidates_preserves_extra_keys_without_mutating_input():
    candidate = {"good": 0.0, "bad": 0.0, "label": "a"}

    ranked = _rank([candidate, {"good": 1.0, "bad": 0.0}])

    assert any(c.get("label") == "a" for c in ranked)
    assert "score" not in candidate  # the input dict itself was not mutated


def test_rank_candidates_raises_on_empty_list():
    with pytest.raises(ValueError, match="at least one candidate"):
        _rank([])


def test_rank_candidates_raises_when_all_weights_zero():
    with pytest.raises(ValueError, match="nonzero weight"):
        rank_candidates([{"good": 0.0, "bad": 0.0}], _components, _WEIGHTS, weights={"good": 0.0, "bad": 0.0})


def test_rank_candidates_handles_identical_candidates_without_nan():
    ranked = _rank([{"good": 0.0, "bad": 0.0}, {"good": 0.0, "bad": 0.0}])

    assert np.isfinite(ranked[0]["score"])
    assert np.isfinite(ranked[1]["score"])
