import numpy as np
import pytest

from orbit.parameter_sweep import sweep_method

# A fake run_candidate whose "goodness" is monotonic in how close each
# param is to its own target -- mmd_score and mcm_gain (see
# orbit.motion_selection.candidate_score_components) both come out equal
# to goodness directly, and sv_before/sv_after are held constant across
# every candidate (equal participation ratios -> a constant svd_tightness_ratio
# of 1.0, which ties and so drops out of the ranking via min-max
# normalization) -- so ranking order is unambiguous and independent of
# rank_candidates' internal weighting, regardless of which keys a test
# varies.
_TARGETS = {"a": 2, "b": 20, "c": 5}


def _goodness(params: dict) -> float:
    return -sum(abs(params[key] - target) for key, target in _TARGETS.items() if key in params)


def _fake_metrics(params: dict) -> dict:
    goodness = _goodness(params)
    return {
        "mmd": -goodness,
        "mcm_before": 0.0,
        "mcm_after": goodness,
        "ecc": 0.5,
        "sv_before": np.array([2.0, 2.0]),
        "sv_after": np.array([1.0, 1.0]),
    }


def _counting_run_candidate(calls: list):
    def run_candidate(params: dict) -> dict:
        calls.append(dict(params))
        return _fake_metrics(params)

    return run_candidate


def test_grid_stage_runs_every_combination_of_the_grid_params():
    calls = []
    sweep_method(
        fixed_params={}, grid_params={"a": [1, 2], "b": [10, 20]}, coordinate_params={},
        run_candidate=_counting_run_candidate(calls),
    )
    seen = {(c["a"], c["b"]) for c in calls}
    assert seen == {(1, 10), (1, 20), (2, 10), (2, 20)}


def test_coordinate_stage_is_seeded_from_the_grid_winner_and_finds_the_global_optimum():
    ranked = sweep_method(
        fixed_params={}, grid_params={"a": [1, 2, 3], "b": [10, 20]}, coordinate_params={"c": [1, 5, 9]},
        run_candidate=lambda params: _fake_metrics(params),
    )
    assert ranked[0]["params"] == {"a": 2, "b": 20, "c": 5}
    assert ranked[0]["rank"] == 1


def test_coordinate_stage_holds_earlier_coordinate_params_at_their_own_best_while_sweeping_the_next():
    # Two coordinate params in sequence -- "c" must be optimized first and
    # held there while "d" (added on top of _TARGETS via fixed_params) is
    # swept, not reset back to its baseline.
    calls = []

    def run_candidate(params: dict) -> dict:
        calls.append(dict(params))
        goodness = _goodness(params) - abs(params.get("d", 0) - 7)
        return {
            "mmd": -goodness, "mcm_before": 0.0, "mcm_after": goodness, "ecc": 0.5,
            "sv_before": np.array([2.0, 2.0]), "sv_after": np.array([1.0, 1.0]),
        }

    ranked = sweep_method(
        fixed_params={}, grid_params={"a": [2], "b": [20]}, coordinate_params={"c": [1, 5, 9], "d": [3, 7]},
        run_candidate=run_candidate,
    )
    assert ranked[0]["params"] == {"a": 2, "b": 20, "c": 5, "d": 7}
    # The "d" round (d != its own baseline of 3) must have been run with
    # c already at its optimized value (5), not reset to its baseline (1).
    d_round = [c for c in calls if c.get("d") == 7]
    assert d_round and all(c["c"] == 5 for c in d_round)


def test_sweep_deduplicates_the_coordinate_stages_baseline_point_against_the_grid_stage():
    calls = []
    ranked = sweep_method(
        fixed_params={}, grid_params={"a": [1, 2], "b": [10, 20]}, coordinate_params={"c": [1, 5, 9]},
        run_candidate=_counting_run_candidate(calls),
    )
    # 4 grid combinations + 3 "c" values, minus 1 for the coordinate
    # stage's baseline (c=1) duplicating whichever grid combo won.
    assert len(calls) == 6
    assert len(ranked) == 6  # every distinct candidate is returned, not just the winners


def test_sweep_returns_candidates_ranked_globally_not_per_stage():
    ranked = sweep_method(
        fixed_params={}, grid_params={"a": [1, 2, 3], "b": [10, 20]}, coordinate_params={"c": [1, 5, 9]},
        run_candidate=lambda params: _fake_metrics(params),
    )
    scores = [c["score"] for c in ranked]
    assert scores == sorted(scores, reverse=True)
    assert [c["rank"] for c in ranked] == list(range(1, len(ranked) + 1))


def test_sweep_with_no_coordinate_params_returns_just_the_grid_stage():
    ranked = sweep_method(
        fixed_params={"n_iter": 1}, grid_params={"a": [1, 2]}, coordinate_params={},
        run_candidate=lambda params: _fake_metrics(params),
    )
    assert len(ranked) == 2
    assert all(c["params"]["n_iter"] == 1 for c in ranked)


def test_sweep_raises_without_grid_params():
    with pytest.raises(ValueError, match="grid parameter"):
        sweep_method(
            fixed_params={}, grid_params={}, coordinate_params={"c": [1, 2]},
            run_candidate=lambda params: _fake_metrics(params),
        )
