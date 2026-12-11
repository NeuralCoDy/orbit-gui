"""Parameter-sweep orchestration for motion-correction tuning: a small
warm-start grid over a method's 2 highest-impact parameters, followed by
a coordinate (one-at-a-time) search over the rest, seeded from the
grid's winner. Chosen over a full combinatorial grid across every
parameter specifically to avoid the blowup that would cause (e.g.
rigid's own 3x3x2 = 18 combinations if every parameter were gridded
together), while still capturing some parameter interaction via the
initial small grid.

This module is pure orchestration -- it decides WHICH parameter
combinations to try and in what order. The actual registration run
(expensive, GUI/orbit.motion_correction-specific) is injected as a
callback, so this module has no dependency on orbit.motion_correction
and is trivially testable with a fake scorer. Mirrors the
orbit.motion_selection split: that module decides which of a set of
results is best; this one decides which results to collect in the
first place.
"""

from __future__ import annotations

from itertools import product
from typing import Callable

from .motion_selection import rank_candidates

# params dict -> metrics dict (mmd, mcm_before, mcm_after, ecc, sv_before,
# sv_after -- see motion_selection.candidate_score_components). Called at
# most once per distinct combination of parameter values (see _SweepRunner).
RunCandidate = Callable[[dict], dict]


class _SweepRunner:
    """Runs ``run_candidate`` at most once per distinct params dict --
    the coordinate stage's starting point is, by construction, identical
    to one of the grid stage's own combinations (same grid values, same
    coordinate-param baseline), so without this cache that point would
    be registered twice."""

    def __init__(self, run_candidate: RunCandidate) -> None:
        self._run_candidate = run_candidate
        self._cache: dict[tuple, dict] = {}
        self.candidates: list[dict] = []

    def run(self, params: dict) -> dict:
        key = tuple(sorted(params.items()))
        if key in self._cache:
            return self._cache[key]
        candidate = {**self._run_candidate(params), "params": dict(params)}
        self._cache[key] = candidate
        self.candidates.append(candidate)
        return candidate


def sweep_method(
    fixed_params: dict, grid_params: dict[str, list], coordinate_params: dict[str, list],
    run_candidate: RunCandidate,
) -> list[dict]:
    """Runs the two-stage sweep and returns EVERY distinct candidate run
    (grid + coordinate stage, deduplicated -- see _SweepRunner), ranked
    together by orbit.motion_selection.rank_candidates -- never just the
    winner at each step, so the caller gets the full picture rather than
    a single recommendation.

    ``fixed_params``: single-valued params held constant throughout
    (e.g. n_iter, init_batch).
    ``grid_params``: the highest-impact params (typically 2), each with
    a short list of candidate values -- every combination (their
    Cartesian product) is run once, holding every ``coordinate_params``
    entry at its own first ("baseline") value.
    ``coordinate_params``: the remaining params, each with its own
    candidate values, swept one at a time in the order given (holding
    every other parameter -- grid or coordinate -- at its current best
    value), seeded from the grid stage's own winner.
    ``run_candidate``: see the module-level RunCandidate type.

    Raises ValueError if ``grid_params`` is empty (there would be no
    warm start to seed the coordinate stage from)."""
    if not grid_params:
        raise ValueError("sweep_method requires at least one grid parameter")

    runner = _SweepRunner(run_candidate)
    coordinate_baseline = {name: values[0] for name, values in coordinate_params.items()}

    grid_names = list(grid_params)
    grid_candidates = [
        runner.run({**fixed_params, **coordinate_baseline, **dict(zip(grid_names, combo))})
        for combo in product(*(grid_params[name] for name in grid_names))
    ]
    best_grid_params = rank_candidates(grid_candidates)[0]["params"]

    current_best = best_grid_params
    for name, values in coordinate_params.items():
        round_candidates = [runner.run({**current_best, name: value}) for value in values]
        current_best = rank_candidates(round_candidates)[0]["params"]

    return rank_candidates(runner.candidates)
