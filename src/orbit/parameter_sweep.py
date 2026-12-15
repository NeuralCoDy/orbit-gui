"""Parameter sweep: a small starting grid over a method's 2 most important
parameters, then a coordinate search (one parameter at a time) over the
rest, starting from the grid's best result. This avoids the number of runs
a full grid over every parameter would need (e.g. 3x3x2 = 18 for motion
correction's rigid method), while the small grid still captures some
interaction between parameters.

This module only chooses which parameter combinations to try and in what
order. Running a candidate and ranking the results are passed in as
callbacks (``run_candidate``, ``rank_candidates``), so the module does not
depend on any one stage and is easy to test with a fake scorer. Motion
correction uses it with orbit.motion_selection.rank_candidates (the
default), and DenoisingTab's sweep uses it with
orbit.denoising_selection.rank_candidates. Each stage's "selection" module
picks the best result, and this module picks which results to collect.
"""

from __future__ import annotations

from itertools import product
from typing import Callable

from .motion_selection import rank_candidates as _motion_rank_candidates

# params dict -> metrics dict, in whatever form the caller's
# rank_candidates expects. Called at most once per distinct combination
# of parameter values (see _SweepRunner).
RunCandidate = Callable[[dict], dict]
RankCandidates = Callable[[list], list]


class _SweepRunner:
    """Runs ``run_candidate`` at most once per distinct params dict. The
    coordinate stage's starting point is always one of the grid stage's
    combinations, and the first value tried for each coordinate parameter
    is often the current best, so without this cache those points would
    run twice."""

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
    run_candidate: RunCandidate, rank_candidates: RankCandidates = _motion_rank_candidates,
) -> list[dict]:
    """Runs the two-stage sweep and returns every distinct candidate that
    was run (grid and coordinate stages, without duplicates), ranked
    together by ``rank_candidates``. The caller gets every result, not
    only the winner.

    ``fixed_params``: params held at one value throughout (e.g. n_iter,
    init_batch).
    ``grid_params``: the most important params (typically 2), each with a
    short list of values. Every combination is run once, with each
    ``coordinate_params`` entry at its first ("baseline") value.
    ``coordinate_params``: the remaining params, each with its own list of
    values. Starting from the grid winner, they are swept one at a time in
    the order given, with every other parameter at its current best value.
    ``run_candidate``: see the module-level RunCandidate type.
    ``rank_candidates``: picks the grid winner, each coordinate round's
    winner, and the final order. Defaults to orbit.motion_selection's
    ranking. Pass another (e.g. orbit.denoising_selection.rank_candidates)
    for a stage with its own measure of "better".

    Raises ValueError if ``grid_params`` is empty, since then there is no
    starting point for the coordinate stage."""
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
