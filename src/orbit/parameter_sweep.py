"""Parameter-sweep orchestration: a small warm-start grid over a
method's 2 highest-impact parameters, followed by a coordinate
(one-at-a-time) search over the rest, seeded from the grid's winner.
Chosen over a full combinatorial grid across every parameter
specifically to avoid the blowup that would cause (e.g. motion
correction's rigid method has its own 3x3x2 = 18 combinations if every
parameter were gridded together), while still capturing some parameter
interaction via the initial small grid.

This module is pure orchestration -- it decides WHICH parameter
combinations to try and in what order. Both the run itself (expensive,
domain-specific) and how to rank the results it produces are injected
as callbacks (``run_candidate``/``rank_candidates``), so this module has
no dependency on any one domain and is trivially testable with a fake
scorer. Originally built for motion-correction tuning
(orbit.motion_selection.rank_candidates); DenoisingTab's own parameter
sweep reuses it unchanged with orbit.denoising_selection.rank_candidates
instead. Mirrors each domain's own "selection" module split: that module
decides which of a set of results is best; this one decides which
results to collect in the first place.
"""

from __future__ import annotations

from itertools import product
from typing import Callable

from .motion_selection import rank_candidates as _motion_rank_candidates

# params dict -> metrics dict, in whatever shape the caller's own
# rank_candidates expects. Called at most once per distinct combination
# of parameter values (see _SweepRunner).
RunCandidate = Callable[[dict], dict]
RankCandidates = Callable[[list], list]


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
    run_candidate: RunCandidate, rank_candidates: RankCandidates = _motion_rank_candidates,
) -> list[dict]:
    """Runs the two-stage sweep and returns EVERY distinct candidate run
    (grid + coordinate stage, deduplicated -- see _SweepRunner), ranked
    together by ``rank_candidates`` -- never just the winner at each
    step, so the caller gets the full picture rather than a single
    recommendation.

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
    ``rank_candidates``: picks the grid stage's winner, each coordinate
    round's winner, and the final returned ordering -- defaults to
    orbit.motion_selection's own ranking (this module's original use);
    pass a different one (e.g. orbit.denoising_selection.rank_candidates)
    for a domain with its own notion of "better".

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
