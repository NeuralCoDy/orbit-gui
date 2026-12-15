"""Picks a few representative pixel locations from a movie's local
correlation map for before/after visual checks in the stage tabs (for
example Denoising's traces). Shared here so each tab does not pick its own.
"""

from __future__ import annotations

import numpy as np

from ._peak_picking import select_separated_pixels
from .projections import local_correlation_projection


def qc_trace_samples(
    before: np.ndarray, after: np.ndarray, n_peaks: int = 2, n_low: int = 2, min_separation_frac: float = 0.2
) -> list[dict]:
    """Picks representative pixel locations from ``before``'s local
    correlation map and returns each location's before/after time trace.

    The picks are ``n_peaks`` correlation maxima (likely cell footprints)
    and ``n_low`` correlation minima (likely background or noise). Within
    each set, picks are at least ``min_separation_frac`` times the field of
    view's longer side apart. The traces are a visual check that goes
    alongside the summary metrics."""
    corr_map = local_correlation_projection(before)
    min_dist = min_separation_frac * max(corr_map.shape)
    locations = [("peak", r, c) for r, c in select_separated_pixels(corr_map, n_peaks, min_dist, descending=True)]
    locations += [("low", r, c) for r, c in select_separated_pixels(corr_map, n_low, min_dist, descending=False)]
    return [
        {
            "kind": kind,
            "row": r,
            "col": c,
            "corr": float(corr_map[r, c]),
            "before": np.asarray(before[r, c, :], dtype=float),
            "after": np.asarray(after[r, c, :], dtype=float),
        }
        for kind, r, c in locations
    ]
