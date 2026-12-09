"""A bounded-memory stand-in for movieslider's ``rebin_frames``.

MovieSliderWidget.show_movie derives its contrast presets from a histogram
of the movie's pixel values, after averaging every CONTRAST_BINNING (30)
consecutive frames to shrink a long movie
(movieslider.algorithms.contrast.compute_pixel_histogram -> rebin_frames).
roiapp 0.1.0's rebin_frames does that on a float64 copy of the whole movie,
pads the copy to a whole number of groups with np.concatenate (a second
copy) and lets np.nanmean copy it a third time, with two NaN masks. Two of
those copies are alive at a time, so it peaks at about 5.5x a float32
movie, the movie included: ~33 GiB for a 6 GiB movie. Every movie player
runs it -- the Load tab's, right after a load, and every Play popout -- so
a movie that fits in RAM a few times over could still get the app
OOM-killed just by being shown.

``rebin_frames`` below returns the same array, averaging a block of groups
at a time, so its float64 working set stays near ``_BLOCK_BYTES`` whatever
the movie's length. ``install()`` puts it in place of movieslider's;
compute_pixel_histogram looks the name up at call time, so every player
picks it up. It can go once roiapp's own rebin_frames is bounded.
"""

from __future__ import annotations

import numpy as np
from movieslider.algorithms import contrast as _contrast

_BLOCK_BYTES = 64 * 2**20  # float64 working set per block of groups


def rebin_frames(movie: np.ndarray, group_size: int) -> np.ndarray:
    """The NaN-ignoring mean of each run of ``group_size`` consecutive
    frames (last axis), the last run possibly shorter -- what
    movieslider's rebin_frames returns -- computed a block of runs at a
    time instead of on a float64 copy of the whole movie."""
    movie = np.asarray(movie)
    n_frames = movie.shape[-1]
    n_groups = -(-n_frames // group_size)  # ceil division
    out = np.empty(movie.shape[:-1] + (n_groups,), dtype=np.float64)
    group_bytes = 8 * group_size * max(1, int(np.prod(movie.shape[:-1])))
    step = max(1, _BLOCK_BYTES // group_bytes)  # groups per block
    for g0 in range(0, n_groups, step):
        g1 = min(g0 + step, n_groups)
        block = np.asarray(movie[..., g0 * group_size : g1 * group_size], dtype=np.float64)
        pad = (g1 - g0) * group_size - block.shape[-1]
        if pad:  # only the last block: its last group is short
            block = np.concatenate([block, np.full(block.shape[:-1] + (pad,), np.nan)], axis=-1)
        grouped = block.reshape(block.shape[:-1] + (g1 - g0, group_size))
        out[..., g0:g1] = np.nanmean(grouped, axis=-1)
    return out


def install() -> None:
    """Make every MovieSliderWidget's contrast histogram use
    ``rebin_frames`` above."""
    _contrast.rebin_frames = rebin_frames
