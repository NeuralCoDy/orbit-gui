"""Shared helper for volumetric (T, L, W, D) movies. Projecting away the
depth axis gives the (H, W, T) layout that every 2D display widget and
quality metric in this codebase expects, so those can be reused on a
volumetric movie instead of being rewritten in 3D.
"""

from __future__ import annotations

import numpy as np


def depth_project(movie: np.ndarray, mode: str = "max") -> np.ndarray:
    """(T, L, W, D) -> (L, W, T) via a projection across depth.

    ``mode="max"`` (default) is a maximum-intensity projection. It keeps
    bright puncta as sharp peaks, so leftover x/y/z misalignment appears as
    blur or doubling instead of being averaged away as in a mean
    projection. ``mode="mean"`` is also available.
    """
    if mode == "max":
        projected = movie.max(axis=3)
    elif mode == "mean":
        projected = movie.mean(axis=3)
    else:
        raise ValueError(f"Unknown mode: {mode!r} (expected 'max' or 'mean')")
    return np.moveaxis(projected, 0, -1)
