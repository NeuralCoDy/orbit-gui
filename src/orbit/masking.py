"""Zeroing out background pixels with a thresholded binary mask.

``triangle_mask`` reproduces pyGraFT's "Mask" tab default
(graft.preprocessing.triangle_mask, a thin wrapper around
skimage.filters.threshold_triangle). It calls skimage directly instead of
depending on graft, since scikit-image is already a dependency here.
``otsu_mask``, ``manual_mask`` and ``percentile_mask`` are further options
for data whose histogram does not suit the triangle method, or when the
user wants to set the threshold directly.

The mask functions accept a projection with any number of dimensions (2D
for the normal pipeline, 3D for volumetric), so they need no "_3d"
variants. apply_mask does depend on the axis order, so it has one
(apply_mask_3d)."""

from __future__ import annotations

import numpy as np
from skimage.filters import threshold_otsu, threshold_triangle


def triangle_mask(projection: np.ndarray) -> np.ndarray:
    """Thresholds a projection (e.g. a movie's mean image) into a boolean
    mask with the triangle method, an automatic threshold based on the
    histogram's shape. It suits the strongly right-skewed intensity
    histogram of a mostly-background field of view (a small bright tail of
    real signal next to a much larger dim background peak)."""
    thresh = threshold_triangle(projection)
    return projection > thresh


def otsu_mask(projection: np.ndarray) -> np.ndarray:
    """Thresholds with Otsu's method, which picks the threshold that
    maximizes the intensity variance between the two classes. It fits
    better than the triangle method when the histogram has two modes of
    similar size (foreground and background)."""
    thresh = threshold_otsu(projection)
    return projection > thresh


def manual_mask(projection: np.ndarray, threshold: float) -> np.ndarray:
    """Thresholds at a fixed, user-supplied intensity. For data where the
    automatic methods do not give the threshold the user wants, or to
    reuse a known threshold from an earlier run."""
    return projection > threshold


def percentile_mask(projection: np.ndarray, percentile: float) -> np.ndarray:
    """Keeps the brightest ``percentile`` percent of pixels (0-100). For
    example ``percentile=10`` keeps the brightest 10% of pixels whatever
    the projection's absolute intensity values."""
    thresh = np.percentile(projection, 100.0 - percentile)
    return projection > thresh


_MASK_FUNCS = {
    "triangle": lambda projection, **_kwargs: triangle_mask(projection),
    "otsu": lambda projection, **_kwargs: otsu_mask(projection),
    "manual": lambda projection, **kwargs: manual_mask(projection, kwargs["threshold"]),
    "percentile": lambda projection, **kwargs: percentile_mask(projection, kwargs["percentile"]),
}


def compute_mask(projection: np.ndarray, method: str, **kwargs) -> np.ndarray:
    """Calls the mask function named by ``method``. This is the one entry
    point orbitapp.tabs.mask_tab calls, so the method is a parameter
    instead of a different function to import. ``kwargs`` holds
    ``threshold`` or ``percentile`` if that method needs it."""
    if method not in _MASK_FUNCS:
        raise ValueError(f"Unknown mask method: {method!r} (expected one of {sorted(_MASK_FUNCS)})")
    return _MASK_FUNCS[method](projection, **kwargs)


def apply_mask(movie: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zeroes every pixel outside ``mask`` (H, W) across the whole
    (H, W, T) movie."""
    return movie * mask[:, :, None]


def apply_mask_3d(movie: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zeroes every voxel outside ``mask`` (L, W, D) across the whole
    (T, L, W, D) volumetric movie. The time-first counterpart of
    apply_mask."""
    return movie * mask[None, :, :, :]
