"""3D (volumetric) versions of orbit.denoising's Gaussian and median
filters for (T, L, W, D) movies.

scipy's gaussian_filter and median_filter work in any number of
dimensions, so these are the same two scipy calls with the spatial width
applied equally to all three spatial axes (L, W, D) instead of two.

Wavelet and PCA denoising are not extended to 3D. Neither has a single
spatial width parameter (wavelet uses a wavelet family and decomposition
level, PCA uses a block tiling), so both remain 2D-only for now.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter


def denoise_gaussian_3d(mov: np.ndarray, spatial_sigma: float = 0.0, temporal_sigma: float = 0.0) -> np.ndarray:
    """Gaussian-smooths a (T, L, W, D) volumetric movie. ``spatial_sigma``
    applies to all three spatial axes (L, W, D). See
    orbit.denoising.denoise_gaussian for the (H, W, T) 2D version."""
    return gaussian_filter(mov, sigma=(temporal_sigma, spatial_sigma, spatial_sigma, spatial_sigma))


def denoise_median_3d(mov: np.ndarray, space_window: int = 3, time_window: int = 1) -> np.ndarray:
    """Median filter over a (time_window, space_window, space_window,
    space_window) window for a (T, L, W, D) volumetric movie. See
    orbit.denoising.denoise_median for the (H, W, T) 2D version."""
    return median_filter(mov, size=(time_window, space_window, space_window, space_window), mode="nearest")
