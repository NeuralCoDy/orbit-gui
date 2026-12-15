"""Shared mask helpers: trace extraction, disk masks and footprint
cleanup. Used by every ROI method (correlation-based, PCA-ICA, CNMF,
GraFT) and by the neuropil ring computation.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label

EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)  # scipy.ndimage label/binary_dilation structure, shared by every ROI post-processing step


def masked_mean_trace(movie: np.ndarray, mask: np.ndarray, frame_limit: int | None = None) -> np.ndarray:
    """Per-frame mean of ``movie`` over ``mask``'s True pixels; zeros if
    the mask is empty."""
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        n_frames = movie.shape[2] if frame_limit is None else min(frame_limit, movie.shape[2])
        return np.zeros(n_frames)
    frames = movie[rows, cols, :frame_limit]
    return np.asarray(frames, dtype=np.float64).mean(axis=0)


def disk_mask(height: int, width: int, center: tuple[float, float], radius: float) -> np.ndarray:
    """Boolean disk of ``radius`` around ``center`` on a (height, width)
    grid. Shared by correlation-based seed growth and CNMF's spatial
    update, which is restricted to a search radius."""
    rr, cc = np.ogrid[:height, :width]
    d2 = (rr - center[0]) ** 2 + (cc - center[1]) ** 2
    return d2 <= radius**2


def threshold_footprint(footprint: np.ndarray, quantile: float = 0.5) -> np.ndarray:
    """Zeros the bottom ``quantile`` of a footprint's nonzero weights, then
    keeps only the connected region that contains the peak pixel.

    The low weights are mostly fitting noise spread thinly over a
    component's support. This is CaImAn's spatial post-processing cleanup,
    reused here for any method (CNMF, GraFT) whose spatial output is a
    continuous-valued footprint instead of a clean mask.

    Works in any number of dimensions (2D for the image-space methods, 3D
    for GraFT's volumetric patches). The connectivity structure is a
    full 3x3x... block matching ``footprint.ndim``, which equals
    EIGHT_CONNECTED in 2D."""
    if not footprint.any():
        return footprint
    nz = footprint[footprint > 0]
    thresh = np.quantile(nz, quantile)
    cleaned = np.where(footprint >= thresh, footprint, 0.0)
    if not cleaned.any():
        return cleaned
    peak = np.unravel_index(np.argmax(footprint), footprint.shape)
    labeled, _n = label(cleaned > 0, structure=np.ones((3,) * cleaned.ndim, dtype=bool))
    keep_label = labeled[peak]
    if keep_label == 0:
        return cleaned
    return np.where(labeled == keep_label, cleaned, 0.0)
