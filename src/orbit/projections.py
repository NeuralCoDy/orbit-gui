"""Per-pixel summary projections of a (H, W, T) movie, plus (T, L, W, D)
volumetric versions. These are the first images shown for a loaded movie,
before any processing.
"""

from __future__ import annotations

import numpy as np

from . import _native
from ._blocks import chunked_median, chunked_variance


def _fano_ratio(mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    """``var / mean`` per pixel, and 0 where mean <= 0. Divides ``var`` in
    place (overwriting it), because ``var / mean`` and ``np.where`` would
    each allocate another output-sized array. That matters for a
    volumetric (L, W, D) projection, which can have hundreds of millions of
    voxels."""
    with np.errstate(invalid="ignore", divide="ignore"):
        np.divide(var, mean, out=var, where=mean > 0)
    var[mean <= 0] = 0.0
    return var


def mean_projection(movie: np.ndarray) -> np.ndarray:
    """Per-pixel mean across time."""
    return movie.mean(axis=2)


def median_projection(movie: np.ndarray) -> np.ndarray:
    """Per-pixel median across time. Robust to bright transients."""
    return chunked_median(movie, axis=2)


def variance_projection(movie: np.ndarray) -> np.ndarray:
    """Per-pixel variance across time. Highlights active pixels."""
    return chunked_variance(movie, axis=2)


def fano_factor_projection(movie: np.ndarray) -> np.ndarray:
    """Per-pixel Fano factor (variance / mean). Pixels with mean <= 0 get 0."""
    return _fano_ratio(movie.mean(axis=2), variance_projection(movie))


def _half_sample_mode_1d(x: np.ndarray) -> float:
    """Half-sample mode (Bickel & Fruehwirth 2006): repeatedly shrinks the
    sorted sample to its densest half until at most 3 points remain.
    Non-finite values are dropped first. Ported from pyGraFT's
    _half_sample_mode_1d, itself a port of CoDybase-MATLAB's
    halfSampleMode.cpp (the same algorithm SEUDO's upstream code compiles
    to C++). Each step depends on the previous one, so it cannot be
    vectorized across pixels the way mean, median and variance can.
    """
    x = np.sort(np.asarray(x, dtype=float))
    x = x[np.isfinite(x)]
    n = x.size
    if n == 0:
        return float("nan")

    offset = 0
    while True:
        if n == 1:
            return float(x[offset])
        if n == 2:
            return float((x[offset] + x[offset + 1]) / 2.0)
        if n == 3:
            a, b, c = x[offset], x[offset + 1], x[offset + 2]
            diff = (b - a) - (c - b)
            if diff < 0:
                return float((a + b) / 2.0)
            if diff > 0:
                return float((b + c) / 2.0)
            return float(b)

        N = int(np.ceil(0.5 * n))
        widths = x[offset + N - 1 : offset + n - 1] - x[offset : offset + n - N]
        j = int(np.argmin(widths))  # first occurrence, matching the C++ strict "<" comparison
        offset += j
        n = N


def mode_projection(movie: np.ndarray) -> np.ndarray:
    """Per-pixel half-sample mode across time. A robust estimate of the
    typical baseline value that is pulled toward bright transients less
    than the mean is.

    The algorithm runs sequentially per pixel and cannot be vectorized
    across pixels, so the multi-threaded C++ kernel in _native/ helps most
    here. Without it, the slower ``np.apply_along_axis`` path below runs
    (see _native/build_native.sh). Both paths first make a contiguous
    float32 copy, for the same reason as local_correlation_projection.
    """
    movie = np.ascontiguousarray(movie, dtype=np.float32)

    if _native.NATIVE_AVAILABLE:
        return np.asarray(_native.half_sample_mode_native(movie))

    return np.apply_along_axis(_half_sample_mode_1d, 2, movie)


def mean_projection_volumetric(movie: np.ndarray) -> np.ndarray:
    """Per-voxel mean across time, (T, L, W, D) -> (L, W, D). The
    volumetric version of mean_projection, reducing over axis 0 (time).
    The 2D projections reduce over ``axis=2`` for the (H, W, T) layout,
    which on a (T, L, W, D) volume would average over width instead."""
    return movie.mean(axis=0)


def median_projection_volumetric(movie: np.ndarray) -> np.ndarray:
    """Per-voxel median across time, (T, L, W, D) -> (L, W, D). See
    mean_projection_volumetric."""
    return chunked_median(movie, axis=0)


def variance_projection_volumetric(movie: np.ndarray) -> np.ndarray:
    """Per-voxel variance across time, (T, L, W, D) -> (L, W, D). See
    mean_projection_volumetric."""
    return chunked_variance(movie, axis=0)


def fano_factor_projection_volumetric(movie: np.ndarray) -> np.ndarray:
    """Per-voxel Fano factor across time, (T, L, W, D) -> (L, W, D).
    See mean_projection_volumetric."""
    return _fano_ratio(movie.mean(axis=0), variance_projection_volumetric(movie))


def mode_projection_volumetric(movie: np.ndarray) -> np.ndarray:
    """Per-voxel half-sample mode across time, (T, L, W, D) -> (L, W, D).

    mode_projection reduces over the last axis of a 3D array, so the
    volume is rearranged to (L, W*D, T) for the call and the result is
    reshaped back. Merging W and D does not change the result because each
    voxel's mode is computed independently."""
    T, L, W, D = movie.shape
    as_traces = np.moveaxis(movie, 0, -1).reshape(L, W * D, T)
    return mode_projection(as_traces).reshape(L, W, D)


def local_correlation_projection(movie: np.ndarray) -> np.ndarray:
    """Correlation of each pixel's trace with the mean trace of its (up
    to 8) neighbors. Cell footprints (pixels that vary together) stand out
    against independent per-pixel noise, as in Suite2p/CaImAn. Ported from
    roiapp's compute_image_local_corr.

    ``np.ascontiguousarray`` (instead of a plain dtype cast) matters here.
    A movie loaded with ``np.moveaxis`` (as orbitapp's loader does to turn
    a file's (T, H, W) into (H, W, T)) is a view whose time axis has the
    largest stride, so every per-pixel reduction over time reads memory in
    the worst order. A contiguous float32 copy (enough precision for
    display) alone made this 16x faster (54 s -> 3.4 s on a real
    256x256x2000 two-photon recording). The multi-threaded C++ kernel in
    _native/ is faster still. Without it, the numpy path below runs (see
    _native/build_native.sh).
    """
    movie = np.ascontiguousarray(movie, dtype=np.float32)

    if _native.NATIVE_AVAILABLE:
        return np.asarray(_native.local_correlation_native(movie))

    height, width, _n_frames = movie.shape

    padded = np.pad(movie, ((1, 1), (1, 1), (0, 0)))
    valid = np.pad(np.ones((height, width), dtype=np.float32), 1)

    neighbor_sum = np.zeros_like(movie)
    neighbor_count = np.zeros((height, width), dtype=np.float32)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            r, c = 1 + dr, 1 + dc
            neighbor_sum += padded[r : r + height, c : c + width, :]
            neighbor_count += valid[r : r + height, c : c + width]
    neighbor_avg = neighbor_sum / neighbor_count[:, :, None]

    own_c = movie - movie.mean(axis=2, keepdims=True)
    nb_c = neighbor_avg - neighbor_avg.mean(axis=2, keepdims=True)
    num = (own_c * nb_c).sum(axis=2)
    den = np.sqrt((own_c**2).sum(axis=2) * (nb_c**2).sum(axis=2))
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)
