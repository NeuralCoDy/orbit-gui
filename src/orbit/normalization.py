"""Centering (subtracting a baseline) and normalization (dividing by a
baseline) for a (H, W, T) movie, e.g. a Delta-F/F-style transform. Ported
from the centering and normalization half of pyGraFT's
graft/preprocessing.py preprocess_data. Filtering and temporal averaging
are in orbit.denoising instead.
"""

from __future__ import annotations

import numpy as np

from ._blocks import _chunked_reduce, chunked_median
from .projections import _half_sample_mode_1d, mode_projection

_MAD_CONST = 0.6741891400433162  # matches robustSTD.m's exact constant


def _block_mad(block: np.ndarray) -> np.ndarray:
    """Median absolute deviation of ``block`` over axis 0, run by
    _chunked_reduce on each block. Overwrites ``block``, which is safe
    because _chunked_reduce passes in a copy."""
    block -= np.median(block, axis=0, keepdims=True)
    np.abs(block, out=block)
    return np.median(block, axis=0, overwrite_input=True)


def robust_std(x: np.ndarray, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> np.ndarray:
    """Robust standard deviation: the median absolute deviation divided by
    _MAD_CONST.

    A single ``int`` axis (the per-pixel or per-voxel baseline on a movie
    that can be multi-GB) is computed in blocks. ``axis=None`` or a tuple
    of axes (e.g. orbit.denoising's per-subband
    ``robust_std(coeffs, axis=(-2, -1))``) uses the plain formula. Those
    inputs are never movie-sized, and a median over several axes cannot be
    split into blocks along one axis anyway."""
    x = np.asarray(x, dtype=float)
    if isinstance(axis, int):
        return _chunked_reduce(x, axis, _block_mad, keepdims, np.float64) / _MAD_CONST
    centered = x - np.median(x, axis=axis, keepdims=True)
    return np.median(np.abs(centered), axis=axis, keepdims=keepdims) / _MAD_CONST


def _mode_baseline(x: np.ndarray, axis: int | None = None, keepdims: bool = False) -> np.ndarray:
    """Half-sample mode with the same call signature as np.median,
    np.mean, etc., so it can sit in _CENTER_BASELINES next to them. Only
    ``axis=None`` (one scalar for the whole array) and ``axis=2`` (per
    pixel) are used. Any non-None axis is treated as the per-pixel case,
    which uses mode_projection and its native C++ fast path instead of a
    slow apply_along_axis loop.
    """
    if axis is None:
        result = _half_sample_mode_1d(x.ravel())
        return np.full((1,) * x.ndim, result) if keepdims else result
    result = mode_projection(x)
    return result[:, :, None] if keepdims else result


_CENTER_BASELINES = {"median": chunked_median, "mean": np.mean, "min": np.min, "mode": _mode_baseline}
_NORM_BASELINES = {"median": chunked_median, "mean": np.mean, "max": np.max, "robuststd": robust_std}


def _center_baseline(movie: np.ndarray, baseline_name: str, pixel_wise: bool) -> np.ndarray:
    baseline_fn = _CENTER_BASELINES[baseline_name]
    return baseline_fn(movie, axis=2, keepdims=True) if pixel_wise else baseline_fn(movie)


def _norm_baseline(movie: np.ndarray, baseline_name: str, pixel_wise: bool) -> np.ndarray:
    baseline_fn = _NORM_BASELINES[baseline_name]
    if pixel_wise:
        baseline = baseline_fn(movie, axis=2, keepdims=True)
        return np.where(baseline == 0, 1.0, baseline)
    baseline = baseline_fn(movie)
    return 1.0 if baseline == 0 else baseline


def compute_baselines(
    movie: np.ndarray,
    *,
    center: bool = True,
    normalize: bool = True,
    center_baseline: str = "min",
    norm_baseline: str = "median",
    pixel_center: bool = False,
    pixel_norm: bool = False,
) -> dict:
    """Computes, without applying, the center and normalize baselines
    that normalize_movie() would use for ``movie``.

    This is separate from normalize_movie so a caller can fit baselines
    once from a representative sample and later apply them to a different,
    possibly much larger, array with apply_baselines(). For example
    orbitapp.tabs.normalization_tab.NormalizationTab._chunked_commit fits
    them from the Apply preview and reuses them for every chunk of a
    memory-mapped movie's full-length Commit. Statistics like ``median``,
    ``mode`` and ``robuststd`` cannot be computed exactly from streamed
    chunks without keeping every value anyway.
    """
    movie = np.asarray(movie, dtype=float)
    baselines: dict = {}
    if center:
        baselines["center"] = _center_baseline(movie, center_baseline, pixel_center)
    if normalize:
        baselines["normalize"] = _norm_baseline(movie, norm_baseline, pixel_norm)
    return baselines


def apply_baselines(movie: np.ndarray, baselines: dict, *, center: bool = True, normalize: bool = True) -> np.ndarray:
    """Applies baselines from compute_baselines() to ``movie``. They may
    have been computed from this movie or from another one (e.g. a
    representative sample). A per-pixel baseline broadcasts against any T,
    so ``movie`` can be the whole movie or one time chunk of a longer one.
    NaNs in the result (e.g. from 0/0) are set to 0."""
    movie = np.asarray(movie, dtype=float)
    if center and "center" in baselines:
        movie = movie - baselines["center"]
    if normalize and "normalize" in baselines:
        movie = movie / baselines["normalize"]
    return np.nan_to_num(movie, nan=0.0)


def normalize_movie(
    movie: np.ndarray,
    *,
    center: bool = True,
    normalize: bool = True,
    center_baseline: str = "min",
    norm_baseline: str = "median",
    pixel_center: bool = False,
    pixel_norm: bool = False,
) -> np.ndarray:
    """Subtracts a baseline (center), then divides by a second baseline
    (normalize). ``pixel_center`` and ``pixel_norm`` compute that baseline
    per pixel (over time) instead of as one scalar for the whole movie.
    ``center_baseline`` is one of {"min", "median", "mean", "mode"} and
    ``norm_baseline`` one of {"median", "mean", "max", "robuststd"}. A
    normalize baseline of 0 is replaced by 1.
    """
    movie = np.asarray(movie, dtype=float)
    baselines = compute_baselines(
        movie, center=center, normalize=normalize, center_baseline=center_baseline, norm_baseline=norm_baseline,
        pixel_center=pixel_center, pixel_norm=pixel_norm,
    )
    return apply_baselines(movie, baselines, center=center, normalize=normalize)


def describe_normalization(
    center: bool, center_baseline: str, pixel_center: bool, normalize: bool, norm_baseline: str, pixel_norm: bool
) -> str:
    """Short summary of a normalize_movie() call, e.g.
    "(pixel-mode, pixel-median)" or "([], all-median)". Shown as the detail
    for a committed normalization step in the pipeline breadcrumb, since
    "Normalize" alone does not say which baselines were used or whether
    they were per pixel."""

    def _describe(enabled: bool, baseline: str, pixel_wise: bool) -> str:
        if not enabled:
            return "[]"
        return f"{'pixel' if pixel_wise else 'all'}-{baseline}"

    return f"({_describe(center, center_baseline, pixel_center)}, {_describe(normalize, norm_baseline, pixel_norm)})"


def summary_stats(movie: np.ndarray) -> dict[str, float]:
    """Min, max, mean and standard deviation of the movie. A quick check
    that centering and normalization gave reasonable values (not blowing
    up or collapsing to zero)."""
    return {
        "min": float(movie.min()),
        "max": float(movie.max()),
        "mean": float(movie.mean()),
        "std": float(movie.std()),
    }


def pixel_value_histogram(trace: np.ndarray, n_bins: int = 20) -> dict:
    """Histogram of one pixel's values over time, plus their mean, median
    and half-sample mode."""
    trace = np.asarray(trace, dtype=float)
    counts, edges = np.histogram(trace, bins=n_bins)
    return {
        "edges": edges,
        "counts": counts,
        "mean": float(trace.mean()),
        "median": float(np.median(trace)),
        "mode": float(_half_sample_mode_1d(trace)),
    }
