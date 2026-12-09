"""Centering and scale normalization for a (H, W, T) movie -- e.g. a
Delta-F/F-style transform. Ported from pyGraFT's graft/preprocessing.py
preprocess_data (the centering/normalization half only; filtering/
temporal averaging are orbit.denoising's job instead).
"""

from __future__ import annotations

from functools import partial

import numpy as np

from ._blocks import _chunked_reduce, chunked_median, iter_axis_slices
from .projections import _half_sample_mode_1d, _half_sample_mode_sorted, mode_projection

_MAD_CONST = 0.6741891400433162  # matches robustSTD.m's exact constant


def _global_median(x: np.ndarray, overwrite_input: bool = False) -> np.float64:
    """The median of every value in ``x`` as float64 -- what
    ``np.median(x.astype(np.float64))`` returns -- without that float64
    copy or np.median's own partition copy of it. Partitions one flat copy
    of ``x`` in its own dtype (or ``x`` itself, with ``overwrite_input``)
    and averages the middle pair in float64: widening to float64 is exact
    and keeps the order, so the value is the same. Like np.median, a NaN
    anywhere gives NaN."""
    part = x.reshape(-1) if overwrite_input else x.flatten()
    n = part.size
    if n == 0:
        return np.float64(np.nan)
    lo, hi = (n - 1) // 2, n // 2
    can_be_nan = np.issubdtype(part.dtype, np.inexact)
    # np.median's own trick: also partitioning at n - 1 puts the largest
    # value last, and NaN sorts above everything.
    part.partition([lo, hi, n - 1] if can_be_nan else [lo, hi])
    if can_be_nan and np.isnan(part[-1]):
        return np.float64(np.nan)
    return (np.float64(part[lo]) + np.float64(part[hi])) / 2.0


def _global_mode(x: np.ndarray) -> float:
    """Half-sample mode of every finite value in ``x`` -- what
    ``_half_sample_mode_1d(x.ravel())`` returns -- sorting one copy of
    ``x`` in its own dtype rather than a float64 copy of it."""
    s = np.sort(x, axis=None)
    if np.issubdtype(s.dtype, np.inexact):
        # NaN sorts last and -inf/+inf to the two ends. The bounds must be
        # of s's own dtype: a float64 one (e.g. a plain np.inf) makes
        # searchsorted copy all of s to float64 first.
        inf = s.dtype.type(np.inf)
        s = s[np.searchsorted(s, -inf, side="right") : np.searchsorted(s, inf, side="left")]
    return _half_sample_mode_sorted(s)


def _block_mad(block: np.ndarray) -> np.ndarray:
    """Median absolute deviation of ``block`` over axis 0 -- the two-pass
    reduction _chunked_reduce runs per block (mutates ``block`` in place,
    which _chunked_reduce hands it a private copy for)."""
    block -= np.median(block, axis=0, keepdims=True)
    np.abs(block, out=block)
    return np.median(block, axis=0, overwrite_input=True)


def robust_std(x: np.ndarray, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> np.ndarray:
    """Median-absolute-deviation-based robust standard deviation.

    A single ``int`` axis (the per-pixel/per-voxel baseline case, on a
    movie/volume that can be multi-GB) is chunked, and ``x`` is widened
    to float64 one block at a time there, never as a whole. ``axis=None``
    (one value for all of ``x``, e.g. a whole-movie normalization
    baseline, also movie-scale) builds a single float64 array,
    ``|x - median|``, and takes both medians with _global_median. A
    multi-axis tuple (orbit.denoising's per-subband
    ``robust_std(coeffs, axis=(-2, -1))``) falls back to the plain
    formula -- never movie-scale, and a multi-axis median can't be
    blocked one axis at a time anyway."""
    x = np.asarray(x)
    if isinstance(axis, int):
        return _chunked_reduce(x, axis, _block_mad, keepdims, np.float64) / _MAD_CONST
    if axis is None:
        dev = np.subtract(np.atleast_1d(x), _global_median(x), dtype=np.float64)
        np.abs(dev, out=dev)
        result = _global_median(dev, overwrite_input=True) / _MAD_CONST
        return np.full((1,) * x.ndim, result) if keepdims else result
    x = np.asarray(x, dtype=float)
    centered = x - np.median(x, axis=axis, keepdims=True)
    return np.median(np.abs(centered), axis=axis, keepdims=keepdims) / _MAD_CONST


def _mode_baseline(x: np.ndarray, axis: int | None = None, keepdims: bool = False) -> np.ndarray:
    """half-sample mode, called the same way as np.median/np.mean/etc so
    it can sit in _CENTER_BASELINES alongside them. Only ``axis=None``
    (whole-array scalar) and ``axis=2`` (this module's per-pixel case)
    are used here; the latter reuses mode_projection's own native-C++
    fast path rather than re-deriving a slow apply_along_axis loop.
    """
    if axis is None:
        result = _global_mode(x)
        return np.full((1,) * x.ndim, result) if keepdims else result
    result = mode_projection(x)
    return result[:, :, None] if keepdims else result


def _median64(x: np.ndarray, axis: int | None = None, keepdims: bool = False) -> np.ndarray:
    """Median as float64, from ``x`` in its own dtype: per pixel one block
    at a time (chunked_median), or of every value (_global_median)."""
    if axis is None:
        result = _global_median(x)
        return np.full((1,) * x.ndim, result) if keepdims else result
    return chunked_median(x, axis=axis, keepdims=keepdims, out_dtype=np.float64)


# Baselines see the movie in its own dtype (see compute_baselines), so
# median and mean are computed to float64 here instead of inheriting a
# float32 movie's precision.
_mean64 = partial(np.mean, dtype=np.float64)
_CENTER_BASELINES = {"median": _median64, "mean": _mean64, "min": np.min, "mode": _mode_baseline}
_NORM_BASELINES = {"median": _median64, "mean": _mean64, "max": np.max, "robuststd": robust_std}


def _center_baseline(movie: np.ndarray, baseline_name: str, pixel_wise: bool) -> np.ndarray:
    baseline_fn = _CENTER_BASELINES[baseline_name]
    if pixel_wise:
        return np.asarray(baseline_fn(movie, axis=2, keepdims=True), dtype=float)
    return np.float64(baseline_fn(movie))


def _norm_baseline(movie: np.ndarray, baseline_name: str, pixel_wise: bool) -> np.ndarray:
    baseline_fn = _NORM_BASELINES[baseline_name]
    if pixel_wise:
        baseline = np.asarray(baseline_fn(movie, axis=2, keepdims=True), dtype=float)
        return np.where(baseline == 0, 1.0, baseline)
    baseline = np.float64(baseline_fn(movie))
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
    """Computes (without applying) the center/normalize baselines
    normalize_movie() would use for ``movie``. Split out from
    normalize_movie so a caller can fit baselines once from a
    representative sample and apply them to a *different*, possibly
    much larger array later via apply_baselines() -- see
    orbitapp.tabs.normalization_tab.NormalizationTab._chunked_commit,
    which fits from the Apply preview and reuses the result across every
    chunk of a memory-mapped movie's full-length Commit, since baseline
    statistics like ``median``/``mode``/``robuststd`` can't be computed
    exactly from streamed chunks without keeping every value anyway.

    ``movie`` is never copied to float64 as a whole: per-pixel median
    and robuststd widen one block at a time, mean accumulates in
    float64, min/max are exact in any dtype, and mode works on float32.
    A whole-movie (global scalar) median or mode works on one copy of
    the movie in its own dtype, and a whole-movie robuststd on one
    float64 array, ``|movie - median|``.
    """
    movie = np.asarray(movie)
    baselines: dict = {}
    if center:
        baselines["center"] = _center_baseline(movie, center_baseline, pixel_center)
    if normalize:
        baselines["normalize"] = _norm_baseline(movie, norm_baseline, pixel_norm)
    return baselines


def apply_baselines(movie: np.ndarray, baselines: dict, *, center: bool = True, normalize: bool = True) -> np.ndarray:
    """Applies baselines from compute_baselines() (computed against this
    same movie, or a different one -- e.g. a representative sample) to
    ``movie``. A per-pixel baseline broadcasts against any T, so this
    works the same whether ``movie`` is the whole movie the baseline was
    fit from or just one time-chunk of a much longer one.

    Works on one float64 copy of ``movie``, transformed in place;
    ``movie`` itself is never modified. Chaining ``movie - c``, ``/ s``
    and ``np.nan_to_num`` instead allocates a new movie-sized float64
    array at every step."""
    out = np.array(movie, dtype=float)  # always a copy, even of a float64 movie
    if center and "center" in baselines:
        out -= baselines["center"]
    if normalize and "normalize" in baselines:
        out /= baselines["normalize"]
    # np.nan_to_num builds three whole-array boolean masks (nan, +inf,
    # -inf) even with copy=False; a slab at a time keeps them slab-sized.
    for sl in iter_axis_slices(out.shape, 0):
        np.nan_to_num(out[sl], copy=False, nan=0.0)
    return out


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
    """Subtract a baseline (center) then divide by a scale (normalize).
    ``pixel_center``/``pixel_norm`` compute the baseline per pixel
    (reduced over time) rather than one global scalar for the whole
    movie. ``center_baseline`` in {"min", "median", "mean", "mode"},
    ``norm_baseline`` in {"median", "mean", "max", "robuststd"}.

    With per-pixel baselines, peak memory is ``movie`` plus one float64
    copy of it (the result) -- see compute_baselines/apply_baselines.
    """
    baselines = compute_baselines(
        movie, center=center, normalize=normalize, center_baseline=center_baseline, norm_baseline=norm_baseline,
        pixel_center=pixel_center, pixel_norm=pixel_norm,
    )
    return apply_baselines(movie, baselines, center=center, normalize=normalize)


def describe_normalization(
    center: bool, center_baseline: str, pixel_center: bool, normalize: bool, norm_baseline: str, pixel_norm: bool
) -> str:
    """Human-readable summary of a normalize_movie() call, e.g.
    "(pixel-mode, pixel-median)" or "([], all-median)" -- used as the
    pipeline-breadcrumb detail for a committed normalization step, since
    "Normalize" alone doesn't say which baseline/scope was actually used."""

    def _describe(enabled: bool, baseline: str, pixel_wise: bool) -> str:
        if not enabled:
            return "[]"
        return f"{'pixel' if pixel_wise else 'all'}-{baseline}"

    return f"({_describe(center, center_baseline, pixel_center)}, {_describe(normalize, norm_baseline, pixel_norm)})"


def summary_stats(movie: np.ndarray) -> dict[str, float]:
    """Basic distribution summary -- a quick sanity check that a
    centering/normalization transform did something reasonable (values
    aren't blowing up or collapsing to zero). ``std`` is accumulated a
    slab at a time: ndarray.std() first builds a whole-movie
    ``movie - mean`` temporary (float64 for a float64 movie)."""
    movie = np.asarray(movie)
    mean = movie.mean(dtype=np.float64)
    sq_dev = 0.0
    for sl in iter_axis_slices(movie.shape, 0):
        dev = np.subtract(movie[sl], mean, dtype=np.float64)
        sq_dev += float(np.vdot(dev, dev))
    return {
        "min": float(movie.min()),
        "max": float(movie.max()),
        "mean": float(mean),
        "std": float(np.sqrt(sq_dev / movie.size)),
    }


def pixel_value_histogram(trace: np.ndarray, n_bins: int = 20) -> dict:
    """Binned histogram of one pixel's value distribution over time,
    plus its mean/median/mode."""
    trace = np.asarray(trace, dtype=float)
    counts, edges = np.histogram(trace, bins=n_bins)
    return {
        "edges": edges,
        "counts": counts,
        "mean": float(trace.mean()),
        "median": float(np.median(trace)),
        "mode": float(_half_sample_mode_1d(trace)),
    }
