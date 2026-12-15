"""Ljung-Box whiteness test (a test for autocorrelation in a time series),
adapted for calcium imaging traces.

The smallest ``n_exclude`` lags (those nearest lag 0) are left out of the
test statistic. A real fluorescence trace has strong, expected
autocorrelation at small lags from the indicator's decay, which would make
every trace fail an ordinary whiteness test. Leaving those lags out tests
only for structure beyond that expected short-range correlation.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from . import _native


def default_max_lag(n_frames: int) -> int:
    """Standard rule of thumb for the largest lag to test (``10*log10(T)``,
    capped at ``T-1`` so every lag has at least one valid pair). Public
    because callers that choose their own ``n_exclude`` (for example
    denoising_tab.py's per-algorithm residual-whiteness check) need to keep
    it below this value."""
    return max(1, min(int(10 * np.log10(n_frames)), n_frames - 1))


def ljung_box_test_movie(movie: np.ndarray, n_exclude: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Ljung-Box test on every pixel's (T,) trace, vectorized across the
    whole (H, W, T) movie. Returns ``(passed, alpha)``, each (H, W).
    ``alpha[h, w]`` is that pixel's p-value, and ``passed[h, w]`` is True
    when ``alpha > 0.05`` (no significant autocorrelation beyond the
    excluded near-zero lags).

    The largest lag tested is set from the trace length (see
    default_max_lag). A pixel with a constant trace (zero variance) has no
    autocorrelation to test and always passes (alpha=1.0).

    Computing every pixel's Q statistic costs O(H*W*T*n_lags) and runs
    single-threaded in numpy, so the native (C++) kernel in _native/ is
    used when built (see _native/build_native.sh), with the numpy code
    below as the fallback. The chi-squared p-value step is cheap and stays
    in Python either way."""
    height, width, n_frames = movie.shape
    max_lag = default_max_lag(n_frames)
    if n_exclude >= max_lag:
        raise ValueError(f"n_exclude ({n_exclude}) leaves no lags to test (max_lag={max_lag})")

    if _native.NATIVE_AVAILABLE:
        q_stat = np.asarray(
            _native.ljung_box_q_statistic_native(np.asarray(movie, dtype=np.float64), n_exclude, max_lag)
        )
    else:
        centered = movie - movie.mean(axis=2, keepdims=True)
        denom = (centered**2).sum(axis=2)  # (H, W)

        q_stat = np.zeros((height, width))
        for lag in range(n_exclude + 1, max_lag + 1):
            cov = (centered[:, :, :-lag] * centered[:, :, lag:]).sum(axis=2)  # (H, W)
            rho = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)
            q_stat += rho**2 / (n_frames - lag)
        q_stat *= n_frames * (n_frames + 2)

    df = max_lag - n_exclude
    alpha = chi2.sf(q_stat, df)  # zero-variance pixels have q_stat=0 -> alpha=1.0, no special-casing needed
    passed = alpha > 0.05
    return passed, alpha


def ljung_box_test(trace: np.ndarray, n_exclude: int = 0) -> tuple[bool, float]:
    """Ljung-Box test on a single (T,) trace. Runs ljung_box_test_movie
    (see it for details) on the trace reshaped to a 1x1 movie, so both
    share one implementation."""
    trace = np.asarray(trace, dtype=np.float64)
    passed, alpha = ljung_box_test_movie(trace.reshape(1, 1, -1), n_exclude)
    return bool(passed[0, 0]), float(alpha[0, 0])
