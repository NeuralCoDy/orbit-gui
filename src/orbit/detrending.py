"""Photobleaching and intensity-drift correction. Divides the movie by a
slowly varying trend of its field-of-view (FOV) average intensity, so a
slow drift in overall brightness is not mistaken for real signal by later
stages (Normalization, Source Extraction). The correction divides instead
of subtracting because photobleaching scales brightness down over time
(fluorophores are used up) instead of shifting it by a constant.

Two methods build the trend. Both take the same (T,) FOV-average trace,
return a (T,) trend, and the movie is then divided by trend / mean(trend)
in the same way:

- running_percentile_trend: a trailing (causal) running percentile.
  trend[t] depends only on frames up to and including t, as in a causal
  rolling-baseline filter (e.g. Suite2p's rolling-percentile baseline).
  It is nonparametric and local, so it follows whatever shape the drift
  has, but it needs a window size and gives no single decay rate.

- exponential_trend: one exponential a*exp(-t/b) fit to the whole trace
  at once (every frame's fit uses every other frame), by
  fit_exponential_trend's robust asymmetric-Huber fit (see its
  docstring). It assumes the standard photobleaching shape instead of
  following arbitrary drift. In exchange it gives two interpretable
  numbers (initial brightness a and decay time constant b) instead of a
  window size, and no edge effects from a moving window.

fov_average_trace, detrend_movie and detrend_movie_exponential are the
(H, W, T) 2D versions. The *_3d functions are the (T, L, W, D) volumetric
versions (averaging over three spatial axes per volume instead of two per
frame). The trend functions take a 1D trace and return a 1D trend, so
both versions share them.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .cnmf_deconvolution import estimate_noise_std


def fov_average_trace(movie: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """(T,) mean pixel intensity per frame across the field of view,
    divided by the first frame's mean (unless that mean is 0). The trace
    then starts at 1.0 and is in units of "fraction of initial
    brightness", which is comparable across movies with very different
    intensities. This is only for display: dividing the trace by a
    positive constant changes neither running_percentile_trend's shape
    nor detrend_movie's correction ``scale = trend / trend.mean()``, since
    a percentile and a mean both scale with the trace and the constant
    cancels in the ratio (see test_detrend_movie_correction_is_unaffected_
    by_the_trace_s_own_normalization).

    ``mask`` (H, W) bool (e.g. from a committed Mask stage) restricts the
    average to True pixels, so empty background does not dilute an
    intensity change that happens only in the imaged tissue. None (the
    default) averages every pixel."""
    movie = np.asarray(movie, dtype=np.float64)
    trace = movie.mean(axis=(0, 1)) if mask is None else movie[mask].mean(axis=0)
    baseline = trace[0]
    return trace / baseline if baseline != 0 else trace


def fov_average_trace_3d(movie: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """(T,) mean voxel intensity per volume, the (T, L, W, D) version of
    fov_average_trace. ``mask`` is (L, W, D). The division by the first
    value and the mask work as in fov_average_trace."""
    movie = np.asarray(movie, dtype=np.float64)
    trace = movie.mean(axis=(1, 2, 3)) if mask is None else movie[:, mask].mean(axis=1)
    baseline = trace[0]
    return trace / baseline if baseline != 0 else trace


def running_percentile_trend(trace: np.ndarray, percentile: float, window: int) -> np.ndarray:
    """Trailing-window percentile trend of a 1D trace: trend[t] is the
    ``percentile``-th percentile of trace[max(0, t-window+1) : t+1].
    Where a full window is available (t >= window-1) this is one
    vectorized call on a sliding-window view. Only the first window-1
    frames, where the window is still growing, are computed in a Python
    loop, since their windows have different lengths."""
    trace = np.asarray(trace, dtype=np.float64)
    n = len(trace)
    window = int(np.clip(window, 1, max(n, 1)))
    trend = np.empty(n)

    for t in range(min(window - 1, n)):
        trend[t] = np.percentile(trace[: t + 1], percentile)

    if n >= window:
        windows = np.lib.stride_tricks.sliding_window_view(trace, window)  # (n-window+1, window)
        trend[window - 1 :] = np.percentile(windows, percentile, axis=-1)

    return trend


def _asymmetric_huber(r: np.ndarray, delta_pos: float, delta_neg: float) -> np.ndarray:
    """Elementwise asymmetric Huber loss of residual ``r``. The standard
    Huber loss is quadratic for small residuals and linear beyond a
    threshold. Here each side of zero has its own threshold: ``delta_pos``
    where ``r > 0`` (the trace is above the fit, e.g. a calcium transient)
    and ``delta_neg`` where ``r < 0`` (the fit is above the trace).

    The ordinary Huber derivative is H'(r) = clip(r, -delta, delta), and
    this extends directly to separate thresholds per side:

        clipped = clip(r, -delta_neg, delta_pos)
        J(r)  = 0.5*clipped**2 + clipped*(r - clipped)
        J'(r) = clipped

    The ``clipped*(r - clipped)`` term is zero in the quadratic region
    (where clipped == r) and is the usual linear Huber term beyond it (see
    _asymmetric_huber_grad for the derivative).

    A small delta_pos means a large positive residual (a transient) adds
    loss only at the shallow slope delta_pos, so it barely pulls the fit
    up. A large delta_neg means negative residuals are penalized
    quadratically over a wider range, up to the steeper slope delta_neg.
    So the fit is pulled down more strongly than up and follows the
    trace's lower envelope instead of its mean (see fit_exponential_trend
    for why)."""
    clipped = np.clip(r, -delta_neg, delta_pos)
    return 0.5 * clipped**2 + clipped * (r - clipped)


def _asymmetric_huber_grad(r: np.ndarray, delta_pos: float, delta_neg: float) -> np.ndarray:
    """d/dr of _asymmetric_huber, which is clip(r, -delta_neg, delta_pos)
    (see that function's docstring)."""
    return np.clip(r, -delta_neg, delta_pos)


def _initial_exponential_guess(trace: np.ndarray, t: np.ndarray, noise_std: float) -> tuple[float, float]:
    """Ordinary least-squares fit of log(trace) ~ log(a) - t/b, used as
    the starting point for fit_exponential_trend's robust nonlinear fit.
    It is fast and closed-form. Positive transients bias it, but the
    asymmetric-Huber fit that follows corrects for that.

    Only frames where ``trace`` is above the noise floor (more than 3
    noise standard deviations) are used. When a fast decay (b much
    shorter than the recording) puts the trace in the noise for most of
    the recording, a fit over the whole trace is dominated by that long
    tail of near-zero, clipped values, which says nothing about the decay.
    The starting point is then so far off that the later fit gets stuck
    too: an 8000-frame trace with true b=150 gave a starting b in the
    millions without this restriction. If fewer than 2 frames clear the
    floor (e.g. a trace that is already almost fully decayed or very
    noisy), the whole trace is used. If the fitted slope is not negative
    (e.g. no photobleaching, or mostly upward transients), b falls back to
    the length of the trace in frames, since b must stay positive."""
    floor = max(3.0 * noise_std, max(trace.max(), 1.0) * 1e-6)
    informative = trace > floor
    if informative.sum() < 2:
        informative = np.ones_like(trace, dtype=bool)
    log_trace = np.log(np.clip(trace[informative], floor, None))
    design = np.stack([np.ones(informative.sum()), t[informative]], axis=1)
    (log_a0, slope), *_ = np.linalg.lstsq(design, log_trace, rcond=None)
    a0 = max(np.exp(log_a0), floor)
    b0 = -1.0 / slope if slope < 0 else max(t[-1], 1.0)
    return float(a0), float(b0)


def fit_exponential_trend(
    trace: np.ndarray, delta_pos_sigma: float = 1.0, delta_neg_sigma: float = 3.0, max_iter: int = 200,
) -> tuple[float, float]:
    """Fits ``a, b`` (both positive) that minimize
    ``sum_t J(trace[t] - a*exp(-t/b))``, where ``J`` is the asymmetric
    Huber loss above. The fitted exponential follows the trace's lower
    envelope instead of its mean, so real activity (positive transients
    on top of the photobleaching decay) does not pull the fit up as it
    would in ordinary least squares.

    ``delta_pos_sigma`` and ``delta_neg_sigma`` are the Huber thresholds
    as multiples of the trace's estimated noise standard deviation
    (orbit.cnmf_deconvolution.estimate_noise_std, a high-frequency Welch
    PSD estimate), instead of raw intensity values. This keeps the
    defaults meaningful whatever the movie's brightness or normalization.
    With the defaults (delta_pos_sigma=1, delta_neg_sigma=3), the loss is
    quadratic for residuals from 3 noise standard deviations below the
    fit to 1 above it. Beyond that, a point above the fit (e.g. a
    transient) pulls the fit up with a force of at most 1 noise standard
    deviation, while a point below the fit pulls it down with a force of
    up to 3 (see _asymmetric_huber).

    ``a`` and ``b`` are optimized as ``log_a`` and ``log_b``, which are
    unconstrained, so ``a > 0`` and ``b > 0`` hold exactly without a
    constrained optimizer. Uses scipy.optimize.minimize (L-BFGS-B) with an
    analytic gradient (see _exponential_trend_objective_and_grad). The
    loss's curvature changes abruptly at the thresholds, which makes
    finite-difference gradients less reliable there, and the analytic
    gradient is cheap.

    Returns ``(a, b)``. ``b`` is in frames (the number of frames for the
    fit to decay by a factor of 1/e), not physical time."""
    trace = np.asarray(trace, dtype=np.float64)
    n = len(trace)
    t = np.arange(n, dtype=np.float64)

    noise_std = estimate_noise_std(trace) or (trace.std() or 1.0)  # fall back if an estimate is exactly 0
    delta_pos = delta_pos_sigma * noise_std
    delta_neg = delta_neg_sigma * noise_std

    a0, b0 = _initial_exponential_guess(trace, t, noise_std)
    x0 = np.array([np.log(a0), np.log(b0)])

    result = minimize(
        _exponential_trend_objective_and_grad, x0, args=(t, trace, delta_pos, delta_neg),
        jac=True, method="L-BFGS-B", options={"maxiter": max_iter},
    )
    log_a, log_b = result.x
    return float(np.exp(log_a)), float(np.exp(log_b))


def _exponential_trend_objective_and_grad(
    log_params: np.ndarray, t: np.ndarray, trace: np.ndarray, delta_pos: float, delta_neg: float,
) -> tuple[float, np.ndarray]:
    """(loss, gradient with respect to (log_a, log_b)) for
    fit_exponential_trend. Both are returned together
    (scipy.optimize.minimize's ``jac=True`` convention) because they use
    the same model and residual."""
    log_a, log_b = log_params
    a, b = np.exp(log_a), np.exp(log_b)
    model = a * np.exp(-t / b)
    r = trace - model

    loss = _asymmetric_huber(r, delta_pos, delta_neg).sum()

    d_loss_d_r = _asymmetric_huber_grad(r, delta_pos, delta_neg)
    # d(model)/da = exp(-t/b) = model/a ; d(model)/db = model * t / b**2
    # r = trace - model, so d(r)/d(.) = -d(model)/d(.)
    d_loss_d_a = np.sum(d_loss_d_r * -(model / a))
    d_loss_d_b = np.sum(d_loss_d_r * -(model * t / b**2))
    # chain rule to log-space: da/d(log_a) = a, db/d(log_b) = b
    grad = np.array([d_loss_d_a * a, d_loss_d_b * b])
    return loss, grad


def exponential_trend(
    trace: np.ndarray, delta_pos_sigma: float = 1.0, delta_neg_sigma: float = 3.0, max_iter: int = 200,
) -> np.ndarray:
    """fit_exponential_trend evaluated as a (T,) trend array. The
    exponential counterpart of running_percentile_trend, with the same
    (T,) trace input and (T,) trend output."""
    trace = np.asarray(trace, dtype=np.float64)
    a, b = fit_exponential_trend(trace, delta_pos_sigma, delta_neg_sigma, max_iter)
    t = np.arange(len(trace), dtype=np.float64)
    return a * np.exp(-t / b)


def detrend_movie(
    movie: np.ndarray, percentile: float = 8.0, window: int = 200, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full pipeline: fov_average_trace, then running_percentile_trend,
    then divide every pixel's trace by trend / mean(trend). Dividing by
    the trend over its mean removes only the slow drift and keeps the
    movie's average brightness. Returns (corrected movie, fov trace,
    trend). The GUI plots the trace and trend. ``mask`` (H, W) bool
    restricts fov_average_trace to True pixels (see its docstring)."""
    trace = fov_average_trace(movie, mask)
    trend = running_percentile_trend(trace, percentile, window)
    scale = trend / trend.mean()
    corrected = movie / scale[None, None, :]
    return corrected, trace, trend


def detrend_movie_3d(
    movie: np.ndarray, percentile: float = 8.0, window: int = 200, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Volumetric (T, L, W, D) version of detrend_movie. ``mask`` is
    (L, W, D). See fov_average_trace_3d for the per-volume average."""
    trace = fov_average_trace_3d(movie, mask)
    trend = running_percentile_trend(trace, percentile, window)
    scale = trend / trend.mean()
    corrected = movie / scale[:, None, None, None]
    return corrected, trace, trend


def detrend_movie_exponential(
    movie: np.ndarray, delta_pos_sigma: float = 1.0, delta_neg_sigma: float = 3.0, max_iter: int = 200,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Exponential version of detrend_movie: fov_average_trace, then
    fit_exponential_trend, then divide every pixel's trace by
    trend / mean(trend) (the same correction as detrend_movie). Returns
    (corrected movie, fov trace, trend, a, b). The fitted initial
    brightness a and decay time constant b (in frames) are returned only
    for reporting (e.g. a GUI label with the decay rate). ``mask`` (H, W)
    bool restricts fov_average_trace to True pixels (see its
    docstring)."""
    trace = fov_average_trace(movie, mask)
    a, b = fit_exponential_trend(trace, delta_pos_sigma, delta_neg_sigma, max_iter)
    t = np.arange(len(trace), dtype=np.float64)
    trend = a * np.exp(-t / b)
    scale = trend / trend.mean()
    corrected = movie / scale[None, None, :]
    return corrected, trace, trend, a, b


def detrend_movie_3d_exponential(
    movie: np.ndarray, delta_pos_sigma: float = 1.0, delta_neg_sigma: float = 3.0, max_iter: int = 200,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Volumetric (T, L, W, D) version of detrend_movie_exponential.
    ``mask`` is (L, W, D). See fov_average_trace_3d for the per-volume
    average."""
    trace = fov_average_trace_3d(movie, mask)
    a, b = fit_exponential_trend(trace, delta_pos_sigma, delta_neg_sigma, max_iter)
    t = np.arange(len(trace), dtype=np.float64)
    trend = a * np.exp(-t / b)
    scale = trend / trend.mean()
    corrected = movie / scale[:, None, None, None]
    return corrected, trace, trend, a, b
