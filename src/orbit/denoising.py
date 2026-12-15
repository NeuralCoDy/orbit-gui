"""Denoising for a (H, W, T) movie.

Wavelet shrinkage is ported from pyGraFT's graft/preprocessing.py
(denoise_wavelet_time, denoise_wavelet_space). It gives the same
VisuShrink ("universal" threshold) and BayesShrink denoisers through
PyWavelets, with each pywt call batched over many pixel traces or frames
instead of a Python loop. Gaussian and median filtering are single
vectorized scipy.ndimage calls.

The assessment metrics (residual_energy_fraction and
residual_autocorrelation_failures) live here next to the denoisers,
because this project builds the assessment into each stage instead of
leaving it to a separate quality-check pass.
"""

from __future__ import annotations

import numpy as np
import pywt
from scipy.ndimage import gaussian_filter, median_filter

from ._blocks import iter_axis_slices
from .ljung_box import ljung_box_test_movie
from .normalization import robust_std

# pywt.wavedec/waverec's coefficient lists use much more memory per byte of
# input than a plain reduction, so iter_axis_slices' 64 MiB default (sized
# for a reduction) let one block's coefficients roughly double peak memory
# on top of the movie. Measured on a 250x250x300 movie: 64 MiB blocks (3 of
# them) peaked at +325 MB over baseline, and 4 MiB blocks (36 of them)
# peaked at +27 MB, with no measurable change in run time.
_WAVELET_BLOCK_BYTES = 4 * 1024 * 1024


def _soft_threshold(x: np.ndarray, thresh: np.ndarray | float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - thresh, 0.0)


def _threshold_subband(detail: np.ndarray, sigma_noise: np.ndarray, method: str, axis) -> np.ndarray:
    """Soft-thresholds one wavelet subband. ``sigma_noise`` holds one noise
    estimate per pixel trace or per frame and is already shaped (via
    keepdims) to broadcast against ``detail``. ``axis`` is the subband's
    coefficient axis or axes (-1 for 1D, (-2, -1) for 2D), the same axes
    ``sigma_noise`` was reduced over. ``method`` is "bayes" (BayesShrink)
    or "universal" (VisuShrink)."""
    if method == "bayes":
        sigma_w = np.std(detail, axis=axis, keepdims=True)
        sigma_x = np.sqrt(np.maximum(sigma_w**2 - sigma_noise**2, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            safe_sigma_x = np.where(sigma_x > 0, sigma_x, 1.0)
            thresh = np.where(
                sigma_x > 0, sigma_noise**2 / safe_sigma_x, np.abs(detail).max(axis=axis, keepdims=True)
            )
    elif method == "universal":
        n = np.prod([detail.shape[a] for a in np.atleast_1d(axis)])
        thresh = sigma_noise * np.sqrt(2.0 * np.log(max(n, 2)))
    else:
        raise ValueError(f"Unknown wavelet threshold method: {method!r}")
    return _soft_threshold(detail, thresh)


def _denoise_wavelet_batch(flat: np.ndarray, wavelet: str, level: int, method: str) -> np.ndarray:
    """Denoises every row of ``flat`` (n_signals, T) independently along
    the last axis, one block of rows at a time (see orbit._blocks).

    pywt.wavedec/waverec need room for several near-full-size copies of
    their input. Denoising all H*W pixel rows of a real movie in one call
    roughly doubled peak memory on top of the movie and was the largest
    contributor to a GUI pipeline's peak memory (about 490 MB on a
    250x250x300 test movie, more than every other stage combined). Splitting
    the rows into blocks gives exactly the same result, because each row is
    decomposed independently."""
    n_frames = flat.shape[-1]
    max_level = pywt.dwt_max_level(n_frames, pywt.Wavelet(wavelet).dec_len)
    lvl = min(level, max_level)
    if lvl < 1:
        return flat.copy()
    out = np.empty_like(flat)
    for sl in iter_axis_slices(flat.shape, axis=0, target_bytes=_WAVELET_BLOCK_BYTES, itemsize=flat.itemsize):
        block = flat[sl]
        coeffs = pywt.wavedec(block, wavelet, level=lvl, axis=-1)
        sigma = robust_std(coeffs[-1], axis=-1, keepdims=True)
        new_coeffs = [coeffs[0]] + [_threshold_subband(d, sigma, method, axis=-1) for d in coeffs[1:]]
        denoised = pywt.waverec(new_coeffs, wavelet, axis=-1)
        out[sl] = denoised[..., :n_frames]
    return out


def _denoise_wavelet_2d_batch(cube: np.ndarray, wavelet: str, level: int, method: str) -> np.ndarray:
    """Denoises every frame of ``cube`` (T, H, W) independently with 2D
    wavelet shrinkage, one block of frames at a time (same reasoning as
    _denoise_wavelet_batch above)."""
    height, width = cube.shape[-2:]
    max_level = pywt.dwt_max_level(min(height, width), pywt.Wavelet(wavelet).dec_len)
    lvl = min(level, max_level)
    if lvl < 1:
        return cube.copy()
    out = np.empty_like(cube)
    for sl in iter_axis_slices(cube.shape, axis=0, target_bytes=_WAVELET_BLOCK_BYTES, itemsize=cube.itemsize):
        block = cube[sl]
        coeffs = pywt.wavedec2(block, wavelet, level=lvl, axes=(-2, -1))
        sigma = robust_std(coeffs[-1][2], axis=(-2, -1), keepdims=True)  # finest diagonal-detail subband
        new_coeffs = [coeffs[0]]
        for level_details in coeffs[1:]:
            new_coeffs.append(tuple(_threshold_subband(d, sigma, method, axis=(-2, -1)) for d in level_details))
        denoised = pywt.waverec2(new_coeffs, wavelet, axes=(-2, -1))
        out[sl] = denoised[..., :height, :width]
    return out


def denoise_wavelet_time(mov: np.ndarray, wavelet: str = "sym4", level: int = 4, method: str = "bayes") -> np.ndarray:
    """Denoises each pixel's time trace independently with wavelet
    shrinkage. ``mov`` is (H, W, T)."""
    orig_shape = mov.shape
    flat = np.asarray(mov, dtype=float).reshape(-1, orig_shape[-1])
    return _denoise_wavelet_batch(flat, wavelet, level, method).reshape(orig_shape)


def denoise_wavelet_space(mov: np.ndarray, wavelet: str = "sym4", level: int = 4, method: str = "bayes") -> np.ndarray:
    """Denoises each frame independently with 2D wavelet shrinkage.
    ``mov`` is (H, W, T)."""
    cube = np.moveaxis(np.asarray(mov, dtype=float), -1, 0)  # (H, W, T) -> (T, H, W)
    denoised = _denoise_wavelet_2d_batch(cube, wavelet, level, method)
    return np.moveaxis(denoised, 0, -1)


def denoise_gaussian(mov: np.ndarray, spatial_sigma: float = 0.0, temporal_sigma: float = 0.0) -> np.ndarray:
    """Gaussian-smooths a movie with separate spatial and temporal
    widths. A sigma of 0 skips smoothing along that axis, so
    spatial_sigma=0 is purely temporal smoothing and temporal_sigma=0 is
    purely spatial (per-frame) smoothing."""
    return gaussian_filter(mov, sigma=(spatial_sigma, spatial_sigma, temporal_sigma))


def denoise_median(mov: np.ndarray, space_window: int = 3, time_window: int = 1) -> np.ndarray:
    """Median filter over a window that is square in space
    (``space_window`` x ``space_window``) and ``time_window`` frames
    deep. ``mode="nearest"`` (edge values repeated) avoids the darkening
    at the borders that zero padding would cause."""
    return median_filter(mov, size=(space_window, space_window, time_window), mode="nearest")


def residual_energy_fraction(before: np.ndarray, after: np.ndarray) -> float:
    """Fraction of signal energy removed by a denoising step,
    ||before - after||^2 / ||before||^2. Higher means more of the original
    movie was treated as noise and subtracted. A value too high to be
    plausible for noise alone suggests real signal is being removed.

    Both sums are accumulated one block at a time along the first axis
    (see orbit._blocks), so a large volumetric movie never needs a
    whole-array float64 copy of ``before``, ``after`` or their difference.
    The running totals are float64."""
    before = np.asarray(before)
    after = np.asarray(after)
    resid_energy = 0.0
    ref_energy = 0.0
    for s in iter_axis_slices(before.shape, axis=0):
        b = before[s].astype(np.float64)
        a = after[s].astype(np.float64)
        resid_energy += float(np.sum((b - a) ** 2))
        ref_energy += float(np.sum(b**2))
    return resid_energy / ref_energy if ref_energy > 0 else 0.0


def residual_autocorrelation_failures(
    before: np.ndarray, after: np.ndarray, n_exclude: int = 0, residual: np.ndarray | None = None,
) -> tuple[int, int]:
    """Counts how many pixels' residual (``before - after``) fails the
    Ljung-Box whiteness test. Returns ``(n_failed, n_total)``.

    If denoising removed only noise, the residual should look like white
    noise everywhere. A pixel whose residual has significant
    autocorrelation suggests real signal was subtracted there.
    ``n_exclude`` defaults to 0 because, unlike a raw fluorescence trace, a
    residual should have no indicator decay left in it, so every lag is
    tested.

    Pass ``residual`` when the caller has already computed
    ``before - after`` (e.g. DenoisingTab's 2D display copy). Computing it
    a second time here held two full-size float64 copies at once and was
    the largest cost in a 2D GUI pipeline's peak memory (about 470 MB on a
    250x250x300 movie).

    When ``residual`` is not given, it is built and tested one block of
    rows at a time (see orbit._blocks). Each pixel's Ljung-Box statistic
    needs only that pixel's (T,) trace, so the blocked result is exact.
    The 3D volumetric assessment uses this path (its display residual is a
    separate depth-projected array, see _depth_projected_residual_3d)."""
    if residual is not None:
        passed, _alpha = ljung_box_test_movie(residual, n_exclude=n_exclude)
        return int((~passed).sum()), int(passed.size)

    n_failed = 0
    n_total = 0
    for s in iter_axis_slices(before.shape, axis=0):
        block_residual = before[s].astype(np.float64) - after[s].astype(np.float64)
        passed, _alpha = ljung_box_test_movie(block_residual, n_exclude=n_exclude)
        n_failed += int((~passed).sum())
        n_total += int(passed.size)
    return n_failed, n_total
