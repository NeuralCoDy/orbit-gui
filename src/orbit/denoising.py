"""Denoising for a (H, W, T) movie: wavelet shrinkage (ported from
pyGraFT's graft/preprocessing.py denoise_wavelet_time/denoise_wavelet_space
-- functionally equivalent VisuShrink/BayesShrink denoisers via
PyWavelets, batched over every pixel-trace or every frame in one pywt
call rather than looping in Python), plus Gaussian and median filtering
via scipy.ndimage (each a single vectorized call, no Python-level loop
over pixels/frames either).

residual_energy_fraction is the "residual energy" assessment metric --
baked in here rather than left to a separate QC pass, per this project's
whole premise.
"""

from __future__ import annotations

import numpy as np
import pywt
from scipy.ndimage import gaussian_filter, median_filter

from ._blocks import iter_axis_slices
from .ljung_box import ljung_box_test_movie
from .normalization import robust_std

# pywt.wavedec/waverec's coefficient-list representation costs much more
# per byte of input than a plain reduction does, so iter_axis_slices'
# own 64 MiB default (sized for a reduction) still let one block's
# coefficients roughly double peak memory on top of the movie itself.
# Measured on a 250x250x300 movie: 64 MiB blocks (3 of them) peaked at
# +325MB over baseline; 4 MiB blocks (36 of them) peaked at +27MB, for
# no measurable wall-clock cost (each block is still a single vectorized
# pywt call, just over fewer rows/frames).
_WAVELET_BLOCK_BYTES = 4 * 1024 * 1024


def _soft_threshold(x: np.ndarray, thresh: np.ndarray | float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - thresh, 0.0)


def _threshold_subband(detail: np.ndarray, sigma_noise: np.ndarray, method: str, axis) -> np.ndarray:
    """Soft-thresholds one wavelet subband. ``sigma_noise`` is already
    shaped to broadcast against ``detail`` via keepdims (one noise
    estimate per pixel-trace or per-frame, batched along a leading
    axis). ``axis`` is the subband's own spatial axis/axes (-1 for 1D,
    (-2, -1) for 2D), matching what ``sigma_noise`` was reduced over."""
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
    """Denoise every row of ``flat`` (n_signals, T) independently along
    the last axis, one block of rows at a time (see orbit._blocks) rather
    than in a single pywt call over every row at once. pywt.wavedec/
    waverec's coefficient-list representation needs room for several
    near-full-size copies of whatever's handed to it, so denoising all
    H*W pixel rows of a real movie in one call roughly doubled peak
    memory on top of the movie itself -- confirmed as the single largest
    contributor to a GUI pipeline's peak memory (this one stage added
    ~490MB on a 250x250x300 test movie, far more than every other
    pipeline stage combined). Blocking the row axis is exact, not an
    approximation: each row's wavelet decomposition was already fully
    independent of every other row, batched together only because pywt
    accepts a batch axis."""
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
    """Denoise every frame of ``cube`` (T, H, W) independently (2D
    wavelet shrinkage), one block of frames at a time -- same reasoning
    and same per-sample independence as _denoise_wavelet_batch above,
    just batched over frames instead of pixel rows."""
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
    """Denoise each pixel's time-trace independently via wavelet
    shrinkage. ``mov`` is (H, W, T)."""
    orig_shape = mov.shape
    flat = np.asarray(mov, dtype=float).reshape(-1, orig_shape[-1])
    return _denoise_wavelet_batch(flat, wavelet, level, method).reshape(orig_shape)


def denoise_wavelet_space(mov: np.ndarray, wavelet: str = "sym4", level: int = 4, method: str = "bayes") -> np.ndarray:
    """Denoise each frame independently (2D) via wavelet shrinkage.
    ``mov`` is (H, W, T)."""
    cube = np.moveaxis(np.asarray(mov, dtype=float), -1, 0)  # (H, W, T) -> (T, H, W)
    denoised = _denoise_wavelet_2d_batch(cube, wavelet, level, method)
    return np.moveaxis(denoised, 0, -1)


def denoise_gaussian(mov: np.ndarray, spatial_sigma: float = 0.0, temporal_sigma: float = 0.0) -> np.ndarray:
    """Gaussian-smooth a movie with independent spatial and temporal
    widths. A sigma of 0 skips smoothing along that axis entirely, so
    spatial_sigma=0 is purely temporal smoothing and temporal_sigma=0 is
    purely spatial (per-frame) smoothing."""
    return gaussian_filter(mov, sigma=(spatial_sigma, spatial_sigma, temporal_sigma))


def denoise_median(mov: np.ndarray, space_window: int = 3, time_window: int = 1) -> np.ndarray:
    """Median filter over a window that's square in space
    (``space_window`` x ``space_window``) and ``time_window`` frames
    deep. ``mode="nearest"`` (edge-replicated) avoids the boundary
    darkening a zero-padded median filter would introduce."""
    return median_filter(mov, size=(space_window, space_window, time_window), mode="nearest")


def residual_energy_fraction(before: np.ndarray, after: np.ndarray) -> float:
    """Fraction of signal energy removed by a denoising step:
    ||before - after||^2 / ||before||^2. Higher means more of the
    original signal was treated as noise and subtracted -- a value so
    high it looks implausible for genuine noise is a sign real signal is
    being removed, not just noise.

    Both sums are accumulated block-wise along the first axis (see
    orbit._blocks): a large (volumetric) movie never holds a whole-array
    float64 copy of ``before``, ``after``, or their difference at once,
    only one block, though the running totals stay full-width float64."""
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
    Ljung-Box whiteness test. If denoising removed only noise, the
    residual should look like white noise everywhere; a pixel whose
    residual instead shows significant autocorrelation is evidence that
    real signal -- not just noise -- was subtracted out there.
    ``n_exclude=0`` by default: unlike a raw fluorescence trace, a clean
    residual has no indicator-decay kinetics left to explain away, so
    every lag is fair game. Returns ``(n_failed, n_total)``.

    Pass ``residual`` when the caller already computed ``before - after``
    for its own purposes (e.g. DenoisingTab's 2D display copy) -- this
    used to recompute it independently every time, so a single Apply call
    on a real-size movie momentarily held two full-size float64 copies of
    the same array at once. Confirmed as the dominant cost in a 2D GUI
    pipeline's peak memory: on a 250x250x300 movie, adding this one stage
    raised peak RSS by ~470MB, far more than every other stage combined.

    When ``residual`` is NOT given, it's built and tested one row-block
    (see orbit._blocks) at a time rather than as a single whole-movie
    float64 array: every pixel's Ljung-Box statistic only needs that
    pixel's own (T,) trace (ljung_box_test_movie's per-row independence --
    same reasoning as the wavelet batch functions above), so blocking is
    exact, not an approximation. This is the path the 3D volumetric
    assessment uses (its depth-projected display residual is a different,
    already-blocked array -- see _depth_projected_residual_3d -- so
    nothing else needs this function's own residual kept around)."""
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
