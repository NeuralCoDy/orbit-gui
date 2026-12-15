"""CNMF-E initialization (Zhou et al. 2018). Seeds components at peaks of
the correlation image times the peak-to-noise ratio (PNR) image, instead of
plain CNMF's greedy_roi_init loop (pick the highest-energy pixel, subtract,
repeat). One-photon and microendoscopic recordings have strong, spatially
varying background fluorescence that hides intensity peaks. A real cell
still stands out as both locally correlated (its footprint's pixels vary
together) and high-PNR (a calcium transient's peak is many noise standard
deviations above its baseline). This follows CNMF-E's own initialization,
which also picks all qualifying, well-separated peaks up front instead of
subtracting one at a time.

Reuses cnmf_init.gaussian_blur_movie and finetune_component,
_masks.disk_mask, projections.local_correlation_projection and
_peak_picking.select_separated_pixels (the same peak picker as
roi_extraction_corr.find_seed_candidates). Only the PNR projection and the
corr*PNR scoring and thresholds are new.
"""

from __future__ import annotations

import numpy as np

from ._blocks import chunked_median, iter_axis_slices
from ._masks import disk_mask
from ._peak_picking import select_separated_pixels
from .cnmf_deconvolution import _fast_welch_psd
from .cnmf_init import finetune_component, gaussian_blur_movie
from .projections import local_correlation_projection

# _fast_welch_psd's segment and FFT buffers use several times a block's raw
# size, so a smaller budget than iter_axis_slices' 64 MiB default keeps that
# overhead small (same reasoning as denoising._WAVELET_BLOCK_BYTES).
_NOISE_BLOCK_BYTES = 8 * 1024 * 1024


def noise_std_projection(movie: np.ndarray, freq_range: tuple[float, float] = (0.25, 0.5)) -> np.ndarray:
    """Per-pixel noise standard deviation from high frequencies, with the
    same Welch PSD formula as cnmf_deconvolution.estimate_noise_std (the
    results match). Processes pixels in blocks (see orbit._blocks) instead
    of converting the whole movie to float64 at once. Each pixel's PSD is
    independent, so blocking changes only memory use."""
    height, width, n_frames = movie.shape
    flat = np.ascontiguousarray(movie).reshape(-1, n_frames)  # a view if already contiguous; no dtype cast yet
    nperseg = min(n_frames, 256)

    freqs = np.fft.rfftfreq(nperseg)  # depends only on nperseg, not the data
    band = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
    if not band.any():
        band = freqs >= freq_range[0]

    noise = np.empty(flat.shape[0], dtype=np.float64)
    for sl in iter_axis_slices(flat.shape, axis=0, target_bytes=_NOISE_BLOCK_BYTES):
        _, psd = _fast_welch_psd(flat[sl], nperseg=nperseg)  # casts only this block to float64
        noise[sl] = np.sqrt(np.exp(np.mean(np.log(psd[:, band] / 2 + 1e-10), axis=1)))
    return noise.reshape(height, width)


def peak_to_noise_ratio_projection(movie: np.ndarray) -> np.ndarray:
    """CNMF-E's PNR image: (max - median) / noise_std per pixel, with the
    max and median taken over time. A real calcium transient's peak is
    many noise standard deviations above its resting baseline, unlike a
    pixel with only noise or slow drift."""
    peak = movie.max(axis=2) - chunked_median(movie, axis=2)
    noise = noise_std_projection(movie)
    return peak / np.maximum(noise, 1e-6)


def cnmf_e_seed_candidates(
    movie: np.ndarray, gauss_sigma: float, min_corr: float, min_pnr: float, n_components: int,
    min_separation_frac: float = 0.05, blurred_movie: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Picks up to ``n_components`` seed pixels at peaks of the corr image
    times the PNR image (both computed on the blurred movie). Seeds are at
    least ``min_separation_frac`` times the field of view's longer side
    apart. As in roi_extraction_corr.find_seed_candidates, candidates are
    first picked by select_separated_pixels and then filtered to those
    with corr >= ``min_corr`` and PNR >= ``min_pnr``, so fewer than
    ``n_components`` may be returned.

    ``blurred_movie``, if given, is used instead of blurring ``movie``
    again. cnmf_e_init passes in the blurred copy it already made for
    finetune_component, since blurring the whole movie took about 19% of
    a whole-FOV CNMF-E run. None (the default) blurs ``movie`` here, for
    standalone or test use."""
    blurred = blurred_movie if blurred_movie is not None else gaussian_blur_movie(movie, gauss_sigma)
    corr_map = local_correlation_projection(blurred)
    pnr_map = peak_to_noise_ratio_projection(blurred)
    score = corr_map * pnr_map

    min_dist = min_separation_frac * max(score.shape)
    candidates = select_separated_pixels(score, n_components, min_dist, descending=True)
    return [(r, c) for r, c in candidates if corr_map[r, c] >= min_corr and pnr_map[r, c] >= min_pnr]


def cnmf_e_init(
    movie: np.ndarray, n_components: int, gauss_sigma: float = 2.0, init_radius: float = 5.0,
    min_corr: float = 0.8, min_pnr: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Seeds up to ``n_components`` footprints at corr*PNR peaks (see
    cnmf_e_seed_candidates) and refines each in a disk of radius
    ``init_radius`` with finetune_component, as greedy_roi_init does. Only
    the seed selection differs. Returns (footprints (K, H, W), traces
    (K, T)). K is less than n_components if fewer pixels qualify."""
    height, width, n_frames = movie.shape
    blurred = gaussian_blur_movie(movie, gauss_sigma)
    # cnmf_e_seed_candidates' default min_separation_frac (0.05) comes from
    # roi_extraction_corr.find_seed_candidates, where a user reviews each
    # seed and simply discards a duplicate on the same cell. For this fully
    # automatic pipeline it is too small compared with a cell. Unlike
    # greedy_roi_init, seeds here are not picked one at a time with
    # subtraction in between, so one strong cell's broad corr*PNR peak can
    # take every requested seed before a second cell is reached. Setting
    # the separation from init_radius (the expected cell size) keeps seeds
    # on distinct cells whatever the image size.
    min_separation_frac = (1.5 * init_radius) / max(height, width)
    seeds = cnmf_e_seed_candidates(
        movie, gauss_sigma, min_corr, min_pnr, n_components, min_separation_frac, blurred_movie=blurred,
    )

    if not seeds:
        return np.zeros((0, height, width)), np.zeros((0, n_frames))

    footprints, traces = [], []
    for seed in seeds:
        mask = disk_mask(height, width, seed, init_radius)
        footprint, trace = finetune_component(blurred, mask)
        footprints.append(footprint)
        traces.append(trace)

    return np.stack(footprints), np.stack(traces)
