"""CNMF-E source extraction (Zhou et al. 2018) for one-photon (1P) and
microendoscopic data. It uses the same alternating spatial/temporal update
loop as cnmf.py's plain CNMF, with two changes for the strong, spatially
varying background fluorescence of 1P recordings:
1) initialization seeds at peaks of the correlation image times the
   peak-to-noise ratio (PNR) image, instead of intensity peaks
   (cnmf_e_init.py), and
2) a per-pixel "ring model" background (cnmf_e_background.py) is fit once
   and subtracted from the movie in every iteration, in addition to plain
   CNMF's global low-rank background.

cnmf.py's update_spatial_components, update_temporal_components,
merge_overlapping_components, CNMFResult and _finalize_result are reused
unchanged. The update functions do not depend on whether the background
was already subtracted from the movie, so the ring-corrected movie can
replace the raw movie. patch_cnmf_e_source_extraction below also reuses
cnmf.py's _run_patches_and_merge, with _run_patch_e as the per-patch
function instead of _run_patch.
"""

from __future__ import annotations

import warnings

import numpy as np

from ._masks import threshold_footprint
from .cnmf import (
    _DEFAULT_MAX_WORKERS,
    CNMFResult,
    _finalize_result,
    merge_overlapping_components,
    _run_patches_and_merge,
    update_spatial_components,
    update_temporal_components,
)
from .cnmf_deconvolution import estimate_ar1_coefficient, estimate_noise_std
from .cnmf_e_background import fit_ring_model, predict_ring_model_background
from .cnmf_e_init import cnmf_e_init
from .cnmf_init import estimate_background


def cnmf_e_source_extraction(
    movie: np.ndarray,
    n_components: int = 20,
    gauss_sigma: float = 2.0,
    init_radius: float = 5.0,
    min_corr: float = 0.8,
    min_pnr: float = 8.0,
    search_radius: float = 10.0,
    ring_inner_radius: float = 20.0,
    ring_outer_radius: float = 25.0,
    ring_downsample: int = 4,
    ring_max_fit_frames: int = 500,
    n_background_components: int = 1,
    merge_thresh: float = 0.8,
    n_iterations: int = 2,
) -> CNMFResult:
    """Full pipeline: corr*PNR init, fit the ring background once, then
    ``n_iterations`` rounds of [spatial update -> footprint threshold ->
    temporal update (with OASIS) -> merge -> subtract the updated
    ring-background prediction], then final masks. The merge and the
    background refresh are skipped in the last round. Returns an empty
    result if no seed passes ``min_corr`` and ``min_pnr``. See
    patch_cnmf_e_source_extraction for a version that first splits a
    large field of view into patches."""
    footprints, traces = cnmf_e_init(movie, n_components, gauss_sigma, init_radius, min_corr, min_pnr)
    height, width, _n_frames = movie.shape
    n_found = len(footprints)
    if n_found == 0:
        return CNMFResult(masks=[], traces=[], spike_traces=[])

    recon = (footprints.reshape(n_found, -1).T @ traces).reshape(height, width, -1)
    residual = movie - recon
    neuron_mask = footprints.sum(axis=0) > 0

    # The expensive step, so it is fit only once. The original CNMF-E
    # also refits the ring weights rarely and reapplies them to the
    # current residual each iteration (predict_ring_model_background).
    ring_model = fit_ring_model(
        residual, neuron_mask, ring_inner_radius, ring_outer_radius, ring_downsample, ring_max_fit_frames
    )
    ring_background = predict_ring_model_background(residual, ring_model)
    ring_corrected = movie - ring_background

    # A low-rank background term (rank n_background_components, default
    # 1) fit to the ring-corrected residual captures slow drift that the
    # ring model misses. It is the same call cnmf_source_extraction makes,
    # on the ring-corrected residual instead of the raw one. The two
    # background models are used together.
    background_spatial, background_temporal = estimate_background(
        np.clip(ring_corrected - recon, 0, None), n_background_components
    )

    g_list = [estimate_ar1_coefficient(t) for t in traces]
    noise_stds = [estimate_noise_std(t) for t in traces]
    spike_traces = np.zeros_like(traces)

    for iteration in range(n_iterations):
        footprints, background_spatial = update_spatial_components(
            ring_corrected, footprints, traces, background_temporal, search_radius
        )
        footprints = np.stack([threshold_footprint(f) for f in footprints])
        traces, spike_traces, background_temporal = update_temporal_components(
            ring_corrected, footprints, traces, background_spatial, background_temporal, g_list, noise_stds
        )
        if iteration < n_iterations - 1:
            footprints, traces, spike_traces, g_list = merge_overlapping_components(
                footprints, traces, spike_traces, g_list, merge_thresh
            )
            noise_stds = [estimate_noise_std(t) for t in traces]
            # Refresh the ring-corrected movie from the updated footprints
            # and traces, so the next iteration uses an up-to-date
            # background. This is cheap: the same fitted ring_model is
            # applied to the new residual (see predict_ring_model_background).
            # It allocates one more movie-sized array per iteration than
            # cnmf_source_extraction, a minor cost since n_iterations is
            # small (default 2).
            n_found = len(footprints)
            recon = (footprints.reshape(n_found, -1).T @ traces).reshape(height, width, -1)
            residual = movie - recon
            ring_background = predict_ring_model_background(residual, ring_model)
            ring_corrected = movie - ring_background

    # Measured traces come from the raw movie, not ring_corrected. This
    # follows CNMFResult's convention (every extraction method's trace is
    # the measured signal from the committed movie, not a method's internal
    # background-subtracted copy) and matches plain CNMF, which does not
    # subtract its background estimate from its traces either.
    return _finalize_result(movie, footprints, spike_traces)


def _run_patch_e(
    movie_patch: np.ndarray, n_components_per_patch: int, merge_thresh: float, cnmf_e_kwargs: dict
) -> CNMFResult:
    """Runs cnmf_e_source_extraction on one patch. Defined at module
    level (not as a closure) so ProcessPoolExecutor can pickle a reference
    to it for each worker process."""
    return cnmf_e_source_extraction(
        movie_patch, n_components=n_components_per_patch, merge_thresh=merge_thresh, **cnmf_e_kwargs
    )


def patch_cnmf_e_source_extraction(
    movie: np.ndarray,
    patch_size: tuple[int, int] = (80, 80),
    overlap: int = 20,
    n_components_per_patch: int = 10,
    merge_thresh: float = 0.8,
    progress_callback=None,
    max_workers: int | None = _DEFAULT_MAX_WORKERS,
    **cnmf_e_kwargs,
) -> CNMFResult:
    """Runs cnmf_e_source_extraction separately on overlapping spatial
    patches. See cnmf._run_patches_and_merge for how patches are run and
    merged.

    Warns if ``overlap`` is smaller than ``ring_outer_radius`` (default
    25.0, or the value in cnmf_e_kwargs). Near patch edges, a smaller
    overlap leaves the ring model without enough surrounding pixels, which
    degrades the background fit there without raising any error."""
    ring_outer_radius = cnmf_e_kwargs.get("ring_outer_radius", 25.0)
    if overlap < ring_outer_radius:
        warnings.warn(
            f"patch_cnmf_e_source_extraction: overlap ({overlap}) is smaller than ring_outer_radius "
            f"({ring_outer_radius}) -- the ring model near patch boundaries will be starved of context, "
            "degrading the background fit there. Increase overlap or shrink ring_outer_radius.",
            stacklevel=2,
        )

    return _run_patches_and_merge(
        movie, _run_patch_e, patch_size, overlap, n_components_per_patch, merge_thresh, progress_callback,
        max_workers, cnmf_e_kwargs,
    )
