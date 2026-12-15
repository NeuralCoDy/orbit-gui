"""Real-SEUDO source extraction. Streams a movie through
orbit.seudo.streaming.realSEUDOfit one frame at a time, finding and adding
new cells as their activity is detected. The other methods instead need a
whole-movie decomposition (PCA-ICA), an initial guess refined by
alternating updates (CNMF/CNMF-E), or a global sparse dictionary fit
(GraFT). See orbit.seudo.streaming's module docstring for the algorithm
and its notes on tuning to real data.

Unlike the other Source Extraction methods, this one needs no special
handling for memmap input. It reads and fits one frame at a time
(`movie[:, :, t]`), so a numpy.memmap movie needs neither a preview cap
(PCA-ICA) nor a patch-based mode (CNMF/CNMF-E/GraFT) to keep memory
bounded. The final traces are read one mask at a time with
masked_mean_trace.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._masks import masked_mean_trace
from .seudo.streaming import DetectionParams, FitParams, PromotionParams, StreamingState, realSEUDOfit


@dataclass
class RealSeudoResult:
    masks: list[np.ndarray]  # each (H, W) bool
    traces: list[np.ndarray]  # each (T,) float, the mean of the movie over the mask (as for every other
    # extraction method). Not the SEUDO-fitted activity coefficient, which is internal to cell discovery and is
    # not stored per ROI.


def real_seudo_source_extraction(
    movie: np.ndarray,
    sigma2: float = 0.0020,
    lambda_blob: float = 10.0,
    blob_radius: float = 3.0,
    pad_space: int = 5,
    lookahead_frames: int = 3,
    cutoff_multiplier: float = 4.0,
    min_roi_size: int = 50,
    min_avg_px: float = -1.0,
    mask_blur_rad: int = 1,
    consecutive_frames_required: int = 5,
    max_track_gap: int = 1,
    eq8_merge_threshold: float = 0.2,
    eq9_merge_threshold: float = 0.2,
    progress_callback=None,
) -> RealSeudoResult:
    """Runs realSEUDOfit on every frame of ``movie`` in order, starting
    with no known cells. Then builds boolean masks from the final cell
    profiles (profile > 0) and traces as the mean of the movie over each
    mask.

    The defaults are the source project's values tuned on real data (see
    orbit.seudo.streaming's module docstring and the source repo's
    run_realseudo_full_movie.py). Only the parameters with the most effect
    are exposed here, a subset of FitParams, DetectionParams and
    PromotionParams, as with other methods (e.g.
    cnmf_e_source_extraction's ring-model parameters).
    eq8_merge_threshold and eq9_merge_threshold must stay at 0.2 (not the
    paper's 0.75) because known-cell exclusion is always off (see
    streaming.py's DetectionParams docstring). On real data, 0.75 let a
    rejected candidate reappear on top of a known cell every frame. The
    cell count then grew without bound (over 200 on a 10,000-frame
    recording), and the per-frame cost grew with it. ``progress_callback``,
    if given, is called as progress_callback(frames_done, total_frames)
    once per frame."""
    height, width, n_frames = movie.shape
    fit = FitParams(
        sigma2=sigma2, lambda_blob=lambda_blob, blob_radius=blob_radius,
        pad_space=pad_space, lookahead_frames=lookahead_frames,
    )
    detection = DetectionParams(
        cutoff_multiplier=cutoff_multiplier, min_roi_size=min_roi_size, min_avg_px=min_avg_px,
        mask_blur_rad=mask_blur_rad,
    )
    promotion = PromotionParams(
        consecutive_frames_required=consecutive_frames_required, max_track_gap=max_track_gap,
        eq8_merge_threshold=eq8_merge_threshold, eq9_merge_threshold=eq9_merge_threshold,
    )

    with StreamingState((height, width), fit=fit, detection=detection, promotion=promotion) as state:
        for t in range(n_frames):
            realSEUDOfit(movie[:, :, t], state)
            if progress_callback is not None:
                progress_callback(t + 1, n_frames)

        n_cells = state.profiles.shape[2]
        masks = [state.profiles[:, :, i] > 0 for i in range(n_cells)]

    traces = [masked_mean_trace(movie, mask) for mask in masks]
    return RealSeudoResult(masks=masks, traces=traces)
