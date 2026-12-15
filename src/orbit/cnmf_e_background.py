"""CNMF-E's main feature: a per-pixel "ring model" background, used in
addition to plain CNMF's global low-rank background (see
cnmf_init.estimate_background). One-photon and microendoscopic recordings
have strong, spatially varying out-of-focus fluorescence that a single
global low-rank term cannot capture. CNMF-E instead predicts each pixel's
background as a weighted sum of the fluorescence in a ring (annulus) of
pixels around it. The weights are fit by a separate ridge regression at
each pixel against a residual with the neurons subtracted (Zhou et al.
2018).

This differs from neuropil.py's neuropil_ring_mask despite the shared
name. That function builds one boolean ring around one known ROI mask.
This module needs a ring around every pixel of the field of view, built
from integer offsets, to fit a regression at every pixel.

Fitting a regression at every pixel of a full-resolution frame takes much
of the original CNMF-E's run time, so, as in the original algorithm, the
fit runs on a spatially block-downsampled grid and the predicted
background is upsampled back to full resolution (see fit_ring_model and
predict_ring_model_background).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.transform import downscale_local_mean

_MIN_RING_NEIGHBORS = 3  # with fewer usable neighbors, a pixel's ridge fit has too few predictors to trust

# H * width_ds * chunk_size for the profiled setup (256x256 field of view,
# ds_ratio=4 so a 64x64 downsampled grid, chunk=50). There the temporary
# used about 40 MB, and the upsample was about 5x faster than
# scipy.ndimage.zoom (see predict_ring_model_background). _zoom_chunk_frames
# picks the chunk size per call to keep H * width_ds * chunk_size at this
# value, so a larger field of view gets a smaller chunk and the extra
# memory stays bounded.
_ZOOM_CHUNK_ELEMENTS = 256 * 64 * 50


def _zoom_chunk_frames(height: int, width_ds: int) -> int:
    """How many frames predict_ring_model_background upsamples at once
    (see the _ZOOM_CHUNK_ELEMENTS comment)."""
    return max(1, _ZOOM_CHUNK_ELEMENTS // (height * width_ds))


@dataclass
class RingModel:
    """Fitted ring weights (the expensive step, see fit_ring_model) plus
    everything needed to predict a background from a new residual without
    refitting. The original CNMF-E also refits the ring weights rarely and
    reapplies them to the current residual each iteration."""

    weights: np.ndarray  # (Hd, Wd, n_ring)
    valid_mask: np.ndarray  # (Hd, Wd, n_ring) bool
    offsets: np.ndarray  # (n_ring, 2) int, in downsampled-grid units
    ds_ratio: int
    full_shape: tuple[int, int]  # (H, W), the resolution that predictions are upsampled to
    row_interp: np.ndarray  # (H, Hd), see predict_ring_model_background's docstring
    col_interp: np.ndarray  # (Wd, W)


def ring_offsets(inner_radius: float, outer_radius: float) -> np.ndarray:
    """Integer (dr, dc) pixel offsets forming an annulus: every offset
    with ``inner_radius < hypot(dr, dc) <= outer_radius``. The radii are in
    the units of whatever grid the caller uses. fit_ring_model converts
    full-resolution radii to downsampled-grid units before calling this.
    The set is symmetric under negation, since the grid and the condition
    are both symmetric about the origin."""
    radius = int(np.ceil(outer_radius))
    dr, dc = np.meshgrid(np.arange(-radius, radius + 1), np.arange(-radius, radius + 1), indexing="ij")
    dist = np.hypot(dr, dc)
    keep = (dist > inner_radius) & (dist <= outer_radius)
    return np.stack([dr[keep], dc[keep]], axis=1).astype(int)


def fit_ring_weights(
    residual: np.ndarray, neuron_mask: np.ndarray, offsets: np.ndarray, max_fit_frames: int = 500,
    ridge: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate ridge regression at each non-neuron pixel: the pixel's
    trace is regressed on the traces of its ring neighbors that are inside
    the frame and not in ``neuron_mask``. Only up to ``max_fit_frames``
    evenly spaced frames are used. This is a per-pixel Python loop because
    there is no shared design matrix to batch (unlike the grouping in
    cnmf.update_spatial_components). Each pixel's neighbor set differs
    because of the frame edges and the neuron mask.

    Returns (weights (H, W, n_ring), valid_mask (H, W, n_ring) bool).
    ``valid_mask[r, c, k]`` is True only where offset k was used as a
    predictor for pixel (r, c): the neighbor is in the frame and not a
    neuron, and the pixel had at least _MIN_RING_NEIGHBORS such neighbors.
    Weights are 0 everywhere else, so those slots contribute nothing in
    predict_ring_background."""
    height, width, n_frames = residual.shape
    n_ring = len(offsets)
    weights = np.zeros((height, width, n_ring))
    valid_mask = np.zeros((height, width, n_ring), dtype=bool)
    if n_ring == 0:
        return weights, valid_mask

    n_fit = min(max_fit_frames, n_frames)
    fit_idx = np.unique(np.linspace(0, n_frames - 1, n_fit).astype(int))

    for r in range(height):
        for c in range(width):
            if neuron_mask[r, c]:
                continue
            neighbor_rows = r + offsets[:, 0]
            neighbor_cols = c + offsets[:, 1]
            in_bounds = (
                (neighbor_rows >= 0) & (neighbor_rows < height) & (neighbor_cols >= 0) & (neighbor_cols < width)
            )
            candidate_idx = np.nonzero(in_bounds)[0]
            if len(candidate_idx) == 0:
                continue
            nr, nc = neighbor_rows[candidate_idx], neighbor_cols[candidate_idx]
            not_neuron = ~neuron_mask[nr, nc]
            candidate_idx, nr, nc = candidate_idx[not_neuron], nr[not_neuron], nc[not_neuron]
            if len(candidate_idx) < _MIN_RING_NEIGHBORS:
                continue

            design = residual[nr, nc][:, fit_idx].T  # (n_fit, n_valid_neighbors)
            target = residual[r, c, fit_idx]  # (n_fit,)
            gram = design.T @ design
            rhs = design.T @ target
            # Ridge term proportional to the Gram matrix's mean diagonal
            # entry (as in cnmf.py's update_temporal_components background
            # solve), so `ridge` is a unitless strength whatever the
            # movie's fluorescence units. The small floor keeps an all-zero
            # neighborhood (e.g. in a synthetic test) from giving an
            # exactly singular system.
            jitter = ridge * (np.trace(gram) / max(gram.shape[0], 1)) + 1e-12
            solved = np.linalg.solve(gram + jitter * np.eye(gram.shape[0]), rhs)

            weights[r, c, candidate_idx] = solved
            valid_mask[r, c, candidate_idx] = True

    return weights, valid_mask


def predict_ring_background(
    residual: np.ndarray, weights: np.ndarray, valid_mask: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    """Applies fitted per-pixel ring weights to every frame of
    ``residual`` and returns a background prediction of the same shape.
    Cheap compared with fit_ring_weights: one vectorized
    shift-multiply-add pass over the whole grid per ring offset, instead
    of a per-pixel Python loop."""
    height, width, n_frames = residual.shape
    background = np.zeros_like(residual)
    for k in range(len(offsets)):
        dr, dc = offsets[k]
        r0_dst, r1_dst = max(0, -dr), min(height, height - dr)
        c0_dst, c1_dst = max(0, -dc), min(width, width - dc)
        if r0_dst >= r1_dst or c0_dst >= c1_dst:
            continue
        r0_src, r1_src, c0_src, c1_src = r0_dst + dr, r1_dst + dr, c0_dst + dc, c1_dst + dc

        contribution = residual[r0_src:r1_src, c0_src:c1_src, :] * weights[r0_dst:r1_dst, c0_dst:c1_dst, k, None]
        contribution = np.where(valid_mask[r0_dst:r1_dst, c0_dst:c1_dst, k, None], contribution, 0.0)
        background[r0_dst:r1_dst, c0_dst:c1_dst, :] += contribution
    return background


def fit_ring_model(
    residual: np.ndarray, neuron_mask: np.ndarray, ring_inner_radius: float, ring_outer_radius: float,
    ds_ratio: int = 4, max_fit_frames: int = 500, ridge: float = 1e-2,
) -> RingModel:
    """The expensive one-time step. Block-downsamples ``residual`` and
    ``neuron_mask`` by ``ds_ratio`` in space and fits per-pixel ring
    weights on that grid. The downsampling
    (skimage.transform.downscale_local_mean) averages blocks, which also
    reduces per-pixel noise before the fit. A downsampled pixel counts as
    neuron if any of its block is. ``ring_inner_radius`` and
    ``ring_outer_radius`` are in full-resolution pixels and are divided by
    ``ds_ratio`` before calling ring_offsets. See
    predict_ring_model_background for the cheap step that applies this fit
    to a residual without refitting."""
    height, width, _n_frames = residual.shape
    residual_ds = downscale_local_mean(residual, (ds_ratio, ds_ratio, 1))
    mask_ds = downscale_local_mean(neuron_mask.astype(np.float64), (ds_ratio, ds_ratio)) > 0
    height_ds, width_ds = mask_ds.shape

    offsets = ring_offsets(ring_inner_radius / ds_ratio, ring_outer_radius / ds_ratio)
    weights, valid_mask = fit_ring_weights(residual_ds, mask_ds, offsets, max_fit_frames, ridge)
    # The two 1D linear operators for predict_ring_model_background's
    # upsample. They are built once here, not per prediction, since
    # predictions happen more often than fits. Applying scipy.ndimage.zoom
    # to an identity matrix gives exactly zoom's order=1 interpolation and
    # boundary handling. See predict_ring_model_background's docstring for
    # why zoom is not called directly there.
    row_interp = ndimage.zoom(np.eye(height_ds), (height / height_ds, 1), order=1)  # (H, Hd)
    col_interp = ndimage.zoom(np.eye(width_ds), (1, width / width_ds), order=1)  # (Wd, W)
    return RingModel(
        weights=weights, valid_mask=valid_mask, offsets=offsets, ds_ratio=ds_ratio, full_shape=(height, width),
        row_interp=row_interp, col_interp=col_interp,
    )


def predict_ring_model_background(residual: np.ndarray, model: RingModel) -> np.ndarray:
    """Applies a fitted RingModel to ``residual`` (which may differ from
    the one it was fit on) without refitting. Downsamples ``residual`` as
    fit_ring_model did, predicts on that grid (see
    predict_ring_background), then upsamples back to full resolution.

    The upsample does not use scipy.ndimage.zoom. On a real 256x256x2000
    CNMF-E run, zoom was the largest cost of the whole extraction (about
    12.7 s of 40.3 s, called twice per run). zoom computes coordinates
    for every pixel of every frame, although the upsample is one fixed
    linear map applied to every frame. order=1 (bilinear) upsampling is
    separable (rows, then columns), so model.row_interp and
    model.col_interp (built in fit_ring_model) turn both passes into
    matrix multiplies. This agrees with zoom to about 1e-15 and was about
    5x faster on real data. Frames are processed in chunks to bound the
    temporary's size whatever the frame count (see
    _ZOOM_CHUNK_ELEMENTS). The chunking did not change the total time
    measurably."""
    residual_ds = downscale_local_mean(residual, (model.ds_ratio, model.ds_ratio, 1))
    background_ds = predict_ring_background(residual_ds, model.weights, model.valid_mask, model.offsets)

    height, width = model.full_shape
    height_ds, width_ds, n_frames = background_ds.shape
    chunk = _zoom_chunk_frames(height, width_ds)
    out = np.empty((height, width, n_frames))
    for t0 in range(0, n_frames, chunk):
        t1 = min(t0 + chunk, n_frames)
        rows_blurred = np.tensordot(model.row_interp, background_ds[:, :, t0:t1], axes=([1], [0]))
        # einsum instead of a second tensordot, to get (H, W, chunk)
        # directly. tensordot would give (H, chunk, W), which would need
        # another transpose and copy (same as in
        # cnmf_init.gaussian_blur_movie).
        np.einsum("hdt,dw->hwt", rows_blurred, model.col_interp, optimize=True, out=out[:, :, t0:t1])
    return out


def ring_model_background(
    residual: np.ndarray, neuron_mask: np.ndarray, ring_inner_radius: float, ring_outer_radius: float,
    ds_ratio: int = 4, max_fit_frames: int = 500, ridge: float = 1e-2,
) -> np.ndarray:
    """Fits and predicts on the same residual in one call, for simple
    callers and tests. cnmf_e_source_extraction instead calls
    fit_ring_model once and predict_ring_model_background in each
    iteration, to avoid refitting."""
    model = fit_ring_model(residual, neuron_mask, ring_inner_radius, ring_outer_radius, ds_ratio, max_fit_frames, ridge)
    return predict_ring_model_background(residual, model)
