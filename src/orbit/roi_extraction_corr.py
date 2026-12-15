"""Correlation-based ROI selection: grow a mask from one seed pixel. Ported
from roiapp's corr_based_masks.py (itself a port of corrBasedMasks_new.m).
roiapp's `datamap.IMG` object is replaced by a plain (H, W, T) ndarray, and
its neuropil radii calibrated by "monkey_ind" (a constant specific to one
recording rig, with no orbit-gui equivalent) are replaced by explicit pixel
radii.

Three growth strategies, selected with ``growth_method``:

- 'local_corr_threshold' (the default): thresholds a precomputed local
  correlation image inside the search disk and cleans the result with
  _clean_roi (keeping the region at the seed pixel). The mask matches the
  region a Local Correlation projection shows.
- 'fixed_seed': correlates every pixel's full time series (within a
  ``max_dist`` search disk) with one fixed seed time series, thresholds
  that correlation map, and cleans the result. The correlation falls off
  with distance from that one reference point.
- 'flood_fill': iterative region growing. Starting from the seed, it
  repeatedly correlates every pixel next to the current mask with the
  current mask's mean trace (which gets less noisy as the mask grows) and
  adds those above the threshold, until nothing new is added.

All three use the same automatic threshold search when no threshold is
given. It sweeps thresholds 0.6-0.9 (or 0.05-0.59 if no threshold in that
range gives a mask that can be scored) and picks the one that maximizes
an objective comparing the cell trace with its neuropil-ring trace (see
``_method_objective``). The neuropil trace is used only to pick the
threshold, not to correct the returned trace.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.measure import label, regionprops

from ._masks import EIGHT_CONNECTED
from ._masks import disk_mask as _shared_disk_mask
from ._masks import masked_mean_trace
from ._peak_picking import select_separated_pixels
from .neuropil import neuropil_ring_mask

_THRESH_RANGE = np.linspace(0.6, 0.9, 31)  # 0.6:0.01:0.9 inclusive
# Fallback sweep when no threshold in _THRESH_RANGE gives a mask that can be
# scored. Low-SNR movies (e.g. fast voltage imaging) whose local correlation
# image peaks well below 0.6 would otherwise always get an empty ROI.
_LOW_THRESH_RANGE = np.linspace(0.05, 0.59, 55)  # 0.05:0.01:0.59 inclusive
_SEARCH_FRAME_LIMIT = 1000  # cap frames used during the auto-threshold search for speed


@dataclass
class CorrMaskResult:
    mask: np.ndarray  # (H, W) bool
    trace: np.ndarray  # (T,) float, mean of the movie over the mask
    thresh: float


def _make_distance_map(height: int, width: int, pix_loc: tuple[int, int], max_dist: float) -> np.ndarray:
    """Boolean disk of radius max_dist centered at pix_loc, cropped to image bounds."""
    return _shared_disk_mask(height, width, pix_loc, max_dist)


def _clean_roi(roi_init: np.ndarray, pix_loc: tuple[int, int]) -> np.ndarray:
    """Cleans a thresholded binary mask. The main region is the
    8-connected region containing pix_loc (or the one nearest to it). Any
    other region larger than the main one or smaller than half its area is
    dropped, and holes in the regions that remain are filled."""
    roi_init = np.asarray(roi_init, dtype=bool)
    if not roi_init.any():
        return np.zeros_like(roi_init)

    labeled = label(roi_init, connectivity=2)
    props = regionprops(labeled)
    if not props:
        return np.zeros_like(roi_init)

    row, col = int(pix_loc[0]), int(pix_loc[1])
    target = np.array([row, col])

    main_idx = None
    distances = np.full(len(props), np.inf)
    for i, region in enumerate(props):
        coords = region.coords
        if np.any((coords[:, 0] == row) & (coords[:, 1] == col)):
            main_idx = i
            break
        distances[i] = np.linalg.norm(coords - target, axis=1).min()
    if main_idx is None:
        main_idx = int(np.argmin(distances))
    main_area = props[main_idx].area

    keep_mask = np.zeros_like(roi_init)
    for region in props:
        if region.area > main_area or region.area < main_area * 0.5:
            continue
        keep_mask[labeled == region.label] = True

    filled = np.zeros_like(roi_init)
    for region in regionprops(label(keep_mask, connectivity=2)):
        min_row, min_col, max_row, max_col = region.bbox
        filled_component = getattr(region, "image_filled", None)
        if filled_component is None:
            filled_component = region.filled_image
        filled[min_row:max_row, min_col:max_col] |= filled_component
    return filled


def _clamped_block_bounds(height: int, width: int, pix_loc: tuple[int, int], radius: int) -> tuple[int, int, int, int]:
    """Row/col bounds (r0, r1, c0, c1) of a (2*radius+1)-square centered at
    pix_loc, clamped to the image. Used for the seed block (seed trace
    extraction and flood fill's initial mask)."""
    radius = max(radius, 0)
    r0 = max(0, pix_loc[0] - radius)
    r1 = min(height, pix_loc[0] + radius + 1)
    c0 = max(0, pix_loc[1] - radius)
    c1 = min(width, pix_loc[1] + radius + 1)
    return r0, r1, c0, c1


def _extract_seed_trace(movie: np.ndarray, pix_loc: tuple[int, int], seed_block_radius: int) -> np.ndarray:
    """The seed time series that every pixel in the search disk is
    correlated with. With seed_block_radius=0 it is the clicked pixel's
    trace. With seed_block_radius>0 it is the mean trace over a
    (2*seed_block_radius+1)-square block centered on the click (clamped at
    the image border), which is less noisy than one pixel."""
    if seed_block_radius <= 0:
        return np.asarray(movie[pix_loc[0], pix_loc[1], :], dtype=np.float64)

    height, width = movie.shape[0], movie.shape[1]
    r0, r1, c0, c1 = _clamped_block_bounds(height, width, pix_loc, seed_block_radius)
    block = np.asarray(movie[r0:r1, c0:c1, :], dtype=np.float64)
    return block.reshape(-1, block.shape[-1]).mean(axis=0)


def _corr_to_reference(traces: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Pearson correlation of each row of ``traces`` with ``reference``,
    which must already have zero mean and unit L2 norm. Shared by the
    fixed-seed and flood-fill methods."""
    centered = traces - traces.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    normalized = np.divide(centered, norms[:, None], out=np.zeros_like(centered), where=norms[:, None] > 0)
    return normalized @ reference


def _compute_corr_coef_map(
    movie: np.ndarray, pix_loc: tuple[int, int], disk_mask: np.ndarray, seed_block_radius: int
) -> np.ndarray:
    seed = _extract_seed_trace(movie, pix_loc, seed_block_radius)
    seed = seed - seed.mean()
    seed = seed / np.linalg.norm(seed)

    rows, cols = np.nonzero(disk_mask)
    pixel_traces = np.asarray(movie[rows, cols, :], dtype=np.float64)
    corr_vals = _corr_to_reference(pixel_traces, seed)

    corr_map = np.zeros(disk_mask.shape, dtype=np.float64)
    corr_map[rows, cols] = corr_vals
    return corr_map


def _flood_fill_corr_mask(
    movie: np.ndarray, pix_loc: tuple[int, int], thresh: float, disk_mask: np.ndarray, seed_block_radius: int
) -> np.ndarray:
    """Iterative region growing. The mask starts as the seed block (inside
    disk_mask). Each round computes the current mask's mean trace,
    correlates it with every pixel 8-connected to the mask and inside
    disk_mask, and adds those above thresh. Stops when a round adds
    nothing. Each round is vectorized over all the edge pixels."""
    height, width = movie.shape[0], movie.shape[1]
    mask = np.zeros((height, width), dtype=bool)
    r0, r1, c0, c1 = _clamped_block_bounds(height, width, pix_loc, seed_block_radius)
    mask[r0:r1, c0:c1] = True
    mask &= disk_mask

    while True:
        mask_rows, mask_cols = np.nonzero(mask)
        mask_trace = np.asarray(movie[mask_rows, mask_cols, :], dtype=np.float64).mean(axis=0)
        mask_trace = mask_trace - mask_trace.mean()
        mask_trace_norm = np.linalg.norm(mask_trace)
        if mask_trace_norm == 0:
            break
        mask_trace = mask_trace / mask_trace_norm

        frontier = ndimage.binary_dilation(mask, structure=EIGHT_CONNECTED) & disk_mask & ~mask
        f_rows, f_cols = np.nonzero(frontier)
        if len(f_rows) == 0:
            break

        f_traces = np.asarray(movie[f_rows, f_cols, :], dtype=np.float64)
        corr_vals = _corr_to_reference(f_traces, mask_trace)

        to_add = corr_vals > thresh
        if not to_add.any():
            break
        mask[f_rows[to_add], f_cols[to_add]] = True

    return mask


def _threshold_local_corr_mask(
    pix_loc: tuple[int, int], thresh: float, disk_mask: np.ndarray, local_corr_image: np.ndarray
) -> np.ndarray:
    return _clean_roi((local_corr_image > thresh) & disk_mask, pix_loc)


def _method_objective(method: str, trace: np.ndarray, nptrace: np.ndarray) -> float:
    if method == "cellnpdiff":
        return float(np.sum(trace - nptrace) / np.var(nptrace, ddof=1))
    if method == "cellnpdecorr":
        r = np.corrcoef(trace, nptrace)[0, 1]
        return float(-r)
    raise ValueError(f"Unrecognized method: {method!r}")


def _search_best_threshold(
    movie: np.ndarray, pix_loc: tuple[int, int], disk_mask: np.ndarray, method: str, candidate_mask_fn,
    thresh_range: np.ndarray = _THRESH_RANGE,
) -> float | None:
    """Sweeps ``thresh_range``, scoring each candidate mask's cell trace
    against its neuropil-ring trace, and returns the threshold that
    maximizes _method_objective. Returns None when no candidate could be
    scored (every mask, or its neuropil ring, is empty). Only the first
    _SEARCH_FRAME_LIMIT frames are used, for speed.
    ``candidate_mask_fn(thresh)`` returns an (H, W) bool mask."""
    objective_vals = np.full(len(thresh_range), np.nan)
    for n, candidate in enumerate(thresh_range):
        candidate_mask = candidate_mask_fn(candidate)
        if not candidate_mask.any():
            continue
        ring = neuropil_ring_mask(candidate_mask)
        if not ring.any():
            continue
        trace = masked_mean_trace(movie, candidate_mask, _SEARCH_FRAME_LIMIT)
        nptrace = masked_mean_trace(movie, ring, _SEARCH_FRAME_LIMIT)
        objective_vals[n] = _method_objective(method, trace, nptrace)
    if np.all(np.isnan(objective_vals)):
        return None
    return float(thresh_range[np.nanargmax(objective_vals)])


def roi_from_seed(
    movie: np.ndarray,
    pix_loc: tuple[int, int],
    thresh: float | None = None,
    max_dist: float = 15.0,
    method: str = "cellnpdecorr",
    seed_block_radius: int = 0,
    growth_method: str = "local_corr_threshold",
    local_corr_image: np.ndarray | None = None,
) -> CorrMaskResult:
    """Grows one ROI mask from a single seed pixel, within ``max_dist``
    pixels of it. ``thresh=None`` runs the automatic threshold search (see
    the module docstring), and ``method`` selects its objective
    ('cellnpdiff' or 'cellnpdecorr'). ``method`` is ignored when
    ``thresh`` is given, and a negative ``thresh`` is replaced by its
    absolute value. The returned trace is the mean of the movie over the
    mask, without neuropil correction."""
    if growth_method not in ("fixed_seed", "flood_fill", "local_corr_threshold"):
        raise ValueError(f"Unrecognized growth_method: {growth_method!r}")
    if growth_method == "local_corr_threshold" and local_corr_image is None:
        raise ValueError("local_corr_image is required when growth_method='local_corr_threshold'")
    if thresh is not None:
        thresh = abs(thresh)
        if thresh > 1:
            raise ValueError("threshold must be less than 1")

    row, col = int(pix_loc[0]), int(pix_loc[1])
    height, width = movie.shape[0], movie.shape[1]
    disk_mask = _make_distance_map(height, width, (row, col), max_dist)

    if growth_method == "local_corr_threshold":
        candidate_fn = lambda t: _threshold_local_corr_mask((row, col), t, disk_mask, local_corr_image)  # noqa: E731
    elif growth_method == "flood_fill":
        candidate_fn = lambda t: _clean_roi(  # noqa: E731
            _flood_fill_corr_mask(movie, (row, col), t, disk_mask, seed_block_radius), (row, col)
        )
    else:
        corr_map = _compute_corr_coef_map(movie, (row, col), disk_mask, seed_block_radius)
        candidate_fn = lambda t: _clean_roi(corr_map > t, (row, col))  # noqa: E731

    if thresh is None:
        for thresh_range in (_THRESH_RANGE, _LOW_THRESH_RANGE):
            thresh = _search_best_threshold(movie, (row, col), disk_mask, method, candidate_fn, thresh_range)
            if thresh is not None:
                break
        else:
            thresh = float(_THRESH_RANGE[0])  # no threshold could be scored, so use the lowest standard one

    mask = candidate_fn(thresh)
    trace = masked_mean_trace(movie, mask)
    return CorrMaskResult(mask=mask, trace=trace, thresh=thresh)


def find_seed_candidates(
    local_corr_image: np.ndarray, n_seeds: int, min_separation_frac: float = 0.05, min_corr: float = 0.3
) -> list[tuple[int, int]]:
    """Picks up to ``n_seeds`` candidate seed pixels at local correlation
    peaks, at least ``min_separation_frac`` times the field of view's
    longer side apart, and keeps those with correlation >= ``min_corr``.
    Used by the "auto-select seeds" mode, where each candidate is grown
    into a mask with roi_from_seed and reviewed like a manual click.
    Nothing is accepted automatically."""
    min_dist = min_separation_frac * max(local_corr_image.shape)
    candidates = select_separated_pixels(local_corr_image, n_seeds, min_dist, descending=True)
    return [(r, c) for r, c in candidates if local_corr_image[r, c] >= min_corr]
