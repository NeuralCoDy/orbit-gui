"""GraFT source extraction for volumetric (T, L, W, D) data. Requires a
mask (see orbitapp.tabs.mask_tab). The masked voxels are arranged into a
2D (n_pixels, T) array ("2D array of pixel by time"), GraFT runs on that
array, and each spatial component is placed back into an (L, W, D) volume
using the voxel coordinates saved when the array was built.

Two facts from pyGraFT's source (not only its public docstrings) make
this a supported use of the API:

- ``graft.graft``'s ``data_obj`` may be ``(H, W, T)`` or a flat
  ``(n_pix, T)`` array (see graft/core.py's ``_get_problem_sizes`` and
  ``graft()``). Given the flat form with no ``params["mask"]``, ``nRows``
  or ``nCols``, the spatial dictionary is returned flat, as
  ``(n_pix, N)``. A flat pixel list is a supported input.
- This app's default kernel (``corrType: "embedding"``) builds its
  spatial-smoothness graph from the similarity of pixels' time traces (a
  k-nearest-neighbor graph over PCA-reduced traces, see graft/kernels.py's
  ``make_data_embedding``), not from grid adjacency. It flattens
  ``(H, W, T)`` to ``(n_pix, T)`` internally anyway. So the order of the
  voxels here does not affect the regularization, and any order works as
  long as it is saved.

Merging across overlapping patches uses the same overlap and correlation
grouping as ``cnmf.merge_overlapping_components`` (see
``_merge.find_merge_groups``), but not its next step, which deconvolves
the merged trace again with OASIS. GraFT ROIs have only a measured trace
(as in the 2D ``roi_extraction_graft.py``), so _merge_overlapping_masks_3d
below takes the union of the masks and recomputes the trace instead.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import graft
import numpy as np

from ._concurrency import available_cpu_count, limited_native_threads
from ._masks import threshold_footprint
from ._merge import find_merge_groups
from ._patches import make_patches_3d
from .roi_extraction_graft import (
    _DEFAULT_CORR_KERN, _MAX_PATCH_WORKERS, _PATCH_MAX_THREADS_PER_WORKER, _WHOLE_FOV_MAX_THREADS,
)


@dataclass
class GraFTResult3D:
    masks: list[np.ndarray]  # each (L, W, D) bool
    traces: list[np.ndarray]  # each (T,) float, mean of the movie over the mask, as in the 2D GraFTResult


def _require_mask(mask: np.ndarray | None) -> None:
    """Raises ValueError unless ``mask`` actually restricts the volume. It
    must be given, not empty, and not all True. An all-True mask (from
    Clear Mask, or an auto-threshold that kept everything) does not reduce
    the voxel count, which is the reason a mask is required here."""
    if mask is None or not mask.any() or mask.all():
        raise ValueError(
            "GraFT on volumetric data requires a real, restricting mask -- run Mask tab (Auto-threshold) "
            "first; an empty or all-kept (Clear Mask) mask isn't enough."
        )


def _masked_mean_trace_3d(movie: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean of ``movie`` (T, L, W, D) over ``mask``'s (L, W, D) True voxels
    at each time point, or zeros if the mask is empty. The time-first 3D
    version of orbit._masks.masked_mean_trace."""
    if not mask.any():
        return np.zeros(movie.shape[0])
    return np.asarray(movie[:, mask], dtype=np.float64).mean(axis=1)


def _run_one_region(
    movie: np.ndarray, mask_full: np.ndarray, l0: int, l1: int, w0: int, w1: int, d0: int, d1: int,
    n_dict: int, rng: np.random.Generator | None, **graft_params,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Runs GraFT on the masked voxels of one region. Called by
    graft_source_extraction_3d (one region covering the whole volume) and
    patch_graft_source_extraction_3d (many smaller, overlapping regions).
    Returns full-volume masks and their traces, or ``([], [])`` without
    calling GraFT if the region has no masked voxels."""
    local_mask = mask_full[l0:l1, w0:w1, d0:d1]
    if not local_mask.any():
        return [], []

    coords = np.argwhere(local_mask)  # (n_pix, 3) voxel coordinates within the region ("saving the 3D location")
    region = movie[:, l0:l1, w0:w1, d0:d1]
    flat = region[:, coords[:, 0], coords[:, 1], coords[:, 2]].T  # (n_pix, T), the "2D array of pixel by time"

    _dict_temporal, S, _extras = graft.graft(
        flat, corr_kern=_DEFAULT_CORR_KERN, params={"n_dict": n_dict, **graft_params}, rng=rng,
    )  # S is (n_pix, N), flat, in the same voxel order as `coords`

    masks: list[np.ndarray] = []
    traces: list[np.ndarray] = []
    L, W, D = mask_full.shape
    for i in range(S.shape[1]):
        local_footprint = np.zeros(local_mask.shape)
        local_footprint[coords[:, 0], coords[:, 1], coords[:, 2]] = S[:, i]
        cleaned = threshold_footprint(local_footprint) > 0  # cleanup uses 3D connectivity
        if not cleaned.any():
            continue
        full_mask = np.zeros((L, W, D), dtype=bool)
        full_mask[l0:l1, w0:w1, d0:d1] = cleaned  # place the region's mask back into the full volume
        masks.append(full_mask)
        traces.append(_masked_mean_trace_3d(movie, full_mask))
    return masks, traces


def _merge_overlapping_masks_3d(
    movie: np.ndarray, masks: list[np.ndarray], traces: list[np.ndarray], merge_thresh: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Groups masks that overlap and have highly correlated traces (see
    _merge.find_merge_groups, the same criterion as
    cnmf.merge_overlapping_components). Each group becomes the union of
    its masks, with the trace recomputed over that union. This keeps every
    ROI's trace equal to the mean over its final mask, instead of
    averaging the patches' traces over their smaller masks."""
    groups = find_merge_groups(masks, traces, merge_thresh)

    merged_masks, merged_traces = [], []
    for members in groups:
        union_mask = np.logical_or.reduce([masks[i] for i in members])
        merged_masks.append(union_mask)
        merged_traces.append(_masked_mean_trace_3d(movie, union_mask))
    return merged_masks, merged_traces


def graft_source_extraction_3d(
    movie: np.ndarray, mask: np.ndarray | None, n_dict: int = 20, rng: np.random.Generator | None = None,
    **graft_params,
) -> GraFTResult3D:
    """GraFT on the whole masked volume. ``movie`` is (T, L, W, D), and
    ``mask`` is (L, W, D) and required (see _require_mask). Not suitable
    for memmap input, since it reads every masked voxel of the whole movie
    at once. Use patch_graft_source_extraction_3d for a memory-mapped
    movie, as with the 2D CNMF and GraFT methods. The native solver's
    thread count is capped as in the 2D graft_source_extraction."""
    _require_mask(mask)
    L, W, D = movie.shape[1:]
    with limited_native_threads(_WHOLE_FOV_MAX_THREADS):
        masks, traces = _run_one_region(movie, mask, 0, L, 0, W, 0, D, n_dict, rng, **graft_params)
    return GraFTResult3D(masks=masks, traces=traces)


def patch_graft_source_extraction_3d(
    movie: np.ndarray,
    mask: np.ndarray | None,
    patch_size: tuple[int, int, int] = (20, 20, 20),
    overlap: int = 4,
    n_dict_per_patch: int = 10,
    rng: np.random.Generator | None = None,
    max_workers: int | None = _MAX_PATCH_WORKERS,
    merge_thresh: float = 0.85,
    **graft_params,
) -> GraFTResult3D:
    """Patch-based GraFT. Splits the volume into overlapping 3D patches
    (make_patches_3d), runs _run_one_region on each in a thread pool
    (patches with no masked voxels are skipped), then merges components
    found in more than one patch's overlap. ``mask`` is required (see
    _require_mask).

    Safe for memmap input, since each patch reads only its own slice of
    ``movie``. ``max_workers`` caps how many patches run at once. See the
    _MAX_PATCH_WORKERS comment in roi_extraction_graft.py for why the
    default is a small constant (each graft.graft call can run an
    OpenMP-parallel native solve, so too many patches at once can
    oversubscribe a many-core machine). The native solver's thread count
    is also capped per worker, as in the 2D patch_graft_source_extraction."""
    _require_mask(mask)
    L, W, D = movie.shape[1:]
    regions = make_patches_3d(L, W, D, patch_size, overlap)
    workers = max_workers if max_workers is not None else min(_MAX_PATCH_WORKERS, available_cpu_count(), len(regions))

    all_masks: list[np.ndarray] = []
    all_traces: list[np.ndarray] = []
    with limited_native_threads(_PATCH_MAX_THREADS_PER_WORKER), ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_run_one_region, movie, mask, l0, l1, w0, w1, d0, d1, n_dict_per_patch, rng, **graft_params)
            for l0, l1, w0, w1, d0, d1 in regions
        ]
        for future in futures:
            masks, traces = future.result()
            all_masks.extend(masks)
            all_traces.extend(traces)

    if not all_masks:
        return GraFTResult3D(masks=[], traces=[])
    merged_masks, merged_traces = _merge_overlapping_masks_3d(movie, all_masks, all_traces, merge_thresh)
    return GraFTResult3D(masks=merged_masks, traces=merged_traces)
