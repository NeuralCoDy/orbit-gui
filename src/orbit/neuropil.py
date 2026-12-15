"""Neuropil ring computation for ROI traces, ported as closely as possible
from roiapp's algorithms/neuropil.py and morphology.py. The ring is the ROI
dilated to an outer radius minus the ROI dilated to an inner radius, with
any pixel that belongs to another ROI removed. It estimates the local
background and out-of-focus fluorescence around a cell (the neuropil),
which is used to correct the cell's trace.

roiapp's interactive per-click flow excludes only the ROIs added before a
new one from that new ROI's ring, and never updates older rings. Here every
ROI's ring is recomputed from the full current set whenever the set
changes. This matches roiapp's bulk-import path (load_suite2p), which
builds one shared exclusion union for every ROI at once.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from ._masks import disk_mask, masked_mean_trace

INNER_RADIUS = 2  # pixels; matches roiapp's default ring (monkey_ind=1)
OUTER_RADIUS = 4  # pixels


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return np.asarray(mask, dtype=bool).copy()
    footprint = disk_mask(2 * radius + 1, 2 * radius + 1, (radius, radius), radius)
    return ndimage.binary_dilation(np.asarray(mask, dtype=bool), structure=footprint, border_value=0)


def neuropil_ring_mask(
    roi_mask: np.ndarray,
    inner_radius: int = INNER_RADIUS,
    outer_radius: int = OUTER_RADIUS,
    exclusion_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Ring around ``roi_mask``: dilate(mask, outer_radius) minus
    dilate(mask, inner_radius), using disk-shaped dilation. If given,
    ``exclusion_mask`` (typically the union of all ROI masks) is removed
    from the ring."""
    ring = _dilate(roi_mask, outer_radius) & ~_dilate(roi_mask, inner_radius)
    if exclusion_mask is not None:
        ring = ring & ~np.asarray(exclusion_mask, dtype=bool)
    return ring


def compute_neuropil_traces(movie: np.ndarray, rois: list, inner_radius: int = INNER_RADIUS, outer_radius: int = OUTER_RADIUS) -> None:
    """Recomputes every ROI's ``neuropil_trace`` in place. Each trace is
    the mean over a ring around that ROI's mask, excluding pixels of every
    ROI in ``rois``. Call this whenever an ROI is added or removed, since
    that can change every other ROI's ring.

    ``rois`` can be any objects with ``.mask``, ``.trace`` and a settable
    ``.neuropil_trace`` (orbitapp.state.ROI in practice; orbit does not
    import the Qt package). ``.trace`` is used only for its length, which
    each ``neuropil_trace`` matches. A list that mixes full-length ROIs
    with ROIs from a frame-limited run (a memmap preview or a
    "Run <N>-frame test" run) is handled, each ROI at its own length."""
    if not rois:
        return
    full_union = np.logical_or.reduce([roi.mask for roi in rois])
    for roi in rois:
        ring = neuropil_ring_mask(roi.mask, inner_radius, outer_radius, exclusion_mask=full_union)
        # frame_limit=len(roi.trace) instead of the full movie. A trace from
        # a frame-limited run (memmap preview or the "Run <N>-frame test"
        # button) is shorter than the movie. Using the full movie would give
        # neuropil_trace a different length than roi.trace and break code
        # that compares them (e.g. ROIReviewPanel's trace - neuropil_trace
        # plot).
        roi.neuropil_trace = masked_mean_trace(movie, ring, frame_limit=len(roi.trace))
