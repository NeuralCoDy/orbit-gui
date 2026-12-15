"""Shared logic that merges components by spatial overlap and trace
correlation, using union-find (a structure that tracks which items belong
to the same group as pairs are joined).

Used by cnmf.merge_overlapping_components (2D CNMF/CNMF-E) and
roi_extraction_graft_3d._merge_overlapping_masks_3d (volumetric GraFT).
Both combine duplicate or split components found separately (for example
in overlapping patches) with the same criterion. Overlap alone is not
enough because two separate cells that touch also overlap, so a merge also
requires the pair's traces to be highly correlated.
"""

from __future__ import annotations

import numpy as np


def find_merge_groups(masks: list[np.ndarray], traces: list[np.ndarray], merge_thresh: float) -> list[list[int]]:
    """Groups indices 0..len(masks)-1 so that any chain of overlapping,
    correlated pairs ends up in one group.

    Two components are joined when their masks overlap and their trace
    correlation is at least ``merge_thresh``. Each returned group (in no
    particular order) is one final merged component, and a group of one
    means that component merged with nothing. ``masks`` must already be
    boolean. 2D CNMF thresholds its continuous-valued footprints at ``> 0``
    at the call site, because not every caller passes footprints."""
    n = len(masks)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if not np.any(masks[i] & masks[j]):
                continue
            if np.corrcoef(traces[i], traces[j])[0, 1] >= merge_thresh:
                parent[find(i)] = find(j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())
