"""Overlapping patch tiling in space (and optionally time), shared by the
methods that split a movie into bounded chunks and reassemble the result
(patch-based CNMF, PCA denoising, volumetric GraFT). 2D GraFT uses
``graft.construct_patches`` from the graft package instead.
"""

from __future__ import annotations


def patch_bounds_1d(size: int, patch_extent: int, overlap: int) -> list[int]:
    """Start offsets of overlapping patches of length ``patch_extent`` that
    tile ``[0, size)``.

    The last patch ends exactly at ``size`` (instead of running past it),
    so every pixel is covered however unevenly ``size`` divides. When the
    last regular start is within half a stride of that edge position, it
    is moved to the edge instead of adding one more patch. Otherwise a
    small remainder (e.g. tiling 256 px with 100 px patches and 25 px
    overlap leaves 6 px) would add a near-duplicate patch a few pixels from
    the previous one, adding a whole patch of work to cover a few pixels."""
    if size <= patch_extent:
        return [0]
    stride = max(1, patch_extent - overlap)
    starts = list(range(0, size - patch_extent + 1, stride))
    edge = size - patch_extent
    if starts[-1] != edge:
        # Shift only when there is a second-to-last start. If starts is
        # just [0], moving it to the edge would leave [0, edge) uncovered.
        if len(starts) > 1 and edge - starts[-1] < stride / 2:
            starts[-1] = edge
        else:
            starts.append(edge)
    return starts


def make_patches_2d(
    height: int, width: int, patch_size: tuple[int, int], overlap: int
) -> list[tuple[int, int, int, int]]:
    """(row0, row1, col0, col1) bounds of every patch tiling (height, width)."""
    patch_h, patch_w = min(patch_size[0], height), min(patch_size[1], width)
    row_starts = patch_bounds_1d(height, patch_h, overlap)
    col_starts = patch_bounds_1d(width, patch_w, overlap)
    return [(r0, r0 + patch_h, c0, c0 + patch_w) for r0 in row_starts for c0 in col_starts]


def make_patches_3d(
    length: int, width: int, depth: int, patch_size: tuple[int, int, int], overlap: int
) -> list[tuple[int, int, int, int, int, int]]:
    """(l0, l1, w0, w1, d0, d1) bounds of every patch tiling a 3D volume
    (length, width, depth). The three-spatial-axis version of
    make_patches_2d, used for GraFT's volumetric patches, which keep the
    whole time series. make_blocks_3d below instead tiles a 2D image and
    time."""
    patch_l, patch_w, patch_d = min(patch_size[0], length), min(patch_size[1], width), min(patch_size[2], depth)
    l_starts = patch_bounds_1d(length, patch_l, overlap)
    w_starts = patch_bounds_1d(width, patch_w, overlap)
    d_starts = patch_bounds_1d(depth, patch_d, overlap)
    return [
        (l0, l0 + patch_l, w0, w0 + patch_w, d0, d0 + patch_d)
        for l0 in l_starts
        for w0 in w_starts
        for d0 in d_starts
    ]


def make_blocks_3d(
    height: int,
    width: int,
    n_frames: int,
    block_size: tuple[int, int],
    block_frames: int,
    spatial_overlap: int,
    temporal_overlap: int,
) -> list[tuple[int, int, int, int, int, int]]:
    """(row0, row1, col0, col1, t0, t1) bounds of every block tiling
    (height, width, n_frames), overlapping by ``spatial_overlap`` in row
    and column and ``temporal_overlap`` in time. For methods (PCA
    denoising) that also limit how many frames one chunk covers."""
    block_h, block_w = min(block_size[0], height), min(block_size[1], width)
    block_t = min(block_frames, n_frames)
    row_starts = patch_bounds_1d(height, block_h, spatial_overlap)
    col_starts = patch_bounds_1d(width, block_w, spatial_overlap)
    t_starts = patch_bounds_1d(n_frames, block_t, temporal_overlap)
    return [
        (r0, r0 + block_h, c0, c0 + block_w, t0, t0 + block_t)
        for r0 in row_starts
        for c0 in col_starts
        for t0 in t_starts
    ]
