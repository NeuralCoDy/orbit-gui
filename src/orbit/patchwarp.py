"""PatchWarp-style piecewise-affine motion correction (Hattori & Komiyama
2022, Cell Reports Methods, github.com/ryhattori/PatchWarp). After rigid
correction, a second stage fits a separate affine transform for each
spatial patch in each frame. This corrects slow, non-uniform distortions
(tissue drift, dilation, shear) that one whole-frame rigid shift cannot.

The per-patch affine fit (PatchWarp/utils/ecc_patchwarp/ecc_patchwarp.m)
is the ECC algorithm (Evangelidis & Psarakis, IEEE PAMI 2008), as checked
against the upstream source. OpenCV implements the same algorithm as
cv2.findTransformECC, which is used here instead of porting the MATLAB
Lucas-Kanade-style iteration. That also gives a compiled, well-tested
inner loop for the most expensive part of this stage.

Simplifications compared with upstream:
- Each patch's affine transform is applied only to its own
  non-overlapping "core" region. A wider, overlapping "read" region is
  used only for the ECC fit, to give it more texture. PatchWarp instead
  blends overlapping patches.
- PatchWarp's iterative template warm-starting across session splits and
  its temporal outlier cleanup (median filtering across frames, rejecting
  sudden jumps) are not ported. Each (patch, frame) is fit independently,
  because the rigid pass already removes most of the large motion that
  warm-starting is meant to handle.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from ._concurrency import available_cpu_count
from .motion_correction import rigid_motion_correct

_DEFAULT_MAX_WORKERS = 32  # capped by available_cpu_count() below, so this only matters on a
# many-core machine. Each patch's ECC fit and warp (cv2.findTransformECC, cv2.warpAffine) releases the GIL while
# running C++ and shares no mutable state across frames. CNMF's process-pool _DEFAULT_MAX_WORKERS is kept small
# so workers do not oversubscribe their own BLAS thread pools, but there is no such risk here. On an 80-core
# machine, raising this from 8 to 32 cut the thread-pool stage of a 200-frame, 4x4-patch run from about 1.55 s
# to 0.55 s (about 2.8x), and 64 workers was slightly slower than 32 (scheduling and contention overhead).
# The output was bit-identical at every worker count, since each frame writes only its own array slice.


def _patch_ranges(size: int, n_patches: int, overlap_frac: float) -> list[tuple[int, int, int, int]]:
    """(core_start, core_end, read_start, read_end) per patch along one
    axis. ``core`` is the patch's own non-overlapping range, used to
    assemble the output. ``read`` is ``core`` widened on each side by
    ``overlap_frac`` times the core size (clamped to [0, size)) and is used
    for the ECC fit."""
    core_size = int(np.ceil(size / n_patches))
    overlap = int(np.ceil(overlap_frac * core_size))
    ranges = []
    for i in range(n_patches):
        core_start = i * core_size
        core_end = min(size, core_start + core_size)
        read_start = max(0, core_start - overlap)
        read_end = min(size, core_end + overlap)
        ranges.append((core_start, core_end, read_start, read_end))
    return ranges


def _fit_affine_ecc(
    template: np.ndarray, frame: np.ndarray, n_iterations: int, pyramid_levels: int
) -> tuple[np.ndarray, float]:
    """Affine warp aligning ``frame`` to ``template`` by ECC
    (cv2.findTransformECC), coarse to fine over ``pyramid_levels`` image
    pyramid levels (1 = no pyramid). Returns (2x3 warp matrix, final rho,
    the ECC correlation). If ECC fails at any level (e.g. a low-texture
    patch), returns the identity and rho=0.0. This matches
    ecc_patchwarp.m's warp_success handling, without its separate
    cross-frame cleanup pass."""
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, n_iterations, 1e-4)

    pyramid_t = [template]
    pyramid_f = [frame]
    for _ in range(pyramid_levels - 1):
        pyramid_t.append(cv2.pyrDown(pyramid_t[-1]))
        pyramid_f.append(cv2.pyrDown(pyramid_f[-1]))

    warp_matrix = np.eye(2, 3, dtype=np.float32)
    rho = 0.0
    for level in range(pyramid_levels - 1, -1, -1):
        try:
            rho, warp_matrix = cv2.findTransformECC(
                pyramid_t[level], pyramid_f[level], warp_matrix, cv2.MOTION_AFFINE, criteria
            )
        except cv2.error:
            return np.eye(2, 3, dtype=np.float32), 0.0
        if level > 0:
            warp_matrix[:, 2] *= 2.0  # translation doubles at the next finer level

    return warp_matrix, float(rho)


def _process_one_frame(
    frame: np.ndarray,
    template: np.ndarray,
    y_ranges: list[tuple[int, int, int, int]],
    x_ranges: list[tuple[int, int, int, int]],
    ecc_iterations: int,
    pyramid_levels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fits and applies every patch's affine warp for one frame. Returns
    (warped_frame, affine_matrices), where affine_matrices is
    (ny, nx, 2, 3)."""
    ny, nx = len(y_ranges), len(x_ranges)
    out_frame = frame.copy()
    matrices = np.zeros((ny, nx, 2, 3), dtype=np.float32)
    matrices[:, :, 0, 0] = 1.0
    matrices[:, :, 1, 1] = 1.0

    for i, (cy0, cy1, ry0, ry1) in enumerate(y_ranges):
        for j, (cx0, cx1, rx0, rx1) in enumerate(x_ranges):
            template_patch = template[ry0:ry1, rx0:rx1]
            frame_patch = frame[ry0:ry1, rx0:rx1]
            warp_matrix, _rho = _fit_affine_ecc(template_patch, frame_patch, ecc_iterations, pyramid_levels)
            matrices[i, j] = warp_matrix

            warped_patch = cv2.warpAffine(
                frame_patch,
                warp_matrix,
                (rx1 - rx0, ry1 - ry0),
                flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            core_y0, core_y1 = cy0 - ry0, cy0 - ry0 + (cy1 - cy0)
            core_x0, core_x1 = cx0 - rx0, cx0 - rx0 + (cx1 - cx0)
            out_frame[cy0:cy1, cx0:cx1] = warped_patch[core_y0:core_y1, core_x0:core_x1]

    return out_frame, matrices


def patchwarp_motion_correct(
    movie: np.ndarray,
    template: np.ndarray | None = None,
    grid_size: int = 4,
    overlap_frac: float = 0.1,
    rigid_max_shift: float = 15.0,
    rigid_n_iter: int = 1,
    ecc_iterations: int = 50,
    pyramid_levels: int = 1,
    max_workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PatchWarp-style two-stage correction: whole-frame rigid
    registration (rigid_motion_correct, with its starting template taken
    from all frames), then a separate affine fit (ECC) for each patch of a
    ``grid_size`` x ``grid_size`` grid of overlapping patches. The second
    stage corrects local distortion that the rigid stage cannot.

    ``movie`` is (H, W, T). Returns ``(registered_movie, affine_matrices,
    template, initial_template)``. ``affine_matrices`` is (T, n_patches_y,
    n_patches_x, 2, 3), the ECC warp for each patch and frame (identity
    where a patch's fit failed).

    Every frame is registered independently against the same
    rigid-corrected template, so frames run in parallel in a thread pool
    (OpenCV's C++ routines release the GIL). ``max_workers`` defaults to
    ``min(32, available_cpu_count())`` (see the _DEFAULT_MAX_WORKERS
    comment).
    """
    rigid_registered, _shifts, rigid_template, initial_template = rigid_motion_correct(
        movie, template=template, max_shift=rigid_max_shift, n_iter=rigid_n_iter, init_batch=movie.shape[-1]
    )

    H, W, T = rigid_registered.shape
    y_ranges = _patch_ranges(H, grid_size, overlap_frac)
    x_ranges = _patch_ranges(W, grid_size, overlap_frac)
    ny, nx = len(y_ranges), len(x_ranges)

    # cv2 needs float32 (findTransformECC and warpAffine do not take
    # float64). Each worker copies only its own frame to float32, instead
    # of keeping a second full-movie array alive for the whole thread-pool
    # stage.
    template_f32 = rigid_template.astype(np.float32)
    workers = max_workers if max_workers is not None else min(_DEFAULT_MAX_WORKERS, available_cpu_count())

    affine_matrices = np.zeros((T, ny, nx, 2, 3), dtype=np.float32)

    def _worker(t: int) -> tuple[int, np.ndarray, np.ndarray]:
        frame_f32 = rigid_registered[:, :, t].astype(np.float32)
        out_frame, matrices = _process_one_frame(
            frame_f32, template_f32, y_ranges, x_ranges, ecc_iterations, pyramid_levels
        )
        return t, out_frame, matrices

    # Results are written back into rigid_registered instead of a second
    # full-movie array. This is safe because frames are independent, and
    # each frame t is fully copied into frame_f32 before frame t is written
    # back, even with workers handling different frames at the same time.
    # Together with the per-frame conversion above, this means patchwarp
    # allocates no full-movie buffers beyond rigid_registered (measured),
    # with bit-identical output on real data.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for t, out_frame, matrices in pool.map(_worker, range(T)):
            rigid_registered[:, :, t] = out_frame
            affine_matrices[t] = matrices

    return rigid_registered, affine_matrices, rigid_template, initial_template
