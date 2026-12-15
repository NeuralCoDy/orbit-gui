"""Streaming (online) SEUDO. `realSEUDOfit(frame, state)` fits one frame at a
time against a growing set of cell profiles and detects and promotes new
cells as they appear. The offline solver (estimate.py) instead needs the
whole movie and a fixed, known cell set.

This is a new design informed by the realSEUDO C++/MATLAB repo, not a port of
it. That repo's per-frame loop was prototype code that calls a function it
never defines (find_still_rois_in, the candidate detector). By the user's
choice this version has low latency (a short consecutive-frames promotion
window instead of realSEUDO's up to 10 frames), returns a plain per-frame
activity value (no event journal or replay), and tiles large fields of view
per frame (realSEUDO's patch splitting was offline and needed the whole movie
in memory).

Ported into orbit-gui from /home/adam/GITrepos/SEUDO/python/seudo/streaming.py
(2026-08-31). orbit/roi_extraction_realseudo.py wraps it for the app
(real_seudo_source_extraction). Like estimate.py, this port has no
thread pool and no native_l_mode/native_nthreads/blob_spacing/n_jobs
options: every per-cell fit and per-tile detection runs one after another.
Other defaults come from the source repo's tuned run_realseudo_full_movie.py.
FitParams.use_native selects this project's own C++/FFTW solver (see
estimate.py), not the upstream one.

The known-cell fit reuses the offline solver's code directly:
_setup_cell_window, _solve_one_frame_cell and _cell_window_bounds
(estimate.py) and make_seudo_blob (blob.py).

Temporal averaging. FitParams.lookahead_frames (default 3) averages each
frame with the following frames, like realSEUDO's avg_frames. On real data
a 3-frame lookahead found more cells than a 3-frame trailing average
(ds_time). The cost is latency: realSEUDOfit returns None for the first
lookahead_frames-1 calls, and each FrameResult.frame_index lags the newest
input frame by lookahead_frames-1. StreamingState warns about this whenever
lookahead_frames > 1. Set lookahead_frames=1 for immediate results, with
optional causal trailing averaging over the last ds_time frames
(FitParams.ds_time, default 1 = off). The two are not combined.

Candidate detection has two stages, following the realSEUDO paper. Raw blobs
are detected on R1 (the residual after fitting known cells) and used to
advance existing candidate tracks by centroid matching
(_update_candidate_tracks). Each active track's current profile is then fit
to R1 with a second SEUDO solve and subtracted (_subtract_tracked_contributions)
to give R2. Only R2, which neither known cells nor tracked candidates
explain, is scanned for new candidates (_start_candidate_tracks).
"""

import math
import warnings
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import convolve2d

from . import _native
from .blob import make_seudo_blob, make_smoothing_kernel
from .estimate import _cell_window_bounds, _setup_cell_window, _solve_one_frame_cell, make_cached_blob_conv
from .solver import fista_nonneg_weighted_l1


@dataclass
class TilingConfig:
    """tile_shape=None (default): one tile spanning the whole frame. Tiling
    only splits the candidate-detection pass (see _tile_threshold_mask and
    _detect_in_tile). Known cells are always fit in their own windows,
    which _setup_cell_window builds independent of any grid."""
    tile_shape: tuple = None  # (tile_ht, tile_wd) or None
    overlap: int = 15         # halo pixels borrowed from neighboring tiles on each side

    def build_tiles(self, mov_y, mov_x):
        if self.tile_shape is None:
            core = (0, mov_y - 1, 0, mov_x - 1)
            return [Tile(core=core, halo=core)]

        tile_ht, tile_wd = self.tile_shape
        tiles = []
        for y0 in range(0, mov_y, tile_ht):
            y1 = min(mov_y, y0 + tile_ht) - 1
            for x0 in range(0, mov_x, tile_wd):
                x1 = min(mov_x, x0 + tile_wd) - 1
                core = (y0, y1, x0, x1)
                halo = (
                    max(0, y0 - self.overlap), min(mov_y - 1, y1 + self.overlap),
                    max(0, x0 - self.overlap), min(mov_x - 1, x1 + self.overlap),
                )
                tiles.append(Tile(core=core, halo=halo))
        return tiles


@dataclass
class Tile:
    core: tuple  # (y0, y1, x0, x1), inclusive, global frame coords
    halo: tuple  # (y0, y1, x0, x1), inclusive, core expanded by overlap and clamped


@dataclass
class DetectionParams:
    """Candidate-detection settings. Names and meanings follow realSEUDO's
    rois_params.m where they apply (min_roi_size, min_avg_px, mask_blur_rad),
    because that file is the closest specification of its detector, which
    was never implemented in that repo. The code itself is new, not a port.

    Detection thresholds the blob-convolved residual at cutoff_multiplier
    times the local noise level, dilates the mask by mask_blur_rad, and keeps
    connected components of at least min_roi_size pixels whose mean value
    passes min_avg_px. The default min_avg_px=-1.0 matches rois_params.m.

    blobify_radius: Gaussian radius of the kernel convolved with the
    residual before thresholding (see realSEUDOfit). It is separate from
    FitParams.blob_radius (the radius of the fit's blob basis), as in
    rois_params.m (blobify_rad=1.2, while demo.m fits with blobRadius=3).
    None (default) uses fit.blob_radius. rois_params.m's 1.2 found fewer
    cells on this project's demo movie (12 vs. 16 in the same 3000 frames),
    so it is likely tuned to a different cell size. Worth tuning per dataset.

    noise_grid_shape: (n_sections_y, n_sections_x). The noise level is
    estimated separately in each section of this grid and linearly
    interpolated between section centers into a full-resolution map, so one
    region with unusual background (uneven illumination, neuropil) does not
    shift detection everywhere else. This follows the realSEUDO paper's
    local noise estimate ("kriging procedure or a cheap approximation to a
    local median evaluated independently for each pixel"). (1, 1) (default)
    uses one value for the whole frame.

    max_roi_extent: reject a component whose bounding box has a longer side
    above this many pixels, since a real cell has a bounded size. On the
    demo movie, a real illumination gradient (the top-left quadrant is
    brighter) crossed threshold as one large region and was promoted as a
    large, wrongly shaped "cell". Extent is used instead of pixel count
    because an elongated cell can have many pixels while staying narrow in
    one dimension, whereas an illumination region is large in both.
    Rejected regions are quarantined for all later frames (see
    _quarantine_rejected_regions). None (default) disables the check. On the
    demo movie real cells reached ~31 px and the illumination regions were
    ~39-47 px, but that gap is dataset-specific, so benchmark before
    choosing a value.

    candidate_profile_threshold: fraction of the peak (0.0-1.0) below which
    pixels of a candidate's final profile are set to zero at promotion (the
    rel_threshold of _build_promoted_profile, used only by
    _promote_candidate). The per-frame detection mask can move by a pixel or
    two between frames because of noise near the threshold, and the union of
    those masks leaves a jagged, low-amplitude fringe. This threshold is not
    applied to the profile _subtract_tracked_contributions uses each frame:
    doing so lowered precision on real data, because the smaller footprint
    let new fragment candidates start at the track's edges. 0.0 (default)
    keeps every pixel.

    xtemp_smooth_sigma: standard deviation (pixels) of a Gaussian that
    smooths a candidate track's profile in _build_promoted_profile. Every
    use of a candidate ("Xtemp") profile goes through that function (the
    Eq. 8 merge check, R2 subtraction and the exclude mask each frame, and
    the final promoted profile), so this setting applies to all of them.
    None (default) means no smoothing. This differs from
    FitParams.spatial_denoise_radius, which smooths the input frame and so
    the residual that detection thresholds, and was found to create
    ROI-shaped candidates out of pure noise. xtemp_smooth_sigma smooths a
    profile only after it has been built from detected pixels, so it can
    soften edges or fill small gaps but cannot create a candidate where the
    detector found none.

    confirm_new_candidates: off (False) by default. The threshold-and-
    connected-components detector has no sparsity or nonnegativity
    regularization, unlike the SEUDO fit that produces every other reported
    weight. On pure noise at this dataset's residual level, the detector's
    equivalent of a reported activity was positive in ~41% of trials. When
    True, _confirm_candidate_via_blob_fit runs the regularized fit
    (fista_nonneg_weighted_l1 with blob columns only, since a new candidate
    has no profile yet) over the candidate's region before a track is
    created, and rejects the candidate if the fitted weight over its
    footprint is zero."""
    cutoff_multiplier: float = 4.0
    mask_blur_rad: int = 1
    min_roi_size: int = 50
    min_avg_px: float = -1.0  # <0: |min_avg_px| * local noise level; >=0: absolute threshold
    noise_grid_shape: tuple = (1, 1)
    blobify_radius: float = None
    max_roi_extent: int = None
    candidate_profile_threshold: float = 0.0  # see _build_promoted_profile's rel_threshold
    confirm_new_candidates: bool = False
    xtemp_smooth_sigma: float = None


@dataclass
class PromotionParams:
    """Candidate-track promotion settings.

    consecutive_frames_required=5 is short compared with realSEUDO (a
    5-frame forward buffer, avg_frames, followed by up to recent_frames=10
    frames before promotion), by the user's choice of low latency.
    max_track_gap=1 allows one missed frame without resetting a track's
    count. match_max_centroid_dist is the largest centroid distance
    (pixels) at which a raw blob is matched to a track.

    stability_frames: an extra promotion condition, off by default (0). The
    paper's Algorithm 1 (step 12) promotes a temporary profile once it has
    "not been updated in the last few frames", i.e. its shape is stable.
    consecutive_frames_required alone only measures repeated activity, and a
    track can reach it while its footprint is still growing (e.g. a cell
    whose signal is ramping up). When stability_frames > 0, a track also
    needs this many consecutive matched frames whose detected bounding box
    lies inside its running union bounding box.

    min_track_fit_ratio: a per-frame check on matches, off by default
    (0.0). Centroid matching (_update_candidate_tracks) only checks that a
    raw blob landed near the track's last centroid, not that it resembles
    the track, so a track can collect matches from unrelated nearby noise.
    Each active track's profile is already fit to R1 every frame
    (_subtract_tracked_contributions, giving weight phi'_t, the paper's
    Algorithm 1 step 18). When min_track_fit_ratio > 0, a match is undone
    (its history entry is dropped, consecutive_frames goes back by one, and
    the frame counts as a gap) whenever phi'_t <= min_track_fit_ratio times
    the local noise level at the track's centroid. Like
    DetectionParams.cutoff_multiplier, this compares against the noise level
    of the residual, and phi'_t is a coefficient on the raw (not
    blob-convolved) profile.

    eq8_merge_threshold / eq9_merge_threshold: k_temp in
    _should_merge_temp_profiles (Eq. 8, candidate-to-candidate merge when a
    track is created) and k_stab in _find_stable_merge_target and
    _try_stable_split (Eq. 9, merge or split against known cells at
    promotion). rois_params.m uses 0.75 for both (combine_near_min_common,
    combine_far_min_common). Here the default is 0.2: a lower value needs
    less overlap to treat two detections as the same cell. There is no
    separate spatial exclusion around known cells (a dilation radius for
    that was tried and benchmarked worse), so these merge checks are the
    main protection against duplicate detections of a known cell. At 0.75,
    a known cell's leftover residual kept starting new candidates on top
    of it, and the cell count grew for the whole movie (200+ on a
    10,000-frame recording), with time per frame growing as state.profiles
    grew. At 0.2 the count levels off (mostly by frame ~7500 of that run)."""
    consecutive_frames_required: int = 5
    max_track_gap: int = 1
    match_max_centroid_dist: float = 5.0
    min_track_fit_ratio: float = 0.0
    stability_frames: int = 0
    eq8_merge_threshold: float = 0.2
    eq9_merge_threshold: float = 0.2


@dataclass
class FitParams:
    """Fit settings, with the same meaning as the arguments of
    estimate_time_courses_with_seudo, plus:

    ds_time: width of a causal trailing moving average applied to each
    input frame before fitting and detection, like the offline ds_time.
    The average covers the current frame and up to ds_time-1 preceding
    ones (fewer during the first calls; never NaN-padded). It adds a lag
    of up to ds_time-1 frames before a new transient fully shows in the
    average. 1 (default) means no averaging. Used only when
    lookahead_frames is 1.

    lookahead_frames: width of a forward-looking average, matching
    realSEUDO's avg_frames. realSEUDOfit buffers input frames and reports
    on frame t once frame t+lookahead_frames-1 has arrived, using the
    average over those frames. Default 3: on this project's demo movie
    (3000 frames) it found 34/52 real cells vs. 32/52 for ds_time=3, at a
    similar false-positive rate. realSEUDOfit returns None for the first
    lookahead_frames-1 calls, and each FrameResult.frame_index lags the
    newest input frame by lookahead_frames-1 (StreamingState.__init__ warns
    about this). Set to 1 for an immediate result on every call.

    StreamingState sets sigma2_ds = sigma2 / n, where n is the number of
    frames averaged (lookahead_frames if > 1, otherwise ds_time), as the
    offline solver does with ds_time. Averaging n frames divides the
    per-pixel noise variance by about n, and the FISTA L1 weights assume
    sigma2 is the noise variance of the data being fit.

    spatial_denoise_radius: radius of a Gaussian that smooths the frame
    itself, after temporal averaging and before known-cell fitting and
    detection. None (default) means no smoothing. The realSEUDO paper (sec
    3.2) preprocesses each frame with "both a spatial Gaussian filter, as
    well as a running average of several sequential frames" before fitting
    known cells (Xstab). DetectionParams.blobify_radius is different: it
    smooths the residual for detection only. The kernel's entries sum to 1
    (blob.make_smoothing_kernel), which keeps the frame's mean intensity.
    It was found to create ROI-shaped candidates out of noise (see
    DetectionParams.xtemp_smooth_sigma), so benchmark before using it.

    use_native: use this project's compiled C++/FFTW FISTA solver (see
    estimate.py's module docstring), with bit-identical results and ~1.3x
    faster end to end on real data. Falls back to pure Python when
    seudo._native has not been built, so True (default) is always safe."""
    p: float = 1e-5
    sigma2: float = 0.01
    lambda_blob: float = 20.0
    blob_radius: float = 1.2
    lambda_prof: float = 0.0
    min_pix_for_inclusion: int = 1
    pad_space: int = 10
    use_com: bool = False
    solver_tol: float = 0.01
    solver_max_iter: int = 1000
    ds_time: int = 1
    lookahead_frames: int = 3
    spatial_denoise_radius: float = None
    use_native: bool = True


@dataclass
class FrameResult:
    frame_index: int
    activity: dict       # {cell_id: float}, every currently-known cell, including any promoted this frame
    new_cells: list       # cell_ids promoted this frame (subset of activity.keys())


@dataclass
class RawCandidate:
    centroid: tuple    # (y, x), float, global frame coords
    bbox: tuple         # (y0, y1, x0, x1), inclusive, global frame coords
    mask: np.ndarray     # local boolean mask, shape matches bbox


@dataclass
class CandidateTrack:
    centroid: tuple
    consecutive_frames: int
    gap: int
    history: list = field(default_factory=list)  # [(frame_index, bbox, mask, residual_crop), ...]
    union_bbox: tuple = None    # running union of every matched frame's detected bbox so far
    stable_frames: int = 0      # consecutive matched frames whose bbox added nothing new to union_bbox


def _bbox_overlap(a, b):
    ay0, ay1, ax0, ax1 = a
    by0, by1, bx0, bx1 = b
    return ay0 <= by1 and by0 <= ay1 and ax0 <= bx1 and bx0 <= ax1


def _bbox_contains(outer, inner):
    oy0, oy1, ox0, ox1 = outer
    iy0, iy1, ix0, ix1 = inner
    return oy0 <= iy0 and iy1 <= oy1 and ox0 <= ix0 and ix1 <= ox1


def _bbox_union(a, b):
    ay0, ay1, ax0, ax1 = a
    by0, by1, bx0, bx1 = b
    return min(ay0, by0), max(ay1, by1), min(ax0, bx0), max(ax1, bx1)


class StreamingState:
    """State carried across realSEUDOfit() calls: the growing cell profile
    set, a cached fit setup for each known cell, the quarantined-region mask
    (see _quarantine_rejected_regions), and candidate tracks not yet
    promoted. Modified in place so the growing profile array is not copied
    every frame."""

    def __init__(
        self, mov_shape, initial_profiles=None, zero_level=0.0,
        tiling=None, detection=None, promotion=None, fit=None,
    ):
        self.mov_y, self.mov_x = int(mov_shape[0]), int(mov_shape[1])
        self.zero_level = zero_level
        self.tiling = tiling or TilingConfig()
        self.detection = detection or DetectionParams()
        self.promotion = promotion or PromotionParams()
        self.fit = fit or FitParams()

        if initial_profiles is None:
            self.profiles = np.zeros((self.mov_y, self.mov_x, 0), dtype=float)
        else:
            self.profiles = np.array(initial_profiles, dtype=float)
            if self.profiles.shape[:2] != (self.mov_y, self.mov_x):
                raise ValueError(
                    f'initial_profiles shape {self.profiles.shape[:2]} does not match '
                    f'mov_shape {(self.mov_y, self.mov_x)}'
                )

        self.one_blob = make_seudo_blob(self.fit.blob_radius)
        # use_native is False when seudo._native has not been built, and the
        # pure-Python solver is used instead.
        self.use_native = self.fit.use_native and _native.NATIVE_AVAILABLE
        blobify_radius = self.detection.blobify_radius
        if blobify_radius is None:
            blobify_radius = self.fit.blob_radius
        self.detect_blob = make_seudo_blob(blobify_radius)
        # detect_blob and the whole-frame (mov_y, mov_x) shape never change
        # during a run, so one cached-kernel convolution (native when
        # available) serves every detection pass (see make_cached_blob_conv).
        # The plain convolve2d it replaced was ~25% of total time on a real run.
        self.detect_blob_conv = (
            _native.make_native_blob_conv(self.detect_blob, self.mov_y, self.mov_x).convolve if self.use_native
            else make_cached_blob_conv(self.detect_blob, (self.mov_y, self.mov_x))
        )
        self.denoise_kernel = (
            make_smoothing_kernel(self.fit.spatial_denoise_radius)
            if self.fit.spatial_denoise_radius is not None else None
        )
        if self.fit.lookahead_frames > 1:
            self.sigma2_ds = self.fit.sigma2 / self.fit.lookahead_frames
            warnings.warn(
                f'StreamingState defaults to a {self.fit.lookahead_frames}-frame lookahead buffer '
                f'(FitParams.lookahead_frames={self.fit.lookahead_frames}): realSEUDOfit() will return '
                f'None for the first {self.fit.lookahead_frames - 1} call(s) (not enough future context '
                f'yet), and every returned FrameResult.frame_index lags the most recently fed frame by '
                f'{self.fit.lookahead_frames - 1} frame(s). This trades a small, bounded latency for '
                f'measurably better real-data detection quality (see FitParams.lookahead_frames\' '
                f'docstring). Pass fit=FitParams(lookahead_frames=1) for the original strictly-causal, '
                f'zero-added-latency behavior (immediate per-call results, never None).',
                UserWarning, stacklevel=2,
            )
        else:
            self.sigma2_ds = self.fit.sigma2 / max(1, self.fit.ds_time)
        self._frame_buffer = deque(maxlen=max(1, self.fit.ds_time))
        self._lookahead_buffer = deque()
        self.frame_index = 0
        self.first_detected_frame = {}
        self._cell_setups = {}
        # (n_y, n_x) -> native BlobConv, shared by every cell and setup rebuild
        # with that window size (see _setup_cell_window).
        self._native_blob_conv_cache: dict = {}
        # cell_id -> the last solve's final Lipschitz estimate L, passed back
        # in as that cell's next l0 (see _solve_one_frame_cell). Keyed by cell,
        # not window size, because each cell's rois_scaled and so its
        # Lipschitz constant differ. On real data this removed over half of all
        # forward-operator evaluations. Cleared when a cell's setup is rebuilt
        # (_add_cell_setup), since the operator may have changed.
        self._cell_L: dict = {}
        self.rejected_region_mask = np.zeros((self.mov_y, self.mov_x), dtype=bool)
        self.candidate_tracks = {}
        # track_id -> last solve's final L, as _cell_L but for candidate
        # tracks (see _subtract_tracked_contributions).
        self._track_L: dict = {}
        self._next_track_id = 0

        self.tiles = self.tiling.build_tiles(self.mov_y, self.mov_x)

        for cell_id in range(self.profiles.shape[2]):
            self.first_detected_frame[cell_id] = None
            y0, y1, x0, x1 = _cell_window_bounds(
                self.profiles[:, :, cell_id], self.fit.pad_space, self.mov_y, self.mov_x, self.fit.use_com)
            _add_cell_setup(self, cell_id, y0, y1, x0, x1)

    def close(self):
        """No-op, kept for API and context-manager compatibility. This port
        has no thread pool to shut down."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def _add_cell_setup(state, cell_id, y0, y1, x0, x1):
    setup = _setup_cell_window(
        state.profiles, cell_id, y0, y1, x0, x1, state.fit.min_pix_for_inclusion,
        state.fit.lambda_prof, state.fit.lambda_blob, state.sigma2_ds, state.fit.p, state.one_blob,
        state.use_native, state._native_blob_conv_cache,
    )
    setup['y0'], setup['y1'], setup['x0'], setup['x1'] = y0, y1, x0, x1
    state._cell_setups[cell_id] = setup
    # A rebuilt setup can have a different operator (a new window, or a
    # different set of overlapping profiles), so drop the cached L.
    state._cell_L.pop(cell_id, None)


def _invalidate_overlapping_setups(state, new_id, y0, y1, x0, x1):
    new_bbox = (y0, y1, x0, x1)
    for cell_id, setup in list(state._cell_setups.items()):
        if cell_id == new_id:
            continue
        cell_bbox = (setup['y0'], setup['y1'], setup['x0'], setup['x1'])
        if _bbox_overlap(new_bbox, cell_bbox):
            _add_cell_setup(state, cell_id, *cell_bbox)


def _quarantine_rejected_regions(state, rejected_bboxes):
    """Permanently exclude regions rejected as too large to be a cell (see
    DetectionParams.max_roi_extent) from all later detection. Without this,
    such a region is detected and rejected again every frame, and on real
    data it could break into several smaller spurious detections under the
    size limit. Applied after the current frame's detection, so it takes
    effect from the next frame.

    There is no decay or re-evaluation: a large one-off event (e.g. two
    cells briefly appearing as one oversized blob in a noisy frame) is
    quarantined as permanently as a static illumination artifact."""
    for y0, y1, x0, x1 in rejected_bboxes:
        state.rejected_region_mask[y0:y1 + 1, x0:x1 + 1] = True


def _estimate_noise_level(residual, scale):
    """Noise level as median(residual) - min(residual), with a floor of
    100 * machine epsilon * scale. `scale` should be the size of the data
    being fit (realSEUDOfit passes max |avg_frame|), not of the residual: a
    residual that is almost fully explained is itself at rounding-error
    level, so a floor relative to it would not rise above that error.
    Without the floor, cutoff_multiplier * ~0 is a threshold that rounding
    error can cross. This once produced a near-zero candidate profile whose
    zero-norm column crashed the solver in _subtract_tracked_contributions.
    The factor of 100 covers rounding accumulated through np.linalg.solve
    and is far below any real noise level."""
    level = float(np.median(residual) - np.min(residual))
    eps_floor = 100 * np.finfo(residual.dtype).eps * scale
    return max(level, eps_floor)


def _estimate_noise_map(residual, grid_shape, scale):
    """Spatially varying noise level. Splits the frame into a
    grid_shape = (n_sections_y, n_sections_x) grid, applies
    _estimate_noise_level to each section, and linearly interpolates between
    section centers (extrapolating at the edges) to a full-resolution map.
    grid_shape=(1, 1) returns the single whole-frame value at every pixel.
    scale: see _estimate_noise_level."""
    mov_y, mov_x = residual.shape
    n_y, n_x = grid_shape

    if n_y == 1 and n_x == 1:
        return np.full((mov_y, mov_x), _estimate_noise_level(residual, scale))

    y_edges = np.linspace(0, mov_y, n_y + 1).astype(int)
    x_edges = np.linspace(0, mov_x, n_x + 1).astype(int)
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2.0
    x_centers = (x_edges[:-1] + x_edges[1:]) / 2.0

    coarse = np.empty((n_y, n_x))
    for i in range(n_y):
        for j in range(n_x):
            section = residual[y_edges[i]:y_edges[i + 1], x_edges[j]:x_edges[j + 1]]
            coarse[i, j] = _estimate_noise_level(section, scale)

    interp = RegularGridInterpolator((y_centers, x_centers), coarse, method='linear',
                                      bounds_error=False, fill_value=None)
    yy, xx = np.mgrid[0:mov_y, 0:mov_x]
    points = np.stack([yy.ravel(), xx.ravel()], axis=-1)
    return interp(points).reshape(mov_y, mov_x)


def _tile_threshold_mask(smoothed, noise_map, tile, exclude_mask, detection):
    """Fast first step of tile detection: crop the tile's halo, threshold at
    cutoff_multiplier times the noise map, and remove excluded pixels.
    Returns (crop, noise_crop, mask) if any pixel passes, else None, so the
    caller can skip the slower _detect_in_tile for that tile. Skipping does
    not change the result, since _detect_in_tile would find nothing there."""
    hy0, hy1, hx0, hx1 = tile.halo
    crop = smoothed[hy0:hy1 + 1, hx0:hx1 + 1]
    noise_crop = noise_map[hy0:hy1 + 1, hx0:hx1 + 1]
    excl = exclude_mask[hy0:hy1 + 1, hx0:hx1 + 1]

    cutoff = detection.cutoff_multiplier * noise_crop
    mask = (crop > cutoff) & ~excl

    return (crop, noise_crop, mask) if mask.any() else None


def _detect_in_tile(crop, noise_crop, mask, tile, detection):
    """Slower second step of tile detection: dilate the mask, label connected
    components, and filter them by size, extent and mean brightness. Only
    called for tiles where _tile_threshold_mask found some pixel.

    Returns (candidates, rejected_bboxes). rejected_bboxes (global
    coordinates) are only the components that failed the max_roi_extent
    check. Components failing min_roi_size or min_avg_px, or whose centroid
    belongs to another tile, are not quarantined, since they may still be
    cells. realSEUDOfit adds rejected_bboxes to the quarantine mask."""
    hy0, _hy1, hx0, _hx1 = tile.halo
    cy0, cy1, cx0, cx1 = tile.core

    if detection.mask_blur_rad > 0:
        r = detection.mask_blur_rad
        structure = np.ones((2 * r + 1, 2 * r + 1), dtype=bool)
        mask = ndimage.binary_dilation(mask, structure=structure)

    labeled, n = ndimage.label(mask)

    candidates = []
    rejected_bboxes = []
    for label_id in range(1, n + 1):
        comp_mask = labeled == label_id
        size = int(comp_mask.sum())
        if size < detection.min_roi_size:
            continue

        ys, xs = np.nonzero(comp_mask)
        ly0, ly1, lx0, lx1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())

        # Reject components too large to be a cell (see
        # DetectionParams.max_roi_extent).
        if detection.max_roi_extent is not None and max(ly1 - ly0 + 1, lx1 - lx0 + 1) > detection.max_roi_extent:
            rejected_bboxes.append((ly0 + hy0, ly1 + hy0, lx0 + hx0, lx1 + hx0))
            continue

        # Mean noise level over this component, which differs between
        # components when noise_grid_shape > (1, 1).
        local_noise = float(noise_crop[comp_mask].mean())
        avg_thresh = (abs(detection.min_avg_px) * local_noise if detection.min_avg_px < 0
                      else detection.min_avg_px)
        if float(crop[comp_mask].mean()) < avg_thresh:
            continue

        centroid_global = (float(ys.mean()) + hy0, float(xs.mean()) + hx0)

        # Keep only if the centroid's pixel lies in this tile's core, so each
        # component is counted by exactly one tile. Round first: comparing the
        # float centroid to the integer bounds leaves gaps between tiles
        # (e.g. 19.96 satisfies neither "<= 19" nor ">= 20").
        centroid_px = (round(centroid_global[0]), round(centroid_global[1]))
        if not (cy0 <= centroid_px[0] <= cy1 and cx0 <= centroid_px[1] <= cx1):
            continue

        bbox_global = (ly0 + hy0, ly1 + hy0, lx0 + hx0, lx1 + hx0)
        local_mask = comp_mask[ly0:ly1 + 1, lx0:lx1 + 1]

        candidates.append(RawCandidate(centroid=centroid_global, bbox=bbox_global, mask=local_mask))

    return candidates, rejected_bboxes


def _run_tile_detection(state, smoothed, noise_map, exclude_mask):
    """Run _tile_threshold_mask over every tile, then _detect_in_tile on the
    tiles with any pixel above threshold. Called on R1 (to match existing
    tracks) and, when tracks exist, on R2 (to find new candidates); see
    realSEUDOfit. Returns (raw_candidates, rejected_bboxes)."""
    non_blank_tiles = []
    for tile in state.tiles:
        hit = _tile_threshold_mask(smoothed, noise_map, tile, exclude_mask, state.detection)
        if hit is not None:
            non_blank_tiles.append((tile, hit))

    raw_candidates = []
    rejected_bboxes = []
    for tile, (crop, noise_crop, mask) in non_blank_tiles:
        cands, rejected = _detect_in_tile(crop, noise_crop, mask, tile, state.detection)
        raw_candidates.extend(cands)
        rejected_bboxes.extend(rejected)

    return raw_candidates, rejected_bboxes


def _update_candidate_tracks(state, raw_candidates, residual, frame_index):
    """Match this frame's raw candidates (detected on R1, the residual after
    known-cell fitting) to existing tracks, closest centroid pairs first,
    within match_max_centroid_dist. Matched tracks advance; unmatched tracks
    gain a gap and are dropped once the gap exceeds max_track_gap. Unmatched
    candidates do not start tracks here: _start_candidate_tracks does that
    using candidates detected on R2, where active tracks have already been
    subtracted, so a followed track does not start a duplicate.

    Returns the set of track_ids matched this frame (see
    _revert_low_signal_matches, which may undo some of them)."""
    pairs = []
    for track_id, track in state.candidate_tracks.items():
        for raw_idx, cand in enumerate(raw_candidates):
            d = math.hypot(track.centroid[0] - cand.centroid[0], track.centroid[1] - cand.centroid[1])
            if d <= state.promotion.match_max_centroid_dist:
                pairs.append((d, track_id, raw_idx))
    pairs.sort(key=lambda p: p[0])

    assigned_tracks, assigned_raw = set(), set()
    cap = state.promotion.consecutive_frames_required

    for _d, track_id, raw_idx in pairs:
        if track_id in assigned_tracks or raw_idx in assigned_raw:
            continue
        assigned_tracks.add(track_id)
        assigned_raw.add(raw_idx)

        track = state.candidate_tracks[track_id]
        cand = raw_candidates[raw_idx]
        track.centroid = cand.centroid
        track.consecutive_frames += 1
        track.gap = 0
        y0, y1, x0, x1 = cand.bbox
        track.history.append((frame_index, cand.bbox, cand.mask, residual[y0:y1 + 1, x0:x1 + 1]))
        if len(track.history) > cap:
            track.history.pop(0)

        # Shape stability for PromotionParams.stability_frames (paper
        # Algorithm 1 step 12): did this detection extend the track's union
        # bounding box?
        if track.union_bbox is None or not _bbox_contains(track.union_bbox, cand.bbox):
            track.union_bbox = cand.bbox if track.union_bbox is None else _bbox_union(track.union_bbox, cand.bbox)
            track.stable_frames = 0
        else:
            track.stable_frames += 1

    for track_id in list(state.candidate_tracks.keys()):
        if track_id not in assigned_tracks:
            track = state.candidate_tracks[track_id]
            track.gap += 1
            if track.gap > state.promotion.max_track_gap:
                del state.candidate_tracks[track_id]
                state._track_L.pop(track_id, None)
            # else: gap allowed; consecutive_frames is kept, not reset

    return assigned_tracks


def _subtract_tracked_contributions(state, residual):
    """Stage 1 of two-stage candidate detection. Fit every active track's
    current profile (built from its history by _build_promoted_profile) to
    `residual` (R1) with a SEUDO solve in the track's window, and subtract
    what it explains to give R2. Following the realSEUDO paper, only R2 is
    scanned for new candidates (_start_candidate_tracks), so a tracked
    candidate's own signal is not taken as a second, new one nearby.
    Centroid matching (_update_candidate_tracks) still advances the tracks.

    All tracks' profiles are stacked and passed to _setup_cell_window
    together, as state.profiles is for known cells, so any other track that
    overlaps a track's window is fit jointly with it. Fitting each track
    alone let two nearby tracks each explain the same residual.

    Returns (residual2, exclude_mask, track_footprints, track_weights).
    exclude_mask is the union of every track's footprint, whatever its
    weight this frame, so a track's area never starts a duplicate track even
    when its fit is weak. track_footprints is [(track_id, tight_mask,
    tight_bbox), ...], the mask and bounding box of each built profile
    without the fit-window padding, reused by _start_candidate_tracks for
    the Eq. 8 merge check. track_weights is {track_id: phi'_t}, each
    track's fitted weight on R1 (the paper's Algorithm 1 step 18), used by
    _revert_low_signal_matches."""
    residual2 = residual.copy()
    exclude_mask = np.zeros((state.mov_y, state.mov_x), dtype=bool)
    track_footprints = []
    track_weights = {}

    # Not thresholded (rel_threshold stays 0.0), unlike in _promote_candidate.
    # R2 subtraction and the exclude mask need the track's full footprint;
    # with candidate_profile_threshold applied here, precision dropped on
    # real data because new fragment candidates started at the track's edges.
    track_ids = list(state.candidate_tracks.keys())
    built = [_build_promoted_profile(state.candidate_tracks[tid], (state.mov_y, state.mov_x),
                                      smooth_sigma=state.detection.xtemp_smooth_sigma)
             for tid in track_ids]
    combined_profiles = np.stack([profile for profile, _bbox in built], axis=2)

    for i, track_id in enumerate(track_ids):
        profile = combined_profiles[:, :, i]
        tby0, tby1, tbx0, tbx1 = built[i][1]
        tight_mask = profile[tby0:tby1 + 1, tbx0:tbx1 + 1] > 0
        track_footprints.append((track_id, tight_mask, built[i][1]))

        y0, y1, x0, x1 = _cell_window_bounds(profile, state.fit.pad_space, state.mov_y, state.mov_x, state.fit.use_com)
        footprint = profile[y0:y1 + 1, x0:x1 + 1] > 0

        setup = _setup_cell_window(
            combined_profiles, i, y0, y1, x0, x1, state.fit.min_pix_for_inclusion,
            state.fit.lambda_prof, state.fit.lambda_blob, state.sigma2_ds, state.fit.p, state.one_blob,
            state.use_native, state._native_blob_conv_cache,
        )
        this_residual = residual[y0:y1 + 1, x0:x1 + 1].ravel()
        # Pass L along per track, as _fit_cell does per cell. The gain is
        # smaller because a track's profile (and so its operator) still
        # changes before promotion, but a stale L only costs extra
        # backtracking steps, never accuracy.
        _tc_lsq, fit_fancy, _fit_x, _lsq_cost, _bob_cost, l_final = _solve_one_frame_cell(
            this_residual, setup['rois'], setup['rois_scaled'], setup['lambdas'], setup['norm_factors'],
            setup['k1'], setup['k2'], setup['n_y'], setup['n_x'], setup['blob_conv'], setup['operators'],
            state.fit.solver_tol, state.fit.solver_max_iter, setup['native_blob_conv'],
            state._track_L.get(track_id, 1.0),
        )
        state._track_L[track_id] = l_final
        weight = float(fit_fancy[setup['cell_index_within']])
        track_weights[track_id] = weight
        if weight > 0:
            residual2[y0:y1 + 1, x0:x1 + 1] -= profile[y0:y1 + 1, x0:x1 + 1] * weight

        exclude_mask[y0:y1 + 1, x0:x1 + 1] |= footprint

    return residual2, exclude_mask, track_footprints, track_weights


def _revert_low_signal_matches(state, matched_track_ids, track_weights, noise_map):
    """Per-frame check for PromotionParams.min_track_fit_ratio. A track that
    _update_candidate_tracks matched this frame (by centroid only) has the
    match undone when its fitted weight on R1 (track_weights, phi'_t) is at
    or below min_track_fit_ratio times the noise level at its centroid. The
    match is undone by dropping the newest history entry, reducing
    consecutive_frames by one and adding one to gap; the track is dropped
    if gap now exceeds max_track_gap. This differs from an ordinary missed
    frame, which keeps consecutive_frames, and union_bbox and stable_frames
    are not rolled back.

    Runs after _subtract_tracked_contributions, so a reverted track has
    already contributed to this frame's residual2, exclude_mask and
    track_footprints."""
    ratio = state.promotion.min_track_fit_ratio
    if ratio <= 0:
        return
    for track_id in matched_track_ids:
        track = state.candidate_tracks.get(track_id)
        if track is None or track_id not in track_weights:
            continue
        cy = int(round(track.centroid[0]))
        cx = int(round(track.centroid[1]))
        cy = min(max(cy, 0), state.mov_y - 1)
        cx = min(max(cx, 0), state.mov_x - 1)
        local_noise = float(noise_map[cy, cx])

        if track_weights[track_id] <= ratio * local_noise:
            if track.history:
                track.history.pop()
            track.consecutive_frames = max(0, track.consecutive_frames - 1)
            track.gap += 1
            if track.gap > state.promotion.max_track_gap:
                del state.candidate_tracks[track_id]
                state._track_L.pop(track_id, None)


def _should_merge_temp_profiles(mask_a, bbox_a, mask_b, bbox_b, k_temp=0.75):
    """realSEUDO paper Eq. 8 (sec 3.2): merge condition for two candidate
    ("temporary") profiles. Two profiles are treated as the same cell when
    they match closely or one lies mostly inside the other (only a sliver
    about the size of its perimeter outside). A plain overlap test would
    also merge two adjacent cells.

    P1, P2: pixel counts. U1, U2: pixels not shared. C: shared pixel count.
    B1, B2: bounding-box perimeters.
        U1 <= B1*0.5  or  U2 <= B2*0.5  or  C >= k_temp * min(P1, P2)

    mask_a and mask_b are local boolean masks with the shape of bbox_a and
    bbox_b (the RawCandidate convention). Bounding boxes are
    (y0, y1, x0, x1), inclusive, in global frame coordinates. Returns False
    if the masks share no pixels."""
    ay0, ay1, ax0, ax1 = bbox_a
    by0, by1, bx0, bx1 = bbox_b

    iy0, iy1 = max(ay0, by0), min(ay1, by1)
    ix0, ix1 = max(ax0, bx0), min(ax1, bx1)
    if iy0 > iy1 or ix0 > ix1:
        return False  # bounding boxes do not overlap

    sub_a = mask_a[iy0 - ay0:iy1 - ay0 + 1, ix0 - ax0:ix1 - ax0 + 1]
    sub_b = mask_b[iy0 - by0:iy1 - by0 + 1, ix0 - bx0:ix1 - bx0 + 1]
    c = int(np.logical_and(sub_a, sub_b).sum())
    if c == 0:
        return False

    p1, p2 = int(mask_a.sum()), int(mask_b.sum())
    u1, u2 = p1 - c, p2 - c
    b1 = 2 * ((ay1 - ay0 + 1) + (ax1 - ax0 + 1))
    b2 = 2 * ((by1 - by0 + 1) + (bx1 - bx0 + 1))

    return u1 <= b1 * 0.5 or u2 <= b2 * 0.5 or c >= k_temp * min(p1, p2)


def _confirm_candidate_via_blob_fit(state, cand, residual):
    """See DetectionParams.confirm_new_candidates. Runs the nonnegative,
    L1-penalized SEUDO fit with blob columns only (a new candidate has no
    profile yet) over the candidate's region. Returns True only if the
    fitted weights summed over the candidate's detected footprint are
    positive, i.e. the same lambda_blob/sigma2 regularization used for every
    reported weight also finds structure there.

    The window is padded by the blob kernel's half-width so the convolution
    sees real data at the candidate's edges instead of zero padding. A/At
    use make_cached_blob_conv, as in estimate.py."""
    y0, y1, x0, x1 = cand.bbox
    r = state.one_blob.shape[0] // 2
    py0, py1 = max(0, y0 - r), min(state.mov_y - 1, y1 + r)
    px0, px1 = max(0, x0 - r), min(state.mov_x - 1, x1 + r)
    window = residual[py0:py1 + 1, px0:px1 + 1]
    win_y, win_x = window.shape

    lam_scalar = 2 * state.sigma2_ds * state.fit.lambda_blob
    lam = np.full(win_y * win_x, lam_scalar)
    blob_conv = make_cached_blob_conv(state.one_blob, (win_y, win_x))

    def A(z):
        return blob_conv(z.reshape(win_y, win_x)).ravel()

    def At(v):
        return blob_conv(v.reshape(win_y, win_x)).ravel()

    x0_vec = np.zeros(win_y * win_x)
    weights, _n_iter, _l_final = fista_nonneg_weighted_l1(
        A, At, window.ravel(), lam, x0_vec,
        tol=state.fit.solver_tol, max_iter=state.fit.solver_max_iter,
    )
    weights = weights.reshape(win_y, win_x)

    oy0, ox0 = y0 - py0, x0 - px0
    h, w = cand.mask.shape
    footprint_weight = weights[oy0:oy0 + h, ox0:ox0 + w][cand.mask]
    return bool(footprint_weight.sum() > 0)


def _start_candidate_tracks(state, raw_candidates, residual, frame_index, track_footprints):
    """Stage 2 of two-stage candidate detection: start tracks from raw
    candidates detected on R2 (see _subtract_tracked_contributions). R2
    already excludes every active track's footprint, but as a second check
    each candidate first goes through the paper's Eq. 8 merge test
    (_should_merge_temp_profiles) against every track's tight footprint. A
    candidate that is leftover residual of an existing track is dropped
    without changing any state. If DetectionParams.confirm_new_candidates is
    on, a candidate is also dropped when the regularized SEUDO fit finds no
    weight on it (_confirm_candidate_via_blob_fit), since the threshold
    detector itself has no regularization."""
    for cand in raw_candidates:
        if any(_should_merge_temp_profiles(cand.mask, cand.bbox, mask, bbox, k_temp=state.promotion.eq8_merge_threshold)
               for _tid, mask, bbox in track_footprints):
            continue
        if state.detection.confirm_new_candidates and not _confirm_candidate_via_blob_fit(state, cand, residual):
            continue

        track_id = state._next_track_id
        state._next_track_id += 1
        y0, y1, x0, x1 = cand.bbox
        state.candidate_tracks[track_id] = CandidateTrack(
            centroid=cand.centroid, consecutive_frames=1, gap=0,
            history=[(frame_index, cand.bbox, cand.mask, residual[y0:y1 + 1, x0:x1 + 1])],
            union_bbox=cand.bbox, stable_frames=0,
        )


def _build_promoted_profile(track, mov_shape, rel_threshold=0.0, smooth_sigma=None):
    """Build a track's profile: the mean of its residual crops (negative
    values clipped to 0) over its history, set to zero outside the union of
    its detected masks, then divided by its peak value. The bounding box is
    the union over history, so a growing or shifting candidate is handled.
    Returns (profile, bbox): a full-frame profile and its inclusive bounding
    box, clipped to the movie.

    smooth_sigma (see DetectionParams.xtemp_smooth_sigma): standard
    deviation (pixels) of a Gaussian applied to the mean after masking and
    before dividing by the peak. None or 0 (default): no smoothing. When
    set, the array is first padded by the kernel radius on every side,
    because convolve2d(mode='same') keeps the input shape and could
    otherwise not spread values past the bounding box.

    rel_threshold (see DetectionParams.candidate_profile_threshold): after
    dividing by the peak, set pixels below this fraction of the peak to
    zero. A pixel that passed the detection threshold in only one of
    several frames (noise near the threshold) ends up at a low fraction of
    the peak after averaging. 0.0 (default) keeps every pixel.

    Dividing by the peak keeps the profile a pure shape, with amplitude in
    the fitted coefficient, as for externally supplied profiles. The solve
    itself does not depend on profile scale (_setup_cell_window divides each
    profile by its L2 norm and undoes it afterward), but without this step
    the profile would include the pixel intensity during promotion, and the
    fitted activity of a steady signal would be ~1.0 instead of its
    amplitude. A promoted cell's activity is therefore comparable to a
    known cell's."""
    y0 = min(b[0] for _, b, _, _ in track.history)
    y1 = max(b[1] for _, b, _, _ in track.history)
    x0 = min(b[2] for _, b, _, _ in track.history)
    x1 = max(b[3] for _, b, _, _ in track.history)

    kernel = make_smoothing_kernel(smooth_sigma) if smooth_sigma else None
    pad = kernel.shape[0] // 2 if kernel is not None else 0

    acc = np.zeros((y1 - y0 + 1 + 2 * pad, x1 - x0 + 1 + 2 * pad))
    count = np.zeros_like(acc)
    mask_union = np.zeros(acc.shape, dtype=bool)

    for _frame_idx, bbox, local_mask, local_crop in track.history:
        by0, _by1, bx0, _bx1 = bbox
        oy0, ox0 = by0 - y0 + pad, bx0 - x0 + pad
        h, w = local_crop.shape
        acc[oy0:oy0 + h, ox0:ox0 + w] += np.clip(local_crop, 0.0, None)
        count[oy0:oy0 + h, ox0:ox0 + w] += 1
        mask_union[oy0:oy0 + h, ox0:ox0 + w] |= local_mask

    avg = np.divide(acc, count, out=np.zeros_like(acc), where=count > 0)
    avg[~mask_union] = 0.0
    if kernel is not None:
        avg = convolve2d(avg, kernel, mode='same')
    peak = avg.max()
    if peak > 0:
        avg = avg / peak
    if rel_threshold > 0:
        avg[avg < rel_threshold] = 0.0

    # avg spans (y0-pad, y1+pad) x (x0-pad, x1+pad). Clip to the movie
    # (no change when pad=0, since candidate boxes lie inside the movie).
    py0, py1, px0, px1 = y0 - pad, y1 + pad, x0 - pad, x1 + pad
    cy0, cy1 = max(0, py0), min(mov_shape[0] - 1, py1)
    cx0, cx1 = max(0, px0), min(mov_shape[1] - 1, px1)
    sy0, sx0 = cy0 - py0, cx0 - px0

    profile = np.zeros(mov_shape[:2])
    profile[cy0:cy1 + 1, cx0:cx1 + 1] = avg[sy0:sy0 + (cy1 - cy0 + 1), sx0:sx0 + (cx1 - cx0 + 1)]
    return profile, (cy0, cy1, cx0, cx1)


def _eq9_containment_ratios(profile_a, profile_b):
    """realSEUDO paper Eq. 9 (sec 3.2): containment ratios between two
    profiles, computed when a candidate is about to be promoted (Algorithm 1
    step 14: "merge the moved profile with existing Xstab profiles").
    alpha_AB = <A,B>/<A,A> is the least-squares scale fitting A's whole
    shape to B. beta_AB is the same fit using only the part of A that
    overlaps B (the paper describes it as relative brightness in the shared
    area). rho_AB = alpha_AB / beta_AB is close to 1 when fitting A's whole
    shape gives about the same answer as fitting only its overlap, i.e. A
    lies almost entirely within B. rho_BA is defined the same way. Returns
    (rho_AB, rho_BA), or (0.0, 0.0) if the profiles do not overlap."""
    overlap = (profile_a > 0) & (profile_b > 0)
    if not overlap.any():
        return 0.0, 0.0

    dot_ab = float(np.sum(profile_a * profile_b))
    dot_aa = float(np.sum(profile_a * profile_a))
    dot_bb = float(np.sum(profile_b * profile_b))
    alpha_ab = dot_ab / dot_aa if dot_aa > 0 else 0.0
    alpha_ba = dot_ab / dot_bb if dot_bb > 0 else 0.0

    a_ol = np.where(overlap, profile_a, 0.0)
    b_ol = np.where(overlap, profile_b, 0.0)
    dot_aol_aol = float(np.sum(a_ol * a_ol))
    dot_bol_bol = float(np.sum(b_ol * b_ol))
    dot_aol_b = float(np.sum(a_ol * profile_b))
    dot_bol_a = float(np.sum(b_ol * profile_a))
    beta_ab = dot_aol_b / dot_aol_aol if dot_aol_aol > 0 else 0.0
    beta_ba = dot_bol_a / dot_bol_bol if dot_bol_bol > 0 else 0.0

    rho_ab = alpha_ab / beta_ab if beta_ab != 0 else 0.0
    rho_ba = alpha_ba / beta_ba if beta_ba != 0 else 0.0
    return rho_ab, rho_ba


def _find_stable_merge_target(state, profile, k_stab=0.75):
    """Merge half of Eq. 9 (the split half is _try_stable_split). Compares
    `profile` (a candidate about to be promoted) with every known cell and
    returns the first cell_id for which both containment ratios are at least
    k_stab, meaning the two are the same cell. Returns None if there is
    none. (A split is when only one ratio passes.) The default k_stab=0.75
    is rois_params.m's combine_far_min_common; _promote_candidate passes
    PromotionParams.eq9_merge_threshold."""
    for cell_id in range(state.profiles.shape[2]):
        rho_ab, rho_ba = _eq9_containment_ratios(profile, state.profiles[:, :, cell_id])
        if rho_ab >= k_stab and rho_ba >= k_stab:
            return cell_id
    return None


def _brightness_scale(inner, outer):
    """Least-squares coefficient scaling `inner` to match `outer` on their
    overlap (the beta of Eq. 9). The split checks need this brightness
    ratio itself, not rho."""
    overlap = (inner > 0) & (outer > 0)
    inner_ol = np.where(overlap, inner, 0.0)
    denom = float(np.sum(inner_ol * inner_ol))
    if denom == 0:
        return 0.0
    return float(np.sum(inner_ol * outer)) / denom


def _try_stable_split(profile_a, profile_b, k_stab=0.75,
                       max_brightness_ratio=2.0, max_symmetry=0.75):
    """Split half of Eq. 9 (the merge half is _find_stable_merge_target).
    Applies when exactly one containment ratio is at least k_stab: one
    profile lies inside the other but not the reverse, so the outer one
    likely contains more structure. Paper sec 3.2: "if one cross-section is
    inside the other, look at relative brightness: if the smaller
    cross-section is also weaker, it's likely a weaker partial activation of
    the same cell and should be merged, if the smaller cross-section has a
    close or higher brightness, the larger cross-section likely represents
    an intertwining of two cells that has to be split." The defaults of
    max_brightness_ratio and max_symmetry (2.0, 0.75) match rois_params.m's
    subtract_far_max_brightness_ratio and subtract_far_max_symmetry, used by
    overlap_score_far in combine_rois.m.

    Returns (inner, outer, beta) for a split: inner is the contained
    profile, outer the one to split, and beta inner's fitted brightness
    scale on the overlap (outer - beta*inner is outer's extra structure).
    Returns None when both ratios pass (a merge), neither passes (separate
    cells), beta <= 0 or beta >= max_brightness_ratio (outer much brighter,
    so inner is a weak partial activation), or rho_weak/rho_strong >
    max_symmetry (not asymmetric enough)."""
    rho_ab, rho_ba = _eq9_containment_ratios(profile_a, profile_b)
    if rho_ab >= k_stab and rho_ba >= k_stab:
        return None
    if rho_ab >= k_stab:
        inner, outer, rho_strong, rho_weak = profile_a, profile_b, rho_ab, rho_ba
    elif rho_ba >= k_stab:
        inner, outer, rho_strong, rho_weak = profile_b, profile_a, rho_ba, rho_ab
    else:
        return None

    beta = _brightness_scale(inner, outer)
    if beta <= 0 or beta >= max_brightness_ratio:
        return None
    if rho_weak / rho_strong > max_symmetry:
        return None

    return inner, outer, beta


def _detect_residual_subregion(residual, min_roi_size, mask_blur_rad, rel_threshold=0.01):
    """Find the largest connected component of `residual`, the
    nonnegative remainder after subtracting a contained profile's fitted
    contribution from a larger one (the split counterpart of
    _build_promoted_profile). The input is a stored profile, not a noisy
    frame, so there is no noise level to threshold against. A plain
    `residual > 0` test is still unsafe: beta*inner rarely cancels outer
    exactly, and ~1e-16 rounding remainders across inner's footprint can,
    after dilation, outnumber the real leftover pixels and be picked
    instead. rel_threshold=0.01 (1% of the residual's peak) removes those
    remainders and keeps real signal, like make_seudo_blob's clip_height.
    Returns the largest component of at least min_roi_size pixels divided
    by its peak, or None if there is none (no real leftover structure)."""
    peak_in = residual.max()
    if peak_in <= 0:
        return None
    mask = residual > rel_threshold * peak_in
    if mask_blur_rad > 0:
        r = mask_blur_rad
        structure = np.ones((2 * r + 1, 2 * r + 1), dtype=bool)
        mask = ndimage.binary_dilation(mask, structure=structure)

    labeled, n = ndimage.label(mask)
    if n == 0:
        return None

    sizes = ndimage.sum(np.ones_like(labeled), labeled, index=range(1, n + 1))
    best_label = int(np.argmax(sizes)) + 1
    if sizes[best_label - 1] < min_roi_size:
        return None

    out = np.where(labeled == best_label, residual, 0.0)
    peak = out.max()
    if peak <= 0:
        return None
    return out / peak


def _split_stable_profile(state, profile_a, cell_id_b, k_stab=0.75):
    """Try the Eq. 9 split at promotion for one (candidate, known cell) pair.
    profile_a is the candidate; cell_id_b is a known (Xstab) cell. Returns
    None if no split applies, else (kind, sub_profile):
    - ('candidate_new', sub_profile): the candidate is the contained
      profile. Promote it as a new cell as usual. If sub_profile is not
      None, it replaces cell_id_b's profile (the known cell's extra
      structure beyond the candidate).
    - ('candidate_absorbed', sub_profile): the known cell is the contained
      profile and is left unchanged. If sub_profile is not None, promote it
      (the candidate's extra structure) instead of the candidate's profile.
      If it is None, nothing remains after removing the known cell, so
      there is no new cell, as for a merge."""
    profile_b = state.profiles[:, :, cell_id_b]
    result = _try_stable_split(profile_a, profile_b, k_stab=k_stab)
    if result is None:
        return None
    inner, outer, beta = result

    residual = np.clip(outer - beta * inner, 0.0, None)
    sub_profile = _detect_residual_subregion(
        residual, state.detection.min_roi_size, state.detection.mask_blur_rad)

    if inner is profile_a:
        return 'candidate_new', sub_profile
    return 'candidate_absorbed', sub_profile


def _replace_cell_profile(state, cell_id, new_profile):
    """Replace a known (Xstab) cell's profile in place after an Eq. 9 split.
    The cell_id is kept, so time-course indexing elsewhere stays valid.
    Rebuilds its fit setup and the setups of other cells whose windows
    overlap its new window."""
    state.profiles[:, :, cell_id] = new_profile
    y0, y1, x0, x1 = _cell_window_bounds(new_profile, state.fit.pad_space, state.mov_y, state.mov_x, state.fit.use_com)
    _add_cell_setup(state, cell_id, y0, y1, x0, x1)
    _invalidate_overlapping_setups(state, cell_id, y0, y1, x0, x1)


def _promote_candidate(state, track, frame_index):
    """Promote a track to a known cell, after the Eq. 9 merge and split
    checks. Returns (cell_id, is_new). is_new=False means the candidate
    was merged into a known cell, or fully absorbed by one (nothing left
    after a split), and no cell was added. The caller should then not treat
    cell_id as new: it was already fit and reported this frame."""
    profile, _bbox = _build_promoted_profile(track, (state.mov_y, state.mov_x),
                                              state.detection.candidate_profile_threshold,
                                              smooth_sigma=state.detection.xtemp_smooth_sigma)

    merge_target = _find_stable_merge_target(state, profile, k_stab=state.promotion.eq9_merge_threshold)
    if merge_target is not None:
        return merge_target, False

    for cell_id in range(state.profiles.shape[2]):
        split = _split_stable_profile(state, profile, cell_id, k_stab=state.promotion.eq9_merge_threshold)
        if split is None:
            continue
        kind, sub_profile = split
        if kind == 'candidate_absorbed':
            if sub_profile is None:
                return cell_id, False
            profile = sub_profile
        else:  # 'candidate_new'
            if sub_profile is not None:
                _replace_cell_profile(state, cell_id, sub_profile)
        break

    new_id = state.profiles.shape[2]
    state.profiles = np.concatenate([state.profiles, profile[:, :, np.newaxis]], axis=2)
    state.first_detected_frame[new_id] = frame_index

    y0, y1, x0, x1 = _cell_window_bounds(profile, state.fit.pad_space, state.mov_y, state.mov_x, state.fit.use_com)
    _add_cell_setup(state, new_id, y0, y1, x0, x1)
    _invalidate_overlapping_setups(state, new_id, y0, y1, x0, x1)
    return new_id, True


def _fit_cell(state, frame, cell_id):
    setup = state._cell_setups[cell_id]
    y0, y1, x0, x1 = setup['y0'], setup['y1'], setup['x0'], setup['x1']
    this_frame = frame[y0:y1 + 1, x0:x1 + 1].ravel()
    _tc_lsq, fit_fancy, _fit_x, _lsq_cost, _bob_cost, l_final = _solve_one_frame_cell(
        this_frame, setup['rois'], setup['rois_scaled'], setup['lambdas'], setup['norm_factors'],
        setup['k1'], setup['k2'], setup['n_y'], setup['n_x'], setup['blob_conv'], setup['operators'],
        state.fit.solver_tol, state.fit.solver_max_iter, setup['native_blob_conv'],
        state._cell_L.get(cell_id, 1.0),
    )
    state._cell_L[cell_id] = l_final
    return float(fit_fancy[setup['cell_index_within']]), (y0, y1, x0, x1)


def realSEUDOfit(frame, state, frame_index=None, zero_level=None):
    """Fit one frame against state's known cells, detect and promote new
    cells, and return every known cell's activity. With
    FitParams.lookahead_frames > 1 (default 3) the result is for an earlier
    frame, and the first lookahead_frames-1 calls return None.

    frame: (mov_y, mov_x) array, one movie frame.
    state: a StreamingState, modified in place.
    frame_index, zero_level: default to state.frame_index and
    state.zero_level. frame_index is the index of this input frame, even
    when the returned FrameResult reports on an earlier one.

    Returns a FrameResult(frame_index, activity, new_cells), or None while
    the lookahead buffer is filling.
    """
    if frame_index is None:
        frame_index = state.frame_index
    if zero_level is None:
        zero_level = state.zero_level

    frame = np.asarray(frame, dtype=float) - zero_level
    if frame.shape != (state.mov_y, state.mov_x):
        raise ValueError(f'frame shape {frame.shape} does not match state shape {(state.mov_y, state.mov_x)}')

    state.frame_index = frame_index + 1  # next input frame expected, whichever frame is reported below

    if state.fit.lookahead_frames > 1:
        # Forward-looking average (see FitParams.lookahead_frames). Once the
        # buffer is full, report on its oldest frame, using the average of
        # every buffered frame up to this newest one.
        state._lookahead_buffer.append((frame_index, frame))
        if len(state._lookahead_buffer) < state.fit.lookahead_frames:
            return None
        frame_index = state._lookahead_buffer[0][0]
        avg_frame = np.mean([buffered for _idx, buffered in state._lookahead_buffer], axis=0)
        state._lookahead_buffer.popleft()
    else:
        # Causal trailing average over the last ds_time frames, this one
        # included (see FitParams.ds_time).
        state._frame_buffer.append(frame)
        avg_frame = np.mean(state._frame_buffer, axis=0)

    # Spatial smoothing (FitParams.spatial_denoise_radius), after temporal
    # averaging and before known-cell fitting, in the paper's order.
    if state.denoise_kernel is not None:
        avg_frame = convolve2d(avg_frame, state.denoise_kernel, mode='same')

    activity = {}
    reconstruction = np.zeros((state.mov_y, state.mov_x), dtype=float)

    cell_ids = list(state._cell_setups.keys())
    fit_results = {cell_id: _fit_cell(state, avg_frame, cell_id) for cell_id in cell_ids}

    # Add each fitted cell to the reconstruction. Windows can overlap, so
    # contributions are summed.
    for cell_id, (value, (y0, y1, x0, x1)) in fit_results.items():
        activity[cell_id] = value
        reconstruction[y0:y1 + 1, x0:x1 + 1] += state.profiles[y0:y1 + 1, x0:x1 + 1, cell_id] * value

    residual = avg_frame - reconstruction
    noise_scale = float(np.max(np.abs(avg_frame)))
    noise_map = _estimate_noise_map(residual, state.detection.noise_grid_shape, noise_scale)

    # Detect on R1 (the residual after known-cell fitting) and advance
    # existing tracks by centroid matching (_update_candidate_tracks).
    # Quarantined regions (_quarantine_rejected_regions) are excluded. Known
    # cells' footprints are not: a known cell's leftover residual that
    # crosses threshold is caught by the Eq. 8/9 merge checks instead (see
    # PromotionParams.eq8_merge_threshold).
    base_exclude_mask = state.rejected_region_mask
    smoothed = state.detect_blob_conv(residual)
    raw_candidates, rejected_bboxes = _run_tile_detection(state, smoothed, noise_map, base_exclude_mask)
    matched_track_ids = _update_candidate_tracks(state, raw_candidates, residual, frame_index)

    # Two-stage detection: fit each active track's profile to R1 and subtract
    # it (_subtract_tracked_contributions), then scan only the remainder
    # (R2) for new candidates.
    #
    # With no active tracks, R2 equals R1 and the exclude mask equals
    # base_exclude_mask, so a second pass would repeat the first. Reuse
    # raw_candidates instead. Most frames have no active tracks, so this
    # skips a convolution and a full tile scan on most frames without
    # changing the result.
    if state.candidate_tracks:
        residual2, candidate_exclude_mask, track_footprints, track_weights = _subtract_tracked_contributions(state, residual)
        _revert_low_signal_matches(state, matched_track_ids, track_weights, noise_map)
        combined_exclude_mask = base_exclude_mask | candidate_exclude_mask
        smoothed2 = state.detect_blob_conv(residual2)
        raw_candidates_new, rejected_bboxes_2 = _run_tile_detection(state, smoothed2, noise_map, combined_exclude_mask)
        rejected_bboxes = rejected_bboxes + rejected_bboxes_2
    else:
        raw_candidates_new = raw_candidates
        track_footprints = []
    _start_candidate_tracks(state, raw_candidates_new, residual, frame_index, track_footprints)

    # Takes effect from the next frame (see _quarantine_rejected_regions).
    if rejected_bboxes:
        _quarantine_rejected_regions(state, rejected_bboxes)

    new_cells = []
    stability_req = state.promotion.stability_frames
    ready = [tid for tid, t in state.candidate_tracks.items()
             if t.consecutive_frames >= state.promotion.consecutive_frames_required
             and (stability_req <= 0 or t.stable_frames >= stability_req)]
    for track_id in ready:
        track = state.candidate_tracks.pop(track_id)
        state._track_L.pop(track_id, None)
        cell_id, is_new = _promote_candidate(state, track, frame_index)
        if is_new:
            value, _bbox = _fit_cell(state, avg_frame, cell_id)
            activity[cell_id] = value
            new_cells.append(cell_id)
        # else: merged into a known cell (Eq. 9), which the known-cell loop
        # above already fit and reported this frame.

    return FrameResult(frame_index=frame_index, activity=activity, new_cells=new_cells)
