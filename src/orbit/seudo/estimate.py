"""The core SEUDO solver, ported from the `seudo` package's estimate.py
(itself a port of SEUDO's estimateTimeCoursesWithSEUDO.m, 'static' dyn_mod
path only). Each frame is fit independently as

    minimize_{x >= 0}  0.5 * ||A x - frame||^2 + lambda' * x

where A's columns are the known cell profiles in the cell's padded window
plus one Gaussian "blob" basis function centered on every pixel of that
window. The blobs absorb activity from unmodeled ("not found") sources.
Each frame's cell activity is then taken from whichever fit has the lower
cost: (a) plain least squares against the known profiles, or (b) this
sparse fit.

Unlike upstream, there is no n_jobs thread-pool option. Cells run one
after another, and orbit-gui already runs long computations off the GUI
thread (run_worker). A benchmark found thread-based per-cell parallelism
slower at these fit sizes, because dispatch overhead outweighs the work.

use_native (default True): use a C++ port of this project's own
fista_nonneg_weighted_l1 (seudo/_native/fista_native.cpp). It uses FFTW
(a C FFT library) with the kernel's transform cached per cell window. It
gives bit-identical results and was about 1.3x faster end to end on real
data, on top of make_cached_blob_conv's ~1.6x gain in pure Python. The
upstream package's own compiled solver was also tested and was slower at
every window size: it convolves the blob basis in real space (placing the
kernel at each active pixel), which scales worse than FFT convolution as
the window grows. If seudo/_native has not been built (build_native.sh),
the pure-Python solver runs instead.

frame_blocks: an optional list of (start, end) 0-indexed INCLUSIVE frame
ranges. When given, only frames within these ranges are processed, and the
output arrays stay NaN everywhere else. Restricting SEUDO to the frames
spanned by a cell's detected transients (see run_on_transients.py) is what
makes it fast enough to run on a real movie.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2

from . import _native
from .blob import make_seudo_blob
from .geometry import compute_roi_coms
from .solver import fista_nonneg_weighted_l1


def make_cached_blob_conv(kernel: np.ndarray, a_shape: tuple[int, int]):
    """A "convolve with `kernel`, mode='same'" closure for arrays shaped
    `a_shape`. It matches ``scipy.signal.fftconvolve(a, kernel, mode="same")``
    to ~1e-14 but is 2-6x faster for repeated calls with the same kernel.

    The kernel (one_blob, the fixed Gaussian blob basis function) never
    changes during a run, yet fftconvolve transforms it again on every call.
    A and At each call this at least once per FISTA iteration, per frame,
    per cell. Profiling a real 3000-frame run found fftconvolve took ~81% of
    total time, mostly that repeated kernel transform plus scipy.signal's
    per-call overhead, which is large at these small (~20x20 to ~55x55)
    window sizes. Here the kernel's rfft2 is computed once, and scipy.fft's
    rfft2/irfft2 are called directly. Callers build one closure per cell
    setup and reuse it for every frame and iteration of that setup."""
    full_shape = (a_shape[0] + kernel.shape[0] - 1, a_shape[1] + kernel.shape[1] - 1)
    fft_shape = tuple(next_fast_len(s) for s in full_shape)
    kernel_fft = rfft2(kernel, s=fft_shape)
    # Same convention as scipy.signal._signaltools._centered: crop the full
    # linear-convolution result to a_shape around its center.
    start = tuple((full_shape[i] - a_shape[i]) // 2 for i in range(2))
    sl = tuple(slice(start[i], start[i] + a_shape[i]) for i in range(2))

    def conv(a: np.ndarray) -> np.ndarray:
        full = irfft2(rfft2(a, s=fft_shape) * kernel_fft, s=fft_shape)[:full_shape[0], :full_shape[1]]
        return full[sl]

    return conv


def _get_frame(movie: np.ndarray, frame_index: int, zero_level: float) -> np.ndarray:
    return movie[:, :, frame_index].astype(float) - zero_level


def _cell_window_bounds(
    prof: np.ndarray, pad_space: int, mov_y: int, mov_x: int, use_com: bool,
) -> tuple[int, int, int, int]:
    """One cell's fit window as inclusive (y0, y1, x0, x1): the single pixel
    at its center of mass (use_com) or its bounding box, padded by pad_space
    and clipped to the movie. Shared with streaming.py so both compute
    windows the same way."""
    coms, outer_bounds = compute_roi_coms(prof)
    if use_com:
        cy, cx = int(round(coms[0, 1])), int(round(coms[0, 0]))
        y0 = y1 = cy
        x0 = x1 = cx
    else:
        y0, y1, x0, x1 = outer_bounds[0]
    y0 = max(0, int(y0) - pad_space)
    y1 = min(mov_y - 1, int(y1) + pad_space)
    x0 = max(0, int(x0) - pad_space)
    x1 = min(mov_x - 1, int(x1) + pad_space)
    return y0, y1, x0, x1


def _setup_cell_window(
    profiles: np.ndarray, this_cell: int, y0: int, y1: int, x0: int, x1: int, min_pix_for_inclusion: int,
    lambda_prof: float, lambda_blob: float, sigma2_ds: float, p: float, one_blob: np.ndarray,
    use_native: bool = False, native_blob_conv_cache: dict | None = None,
) -> dict:
    """Build the regression setup for one cell's window: the profiles of
    every cell that overlaps the window by more than min_pix_for_inclusion
    pixels (always including this_cell), the blob basis, the per-column L1
    weights, and the A/At operators. Shared by the per-frame loop below,
    seudo_residual.py and streaming.py, so all of them fit the same model.

    ``use_native``: also build a compiled BlobConv handle for this window
    (see seudo/_native). It is None when seudo._native.NATIVE_AVAILABLE is
    False, so passing True is always safe.

    ``native_blob_conv_cache``, if given, stores BlobConv handles by
    (n_y, n_x) so they are shared across cells and setup rebuilds. Building
    the FFTW plans inside a handle has a measured cost (see
    fista_native.cpp). Setups are rebuilt often (streaming.py's
    _invalidate_overlapping_setups rebuilds nearby cells too), and many
    cells share a window size. The caller owns the cache (one per
    StreamingState or per estimate_time_courses_with_seudo call). None
    builds a new handle every time."""
    n_y = y1 - y0 + 1
    n_x = x1 - x0 + 1
    n_blobs = n_y * n_x

    pix_per_profile = np.sum(profiles[y0 : y1 + 1, x0 : x1 + 1, :] > 0, axis=(0, 1))
    include = pix_per_profile > min_pix_for_inclusion
    include[this_cell] = True

    n_cells_window = int(np.sum(include))
    window_profiles = profiles[y0 : y1 + 1, x0 : x1 + 1, include]
    rois = window_profiles.reshape(n_y * n_x, n_cells_window)

    prof_norms = np.sqrt(np.sum(rois**2, axis=0))

    lambdas0 = np.concatenate([np.full(n_cells_window, lambda_prof), np.full(n_blobs, lambda_blob)])
    k1 = 2 * sigma2_ds * lambdas0
    pos = lambdas0 > 0
    k2 = 2 * sigma2_ds * (np.log(1.0 / p - 1.0) - np.sum(np.log(lambdas0[pos])))

    norm_factors = np.concatenate([prof_norms, np.ones(n_blobs)])
    lambdas = k1 / norm_factors

    cell_index_within = int(np.where(np.flatnonzero(include) == this_cell)[0][0])
    rois_scaled = rois / prof_norms[np.newaxis, :]

    # Cached-kernel convolution (see make_cached_blob_conv), built once per
    # setup and reused by every A/At call against it.
    blob_conv = make_cached_blob_conv(one_blob, (n_y, n_x))

    def A(z):
        z_cells = z[:n_cells_window]
        z_blob = z[n_cells_window:].reshape(n_y, n_x)
        return rois_scaled @ z_cells + blob_conv(z_blob).ravel()

    def At(v):
        top = rois_scaled.T @ v
        bottom = blob_conv(v.reshape(n_y, n_x)).ravel()
        return np.concatenate([top, bottom])

    # Like blob_conv, but also shared across cells and rebuilds with the same
    # window size when a cache is given (FFTW plan construction is costly).
    native_blob_conv = None
    if use_native and _native.NATIVE_AVAILABLE:
        if native_blob_conv_cache is None:
            native_blob_conv = _native.make_native_blob_conv(one_blob, n_y, n_x)
        else:
            key = (n_y, n_x)
            native_blob_conv = native_blob_conv_cache.get(key)
            if native_blob_conv is None:
                native_blob_conv = _native.make_native_blob_conv(one_blob, n_y, n_x)
                native_blob_conv_cache[key] = native_blob_conv

    return dict(
        n_y=n_y, n_x=n_x, rois=rois, rois_scaled=rois_scaled, norm_factors=norm_factors,
        lambdas=lambdas, k1=k1, k2=k2, cell_index_within=cell_index_within,
        n_cells_window=n_cells_window, operators=(A, At), include=include, blob_conv=blob_conv,
        native_blob_conv=native_blob_conv,
    )


def _solve_one_frame_cell(
    this_frame: np.ndarray, rois: np.ndarray, rois_scaled: np.ndarray, lambdas: np.ndarray, norm_factors: np.ndarray,
    k1: np.ndarray, k2: float, n_y: int, n_x: int, blob_conv, operators: tuple, solver_tol: float,
    solver_max_iter: int, native_blob_conv=None, l0: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Solve one (frame, cell) pair, independent of every other frame and cell.

    Returns (tc_lsq_frame, fit_fancy, fit_x, lsq_cost, bob_cost, L).
    tc_lsq_frame is the plain least-squares fit to the window's profiles.
    fit_x is the sparse fit's profile coefficients. fit_fancy is
    tc_lsq_frame when lsq_cost < bob_cost (and fit_x is then set to zero),
    otherwise fit_x. bob_cost is the sparse fit's squared error plus its L1
    penalty, minus k2.

    ``blob_conv`` (see make_cached_blob_conv) is the closure A/At use; it
    is reused here to compute bob_cost on the pure-Python path.

    ``native_blob_conv``, if given (see seudo/_native), runs the compiled
    C++/FFTW FISTA solver instead. It solves the same problem with
    bit-identical results (tests/test_seudo_native.py). Its .convolve() also
    computes bob_cost's blob term, so no Python-side convolution runs at all.
    On a real run, that leftover Python convolution was ~14% of total time.

    ``l0`` is the backtracking search's starting Lipschitz estimate, and
    ``L`` is its final value. A caller that solves the same operator many
    times (e.g. one known cell across consecutive frames) can pass L back
    in as the next l0 (see fista_nonneg_weighted_l1). l0=1.0 starts the
    search from scratch."""
    n_cells_window = rois.shape[1]
    tc_lsq_frame = np.linalg.solve(rois.T @ rois, rois.T @ this_frame)

    if native_blob_conv is not None:
        fit_weights, _n_iter, l_final = _native.fista_native(
            native_blob_conv, rois_scaled, this_frame, lambdas, solver_tol, solver_max_iter, l0,
        )
    else:
        A, At = operators
        x0 = np.zeros(n_cells_window + n_y * n_x)
        fit_weights, _n_iter, l_final = fista_nonneg_weighted_l1(
            A, At, this_frame, lambdas, x0, tol=solver_tol, max_iter=solver_max_iter, l0=l0,
        )
    fit_weights = fit_weights / norm_factors
    fit_x = fit_weights[:n_cells_window]
    fit_bob = fit_weights[n_cells_window:]

    lsq_cost = np.sum((rois @ tc_lsq_frame - this_frame) ** 2)
    if native_blob_conv is not None:
        blob_contrib = native_blob_conv.convolve(fit_bob.reshape(n_y, n_x)).ravel()
    else:
        blob_contrib = blob_conv(fit_bob.reshape(n_y, n_x)).ravel()
    bob_cost = (
        np.sum((this_frame - rois @ fit_x - blob_contrib) ** 2) + np.sum(np.abs(k1 * fit_weights)) - k2
    )

    if lsq_cost < bob_cost:
        fit_fancy = tc_lsq_frame
        fit_x = np.zeros_like(fit_x)
    else:
        fit_fancy = fit_x

    return tc_lsq_frame, fit_fancy, fit_x, lsq_cost, bob_cost, l_final


def _merge_frame_blocks(blocks: list[tuple[int, int]]) -> list[tuple[int, int]]:
    blocks = sorted((int(s), int(e)) for s, e in blocks)
    merged: list[tuple[int, int]] = []
    for s, e in blocks:
        if merged and s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def estimate_time_courses_with_seudo(
    movie: np.ndarray,
    profiles: np.ndarray,
    which_cells: np.ndarray | None = None,
    p: float = 1e-5,
    sigma2: float = 0.01,
    lambda_blob: float = 20.0,
    blob_radius: float = 1.2,
    ds_time: int = 1,
    lambda_prof: float = 0.0,
    min_pix_for_inclusion: int = 1,
    pad_space: int = 10,
    use_com: bool = False,
    zero_level: float = 0.0,
    solver_tol: float = 0.01,
    solver_max_iter: int = 1000,
    frame_blocks: list[tuple[int, int]] | None = None,
    progress_callback=None,
    use_native: bool = True,
) -> dict:
    """movie: (Y, X, F) array. profiles: (Y, X, nCellsTotal) array.
    which_cells: 0-indexed cell indices to analyze (default: all).
    progress_callback, if given, is called as progress_callback(frames_done,
    total_frames) each time a frame finishes.

    ``use_native``: use the compiled C++/FFTW FISTA solver (see the module
    docstring) when it has been built, otherwise the pure-Python one.

    Returns a dict with keys 'tc', 'tc_lsq', 'params', 'extras'. tc and
    tc_lsq have shape (F, len(which_cells)), NaN outside frame_blocks.
    """
    profiles = np.asarray(profiles, dtype=float)
    mov_y, mov_x, n_frames = movie.shape
    n_cells_total = profiles.shape[2]

    which_cells = np.arange(n_cells_total) if which_cells is None else np.asarray(which_cells)
    n_cells_analyzed = len(which_cells)

    sigma2_ds = sigma2 / ds_time
    min_pix_for_inclusion = max(min_pix_for_inclusion, 1)
    one_blob = make_seudo_blob(blob_radius)

    # ---- per-cell precomputation ----

    which_pixels = np.zeros((mov_y * mov_x, n_cells_analyzed), dtype=bool)
    which_profiles = np.zeros((n_cells_total, n_cells_analyzed), dtype=bool)
    n_y_list, n_x_list = [], []
    rois_list, rois_scaled_list, norm_factors_list, lambdas_list = [], [], [], []
    k1_list, k2_list, cell_index_within_list, operators, blob_conv_list = [], [], [], [], []
    native_blob_conv_list = []
    native_blob_conv_cache: dict = {}  # (n_y, n_x) -> BlobConv, shared across every cell this call analyzes

    for cc, this_cell in enumerate(which_cells):
        prof = profiles[:, :, this_cell]
        y0, y1, x0, x1 = _cell_window_bounds(prof, pad_space, mov_y, mov_x, use_com)

        pix_mask = np.zeros((mov_y, mov_x), dtype=bool)
        pix_mask[y0 : y1 + 1, x0 : x1 + 1] = True
        which_pixels[:, cc] = pix_mask.ravel()

        setup = _setup_cell_window(
            profiles, this_cell, y0, y1, x0, x1, min_pix_for_inclusion, lambda_prof, lambda_blob, sigma2_ds, p,
            one_blob, use_native, native_blob_conv_cache,
        )
        n_y_list.append(setup["n_y"])
        n_x_list.append(setup["n_x"])
        rois_list.append(setup["rois"])
        k1_list.append(setup["k1"])
        k2_list.append(setup["k2"])
        norm_factors_list.append(setup["norm_factors"])
        lambdas_list.append(setup["lambdas"])
        cell_index_within_list.append(setup["cell_index_within"])
        rois_scaled_list.append(setup["rois_scaled"])
        operators.append(setup["operators"])
        blob_conv_list.append(setup["blob_conv"])
        native_blob_conv_list.append(setup["native_blob_conv"])
        which_profiles[:, cc] = setup["include"]

    # ---- main per-frame loop ----

    tc_seudo = np.full((n_frames, n_cells_analyzed), np.nan)
    tc_lsq = np.full((n_frames, n_cells_analyzed), np.nan)
    lsq_costs = np.full((n_frames, n_cells_analyzed), np.nan)
    bob_costs = np.full((n_frames, n_cells_analyzed), np.nan)
    tc_cells_with_blobs = np.full((n_frames, n_cells_analyzed), np.nan)

    blocks = [(0, n_frames - 1)] if frame_blocks is None else _merge_frame_blocks(frame_blocks)
    n_block_frames = sum(e - s + 1 for s, e in blocks)
    frames_done = 0

    for block_start, block_end in blocks:
        # Each frame's ds_time moving average uses the preceding ds_time-1
        # raw frames. Reset at the start of each block so the average does
        # not mix frames from either side of a gap between blocks.
        sliding_window = np.full((mov_y * mov_x, ds_time), np.nan)
        # Per-cell Lipschitz estimate L, passed from frame to frame within
        # this block. A cell's operator is the same every frame, so L does
        # not need to be found again each frame (see _solve_one_frame_cell).
        # Reset per block, like sliding_window.
        l0_list = [1.0] * n_cells_analyzed
        for ff in range(block_start, block_end + 1):
            local_ff = ff - block_start
            frame_flat = _get_frame(movie, ff, zero_level).reshape(-1)
            if local_ff < ds_time:
                sliding_window[:, local_ff] = frame_flat
            else:
                sliding_window[:, :-1] = sliding_window[:, 1:]
                sliding_window[:, -1] = frame_flat
            frame_full = np.nanmean(sliding_window, axis=1)

            for cc in range(n_cells_analyzed):
                this_frame = frame_full[which_pixels[:, cc]]
                tc_lsq_frame, fit_fancy, fit_x, lsq_cost, bob_cost, l0_list[cc] = _solve_one_frame_cell(
                    this_frame, rois_list[cc], rois_scaled_list[cc], lambdas_list[cc], norm_factors_list[cc],
                    k1_list[cc], k2_list[cc], n_y_list[cc], n_x_list[cc], blob_conv_list[cc], operators[cc],
                    solver_tol, solver_max_iter, native_blob_conv_list[cc], l0_list[cc],
                )
                idx_within = cell_index_within_list[cc]
                tc_seudo[ff, cc] = fit_fancy[idx_within]
                tc_cells_with_blobs[ff, cc] = fit_x[idx_within]
                tc_lsq[ff, cc] = tc_lsq_frame[idx_within]
                lsq_costs[ff, cc] = lsq_cost
                bob_costs[ff, cc] = bob_cost

            frames_done += 1
            if progress_callback is not None:
                progress_callback(frames_done, n_block_frames)

    params = dict(
        p=p, sigma2=sigma2, lambda_blob=lambda_blob, blob_radius=blob_radius, ds_time=ds_time,
        lambda_prof=lambda_prof, min_pix_for_inclusion=min_pix_for_inclusion, pad_space=pad_space, use_com=use_com,
        which_cells=which_cells, frame_blocks=blocks,
    )
    extras = dict(
        lsq_costs=lsq_costs, bob_costs=bob_costs, tc_cells_with_blobs=tc_cells_with_blobs, one_blob=one_blob,
        which_pixels=which_pixels, which_profiles=which_profiles,
    )
    return dict(tc=tc_seudo, tc_lsq=tc_lsq, params=params, extras=extras)
