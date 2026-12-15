"""Greedy CNMF initialization, ported from CaImAn's initialization.greedyROI.
Each new component is seeded at the highest-energy pixel of the spatially
blurred residual, its footprint and trace are refined by a small rank-1
nonnegative alternating least-squares fit, and it is subtracted before the
next seed is picked. A low-rank NMF of what is left (estimate_background)
initializes the background.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import NMF

from ._masks import disk_mask


def gaussian_blur_movie(movie: np.ndarray, sigma: float) -> np.ndarray:
    """Spatial Gaussian blur of each frame (no blurring across time). Makes
    greedy peak picking robust to single-pixel noise.

    A 2D Gaussian blur is separable (blur rows, then columns), and
    blurring one axis of the whole (H, W, T) movie is a linear operator on
    that axis. So each pass is one matrix multiply with an (H, H) or
    (W, W) operator. The operator is built by applying
    scipy.ndimage.gaussian_filter1d to an identity matrix, so it uses
    exactly scipy's kernel and boundary handling. The result agrees with
    scipy.ndimage.gaussian_filter to about 1e-15 for sigma in
    {0, 0.5, 1.0, 2.0, 3.7} and non-square frames.

    This is about 2x faster (2.0 s versus 4.0 s on a real (256, 256, 2000)
    movie) than blurring each frame with cv2.GaussianBlur, with slightly
    lower peak memory. Most of the cv2 version's cost was moving time to
    the leading axis and back, which the matrix form does not need."""
    if sigma <= 0:
        return movie.copy()
    height, width, _n_frames = movie.shape
    # mode="reflect" repeats the edge pixel (d c b a | a b c d). It is
    # gaussian_filter1d's default, but it is named here because a wrong
    # mode (e.g. "mirror", which does not repeat the edge pixel) gives
    # results that are wrong but look plausible.
    row_op = gaussian_filter1d(np.eye(height), sigma, axis=0, mode="reflect")
    col_op = row_op if width == height else gaussian_filter1d(np.eye(width), sigma, axis=0, mode="reflect")
    blurred_rows = np.tensordot(row_op, movie, axes=([1], [0]))  # blur the H axis; result stays (H, W, T)
    # einsum instead of a second tensordot, to get (H, W, T) directly.
    # tensordot would give (H, T, W) here (the first operand's remaining
    # axes come first), which would need another transpose and copy.
    return np.einsum("hwt,wv->hvt", blurred_rows, col_op, optimize=True)


def _rank1_als(patch: np.ndarray, n_iter: int) -> tuple[np.ndarray, np.ndarray]:
    """Rank-1 factorization of ``patch`` (n_pixels, T) by alternating
    nonnegative least squares (ALS), CaImAn's greedyROI "finetune" step.
    Finds a ``spatial`` (n_pixels,) and ``trace`` (T,) pair that reduces
    ``||patch - outer(spatial, trace)||``. Each step clips both to be
    nonnegative and scales ``spatial`` to unit L2 norm. Used by
    finetune_component (a small masked patch per component) and by
    estimate_background's n_components=1 path (the whole flattened
    residual)."""
    trace = np.clip(patch.mean(axis=0), 0, None)
    spatial = np.ones(patch.shape[0])
    for _ in range(n_iter):
        trace_energy = np.dot(trace, trace)
        if trace_energy > 0:
            spatial = np.clip(patch @ trace / trace_energy, 0, None)
        norm = np.linalg.norm(spatial)
        if norm > 0:
            spatial = spatial / norm
        spatial_energy = np.dot(spatial, spatial)
        if spatial_energy > 0:
            trace = np.clip(spatial @ patch / spatial_energy, 0, None)
    return spatial, trace


def finetune_component(movie: np.ndarray, mask: np.ndarray, n_iter: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Rank-1 nonnegative ALS fit of a footprint and trace (see
    _rank1_als), restricted to ``mask``'s pixels.
    Returns a full (H, W) footprint (zero outside ``mask``) and a (T,)
    trace."""
    rows, cols = np.nonzero(mask)
    patch = np.asarray(movie[rows, cols, :], dtype=np.float64)  # (n_pixels, T)
    spatial, trace = _rank1_als(patch, n_iter)

    footprint = np.zeros(movie.shape[:2])
    footprint[rows, cols] = spatial
    return footprint, trace


def greedy_roi_init(
    movie: np.ndarray, n_components: int, gauss_sigma: float = 2.0, init_radius: float = 5.0
) -> tuple[np.ndarray, np.ndarray]:
    """Seeds ``n_components`` footprints one at a time. Each seed is the
    pixel with the highest energy (sum of squares over time) in the
    blurred residual, inside a disk of radius ``init_radius``. The
    footprint and trace are refined with finetune_component and
    subtracted before the next seed. Returns (footprints (K, H, W),
    traces (K, T)).

    The energy map and residual are updated only inside the seed disk
    just used, instead of over the whole array every time (the full
    recompute was this function's largest cost). The footprint is exactly
    zero outside the seed disk (see finetune_component), so the result is
    identical to a full recompute."""
    height, width, _n_frames = movie.shape
    residual = gaussian_blur_movie(movie, gauss_sigma)
    energy = (residual**2).sum(axis=2)

    footprints, traces = [], []
    for _ in range(n_components):
        peak = np.unravel_index(np.argmax(energy), energy.shape)
        seed_mask = disk_mask(height, width, peak, init_radius)
        footprint, trace = finetune_component(residual, seed_mask)
        footprints.append(footprint)
        traces.append(trace)

        rows, cols = np.nonzero(seed_mask)
        residual[rows, cols, :] -= footprint[rows, cols, None] * trace[None, :]
        energy[rows, cols] = (residual[rows, cols, :] ** 2).sum(axis=1)

    return np.stack(footprints), np.stack(traces)


def estimate_background(residual_movie: np.ndarray, n_components: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Low-rank NMF background model of what is left after the cell
    components are subtracted (CaImAn's greedyROI background step).
    Returns (spatial (H, W, n_bg), temporal (n_bg, T)).

    Clips ``residual_movie`` to nonnegative values in place (reshape is a
    view, so the caller's array changes too) instead of making a clipped
    (H, W, T) copy. Callers do not need their residual afterward, and this
    movie-sized array is often the largest temporary in a CNMF run.

    n_components=1 (the default, and the only value the GUI offers) uses
    the same rank-1 ALS as finetune_component instead of sklearn's NMF.
    sklearn's fit was the largest cost of a whole-FOV CNMF run because its
    coordinate-descent solver does not converge within max_iter=200 at
    rank 1 (it needs 3-4 iterations at rank 2-3 on similar data). The ALS
    reaches the same reconstruction quality in about 1 iteration.
    n_components > 1 (not offered in the GUI) still uses sklearn's NMF. An
    ALS version for higher ranks was tried and was slower, since sklearn's
    convergence is not the bottleneck there."""
    height, width, n_frames = residual_movie.shape
    flat = residual_movie.reshape(-1, n_frames)
    np.clip(flat, 0, None, out=flat)
    if n_components == 1:
        spatial, temporal = _rank1_als(flat, n_iter=10)
        spatial, temporal = spatial[:, None], temporal[None, :]
    else:
        nmf = NMF(n_components=n_components, init="nndsvda", max_iter=200)
        spatial = nmf.fit_transform(flat)  # (H*W, n_bg)
        temporal = nmf.components_  # (n_bg, T)
    return spatial.reshape(height, width, n_components), temporal
