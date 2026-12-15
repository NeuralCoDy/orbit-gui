"""Motion-correction quality metrics, built into the Motion Correction
stage. Two families:

- mMD, mean correlation to reference (mCM) and ECC, from PatchWarp
  (Hattori & Komiyama 2022, Cell Reports Methods): before/after scores
  based on intensity and correlation.
- spatiotemporal_svd: the singular-value spectrum and spatial principal
  component (PC) maps. A well-registered movie concentrates variance in
  fewer components (faster spectrum decay). Halo or crescent shapes in
  the PC maps are a visual sign of residual motion.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import svds

from ._blocks import iter_axis_slices


def _downsampled_max_projection(movie: np.ndarray, bin_size: int = 50) -> np.ndarray:
    """Max-intensity projection after averaging consecutive frames in
    groups of ``bin_size``. This averaging is PatchWarp's noise-suppression
    step before computing mMD."""
    height, width, n_frames = movie.shape
    n_bins = max(1, n_frames // bin_size)
    trimmed = movie[:, :, : n_bins * bin_size]
    binned = trimmed.reshape(height, width, n_bins, -1).mean(axis=3)
    return binned.max(axis=2)


def mean_max_intensity_difference(before: np.ndarray, after: np.ndarray, bin_size: int = 50) -> float:
    """PatchWarp's mMD: mean of the noise-suppressed max-intensity
    projection after registration minus the same mean before. More
    negative means registration reduced the spread of bright pixels caused
    by motion."""
    pre = _downsampled_max_projection(before, bin_size)
    post = _downsampled_max_projection(after, bin_size)
    return float(post.mean() - pre.mean())


def _pearson_correlations(reference: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Pearson correlation of a flat ``reference`` vector against each
    column of a (len(reference), n) matrix. Used by
    enhanced_correlation_coefficient (n=1)."""
    ref_c = reference - reference.mean()
    cols_c = columns - columns.mean(axis=0, keepdims=True)
    numer = ref_c @ cols_c
    denom = np.sqrt((ref_c**2).sum() * (cols_c**2).sum(axis=0))
    return np.divide(numer, denom, out=np.zeros(columns.shape[1]), where=denom > 0)


def enhanced_correlation_coefficient(image_a: np.ndarray, image_b: np.ndarray) -> float:
    """PatchWarp's ECC (enhanced correlation coefficient): the Pearson
    correlation between the two flattened images, so it is unaffected by
    an offset or a gain applied to either image."""
    a = image_a.ravel().astype(np.float64)
    b = image_b.ravel().astype(np.float64)
    return float(_pearson_correlations(a, b[:, None])[0])


def mean_correlation_to_reference(movie: np.ndarray, reference: np.ndarray | None = None) -> float:
    """PatchWarp's mCM: the average per-frame ECC against a reference
    image. ``reference`` defaults to the movie's mean projection
    ("self-mCM"). Pass e.g. a registration ``template`` for "cross-mCM".
    Higher means frames resemble the reference more consistently (better
    registration).

    The per-frame correlations are computed one block of frames at a time
    (see orbit._blocks) and added to a running sum, so a large volumetric
    movie never needs a whole-array float64 copy. The arithmetic matches
    ``_pearson_correlations(ref, whole_movie)``: because the reference is
    mean-centered, ``ref_c . (col - col.mean()) == ref_c . col``."""
    n_frames = movie.shape[-1]
    if reference is None:
        reference = movie.mean(axis=-1)

    ref_c = reference.ravel().astype(np.float64)
    ref_c -= ref_c.mean()
    ref_ss = float(ref_c @ ref_c)
    n_pix = ref_c.size

    total = 0.0
    for s in iter_axis_slices(movie.shape, axis=movie.ndim - 1):
        block = movie[..., s].astype(np.float64).reshape(n_pix, -1)  # (n_pix, frames-in-block), one copy
        block_c = block - block.mean(axis=0, keepdims=True)
        numer = ref_c @ block
        denom = np.sqrt(ref_ss * np.einsum("ij,ij->j", block_c, block_c))
        corr = np.divide(numer, denom, out=np.zeros(block.shape[1]), where=denom > 0)
        total += float(corr.sum())
    return total / n_frames


def spatiotemporal_svd(movie: np.ndarray, n_components: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Truncated SVD of the (pixels x time) movie, mean-centered per
    pixel. Returns ``(singular_values, spatial_pc_maps)``:

    - ``singular_values``: descending, length <= ``n_components``. A
      faster-decaying spectrum after motion correction means variance is
      concentrated in fewer components, a sign the correction worked.
      Residual motion spreads variance across many components.
    - ``spatial_pc_maps``: (H, W, k), the left singular vectors reshaped
      to images. Crescent or halo shapes around cell bodies are a visual
      sign of residual motion.

    Uses ``scipy.sparse.linalg.svds`` (ARPACK) instead of a full SVD,
    since only the top components are needed and a full SVD of a (H*W, T)
    matrix is too expensive for real movies. Stays in float64 because
    ARPACK can fail to converge in float32 when ``k`` is close to
    ``min(shape)`` (a short movie asking for nearly every component). The
    in-place mean-centering below keeps the extra memory to one (H*W, T)
    copy instead of two.
    """
    height, width, n_frames = movie.shape
    flat = movie.reshape(-1, n_frames).astype(np.float64)  # .astype always copies, so it is safe to modify below
    flat -= flat.mean(axis=1, keepdims=True)

    k = min(n_components, min(flat.shape) - 1)
    u, s, _vt = svds(flat, k=k)

    order = np.argsort(s)[::-1]
    singular_values = s[order]
    spatial_pc_maps = u[:, order].reshape(height, width, k)
    return singular_values, spatial_pc_maps
