"""PCA (SVD) denoising for a (H, W, T) movie.

The movie is split into overlapping blocks in space and time, each no
larger than ``block_size`` x ``block_frames``, because an SVD of a whole
large movie is too slow (a full economy SVD of one 250x250x2000 block took
27 s, longer than a truncated SVD of a 250x250x5000 block). Each block is
reshaped to (pixels, frames), reduced to its top ``n_components`` singular
components, and reconstructed. Where blocks overlap, their reconstructions
are averaged to avoid visible seams at block edges.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD

from ._patches import make_blocks_3d


def _svd_reconstruct(matrix: np.ndarray, n_components: int) -> np.ndarray:
    """Low-rank reconstruction of ``matrix`` (rows, cols), keeping only
    its top ``n_components`` singular components. Uses sklearn's
    randomized TruncatedSVD instead of ``numpy.linalg.svd``, because only a
    few components are needed and a full economy SVD computes all
    ``min(rows, cols)`` of them, which is far slower at these block sizes
    (see module docstring). Uses a full SVD only when ``n_components``
    reaches ``min(matrix.shape)``, since TruncatedSVD requires fewer
    components than that."""
    k = min(n_components, min(matrix.shape))
    if k <= 0:
        return np.zeros_like(matrix)
    if k >= min(matrix.shape):
        u, s, vt = np.linalg.svd(matrix, full_matrices=False)
        return (u[:, :k] * s[:k]) @ vt[:k, :]
    svd = TruncatedSVD(n_components=k, random_state=0)
    projected = svd.fit_transform(matrix)  # (rows, k), already U*S
    return projected @ svd.components_


def pca_denoise_block(block: np.ndarray, n_components: int) -> np.ndarray:
    """PCA-denoises one (h, w, t) block: reshapes to (h*w, t), keeps the
    top ``n_components`` singular components, and reshapes back."""
    height, width, n_frames = block.shape
    flat = np.asarray(block, dtype=np.float64).reshape(height * width, n_frames)
    denoised_flat = _svd_reconstruct(flat, n_components)
    return denoised_flat.reshape(height, width, n_frames)


def pca_denoise(
    movie: np.ndarray,
    n_components: int,
    block_size: tuple[int, int] = (250, 250),
    block_frames: int = 5000,
    spatial_overlap: int = 30,
    temporal_overlap: int = 500,
) -> np.ndarray:
    """PCA-denoises a whole (H, W, T) movie by tiling it into overlapping
    blocks (each no larger than ``block_size`` x ``block_frames``),
    running pca_denoise_block on each, and averaging the reconstructions
    where blocks overlap. A movie smaller than one block becomes a single
    block, so one entry point handles every movie size."""
    height, width, n_frames = movie.shape
    blocks = make_blocks_3d(height, width, n_frames, block_size, block_frames, spatial_overlap, temporal_overlap)

    accum = np.zeros((height, width, n_frames))
    weight = np.zeros((height, width, n_frames))
    for r0, r1, c0, c1, t0, t1 in blocks:
        denoised_block = pca_denoise_block(movie[r0:r1, c0:c1, t0:t1], n_components)
        accum[r0:r1, c0:c1, t0:t1] += denoised_block
        weight[r0:r1, c0:c1, t0:t1] += 1.0

    return accum / np.maximum(weight, 1.0)
