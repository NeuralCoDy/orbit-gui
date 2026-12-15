"""Helpers for running a reduction over a large array one block at a time,
so only one block (not the whole movie) is ever held as a float64 working
copy.

iter_axis_slices is used by metrics that reduce over an axis (for example
``orbit.denoising.residual_energy_fraction`` and
``orbit.motion_metrics.mean_correlation_to_reference``) and by the
depth-projected residual the Denoising tab shows for a volumetric movie.
In these cases the input can be a multi-GB (T, L, W, D) volume while the
result is a scalar or one 2D image per frame.

``chunked_median`` and ``chunked_variance`` are the only places in orbit
that should call ``np.median`` or ``.var()`` on an array that may be
movie-sized. Both numpy functions make a second, often larger, copy of
their whole input (a partition copy for the median, an ``arr - mean``
array in the promoted dtype for the variance). Routing every such call
through here keeps any memory fix in one place."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np

_DEFAULT_TARGET_BYTES = 64 * 1024 * 1024  # ~64 MiB float64 working slab per block
_MEDIAN_SLAB_BYTES = 256 * 1024 * 1024  # working-slab budget for chunked_median/chunked_variance
_BLOCK_PIXELS = 150  # default hard cap on a block's span of the chunked axis (on top of the byte budget)


def iter_axis_slices(
    shape: tuple[int, ...],
    axis: int,
    target_bytes: int = _DEFAULT_TARGET_BYTES,
    itemsize: int = 8,
    max_block: int | None = None,
) -> Iterator[slice]:
    """Yield ``slice`` objects that partition ``axis`` of an array of
    ``shape`` into consecutive runs, each about ``target_bytes`` once
    widened to ``itemsize`` bytes per element (default 8 -> float64).

    ``max_block``, if given, also caps the number of indices per slice.
    Each slice then stays within both limits.

    Index the array as ``arr[s]`` for ``axis == 0`` or, in general,
    ``arr[(slice(None),) * axis + (s,)]`` / ``arr[..., s]`` for the last
    axis. A small array yields a single full-extent slice, so callers do
    not need a separate path for small inputs."""
    axis_len = shape[axis]
    other_elems = 1
    for i, n in enumerate(shape):
        if i != axis:
            other_elems *= n
    step = max(1, target_bytes // max(1, other_elems * itemsize))
    if max_block is not None:
        step = min(step, max_block)
    for start in range(0, axis_len, step):
        yield slice(start, min(start + step, axis_len))


def _promoted_dtype(dtype: np.dtype) -> np.dtype:
    """Output dtype rule matching np.median and .var(): any float dtype is
    kept, and any other dtype (e.g. integers) becomes float64."""
    return dtype if np.issubdtype(dtype, np.floating) else np.dtype(np.float64)


def _chunked_reduce(
    arr: np.ndarray,
    axis: int,
    reduce_fn: Callable[[np.ndarray], np.ndarray],
    keepdims: bool = False,
    out_dtype: np.dtype | None = None,
    max_block: int | None = _BLOCK_PIXELS,
) -> np.ndarray:
    """Shared block-at-a-time loop behind chunked_median and
    chunked_variance. Moves ``axis`` to the front, steps through the next
    axis in blocks (bounded by both ``_MEDIAN_SLAB_BYTES`` and
    ``max_block``), and writes ``reduce_fn(block)`` into the matching
    output slice. ``reduce_fn`` reduces over axis 0 of the block. Only one
    block at a time is copied to ``out_dtype``. ``arr`` is never modified
    or fully copied at that dtype."""
    moved = np.moveaxis(arr, axis, 0)  # reduction axis -> 0 (a view)
    if out_dtype is None:
        out_dtype = _promoted_dtype(moved.dtype)
    out = np.empty(moved.shape[1:], dtype=out_dtype)
    itemsize = np.dtype(out_dtype).itemsize
    for sl in iter_axis_slices(moved.shape, 1, target_bytes=_MEDIAN_SLAB_BYTES, itemsize=itemsize, max_block=max_block):
        block = np.array(moved[:, sl], dtype=out_dtype)  # a copy, so reduce_fn may overwrite it
        out[sl] = reduce_fn(block)
    return np.expand_dims(out, axis) if keepdims else out


def chunked_median(
    arr: np.ndarray,
    axis: int | None = None,
    keepdims: bool = False,
    out_dtype: np.dtype | None = None,
    max_block: int | None = _BLOCK_PIXELS,
) -> np.ndarray:
    """``np.median(arr, axis=axis, keepdims=keepdims)`` computed one block
    of the first non-reduction axis at a time (see the module docstring).
    ``axis=None`` (one global median, which needs every value at once)
    calls ``np.median`` directly, so this can replace ``np.median``
    anywhere.

    ``out_dtype`` defaults to np.median's dtype rule. Pass one (e.g.
    float32) to use a narrower working dtype whatever the input dtype.
    The result is identical to ``np.median`` for any block size, because
    each output element only needs its own full series along ``axis``."""
    if axis is None:
        return np.median(arr, keepdims=keepdims)
    return _chunked_reduce(
        arr, axis, lambda block: np.median(block, axis=0, overwrite_input=True), keepdims, out_dtype, max_block,
    )


def chunked_variance(arr: np.ndarray, axis: int, max_block: int | None = _BLOCK_PIXELS) -> np.ndarray:
    """``arr.var(axis=axis)`` (ddof=0) computed one block at a time.
    ndarray.var() builds a full ``arr - mean`` array in the promoted dtype
    before squaring and summing, while here each block builds only its
    own. The result is identical to ``arr.var(axis=axis)``, for the same
    reason as in chunked_median."""
    return _chunked_reduce(arr, axis, lambda block: block.var(axis=0), max_block=max_block)
