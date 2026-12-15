"""Whole-volume rigid motion correction for volumetric (T, L, W, D)
movies, the 3D version of orbit.motion_correction's rigid path.

orbit.motion_correction's _apply_shift and _estimate_shift work in any
number of dimensions (fourier_shift, fftn and _phase_correlate_shift take
an array of any dimension and a shift vector of matching length), so they
are reused unchanged. The code around them (which axis is time, how the
starting template is built, how chunks are looped) depends on the axis
order. (T, L, W, D) puts time on axis 0 instead of axis -1 as in the 2D
(H, W, T) layout, so that code is rewritten here.

There is no patch-based (non-rigid) 3D path yet, only whole-volume rigid
shifts.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np

from .motion_correction import (
    _apply_shift,
    _as_float_working_copy,
    _estimate_shift,
    _median_over_axis,
    _resolve_max_workers,
)

# One whole-volume FFT buffer is a complex64 array the size of the volume
# (gigabytes at realistic sizes), and phase correlation holds about two at
# once. Each concurrent worker adds that much again, which is the largest
# temporary memory cost in the 3D path. So the default is one worker.
# Callers with spare RAM can pass ``max_workers``.
_DEFAULT_MAX_WORKERS_3D = 1


def _bootstrap_template_3d(
    movie: np.ndarray, template: np.ndarray | None, init_batch: int
) -> tuple[np.ndarray, np.ndarray]:
    """Starting reference volume: ``template`` if supplied, else the
    median of the first ``init_batch`` volumes. Returns ``(template,
    initial_template)``.

    _median_over_axis converts to float32 one spatial block at a time (see
    the 2D _bootstrap_template). It reads directly from ``movie``, so the
    ``init_batch`` raw volumes are never all converted to float32 at once
    (that would be 4x the size of a raw uint8 batch, gigabytes on a real
    dataset)."""
    if template is None:
        template = _median_over_axis(movie[: min(init_batch, movie.shape[0])], axis=0)
    return template, template.copy()


def _register_in_chunks_3d(
    T: int,
    bin_width: int,
    max_workers: int | None,
    process_one: Callable[[int, np.ndarray], tuple[np.ndarray, np.ndarray]],
    registered: np.ndarray,
    accum: np.ndarray,
    template: np.ndarray,
) -> np.ndarray:
    """Registers volumes 0..T-1 in chunks of ``bin_width``, updating the
    template after each chunk. Same structure as
    orbit.motion_correction._register_in_chunks, indexed on axis 0."""
    for chunk_start in range(0, T, bin_width):
        chunk_end = min(chunk_start + bin_width, T)
        chunk_template = template

        def _worker(t: int, _template: np.ndarray = chunk_template) -> tuple[int, np.ndarray, np.ndarray]:
            reg_vol, delta = process_one(t, _template)
            return t, reg_vol, delta

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for t, reg_vol, delta in pool.map(_worker, range(chunk_start, chunk_end)):
                registered[t] = reg_vol
                accum[t] += delta

        template = _median_over_axis(registered[chunk_start:chunk_end], axis=0)

    return template


def _setup_registration_3d(
    movie: np.ndarray, template: np.ndarray | None, init_batch: int, bin_width: int,
    max_workers: int | None, output: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, int, int]:
    """Time-first version of orbit.motion_correction._setup_registration.
    See that function's docstring for what ``output`` and
    ``initial_read_source`` mean."""
    if output is not None:
        T = movie.shape[0]
        template, initial_template = _bootstrap_template_3d(movie, template, init_batch)
        registered = output
        initial_read_source = movie
    else:
        movie = _as_float_working_copy(movie)
        T = movie.shape[0]
        template, initial_template = _bootstrap_template_3d(movie, template, init_batch)
        registered = movie  # movie is already our own float32 copy, so no second copy is needed
        initial_read_source = None
    workers = _resolve_max_workers(max_workers, bin_width, default=_DEFAULT_MAX_WORKERS_3D)
    return registered, initial_read_source, template, initial_template, T, workers


def rigid_motion_correct_3d(
    movie: np.ndarray,
    template: np.ndarray | None = None,
    max_shift: float = 15.0,
    upsample_factor: int = 50,
    bin_width: int = 200,
    init_batch: int = 100,
    n_iter: int = 1,
    phase_flag: bool = False,
    max_workers: int | None = None,
    output: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Whole-volume rigid motion correction, the 3D version of
    orbit.motion_correction.rigid_motion_correct.

    ``movie`` is (T, L, W, D). Returns ``(registered_movie, shifts,
    template, initial_template)``:

    - ``shifts`` is (T, 3): each volume's subpixel shift, summed over
      iterations. Each is measured against the template in use for that
      volume's chunk (updated after every ``bin_width`` volumes).
    - ``template`` is the final reference volume, and ``initial_template``
      is the starting template before any registration.

    ``output``, if given, is written into instead of an in-RAM working
    copy (see orbit.motion_correction._setup_registration).
    """
    normalization = "phase" if phase_flag else None
    registered, read_source, template, initial_template, T, workers = _setup_registration_3d(
        movie, template, init_batch, bin_width, max_workers, output
    )
    shifts = np.zeros((T, 3))

    for _ in range(n_iter):
        source = read_source if read_source is not None else registered

        def _process_one(t: int, chunk_template: np.ndarray, _source: np.ndarray = source) -> tuple[np.ndarray, np.ndarray]:
            # One float32 volume. This is a view when _source is the float32
            # working copy. When it is the caller's raw movie (a uint16 or
            # float32 memmap, the ``output=`` path), it keeps each worker's
            # whole-volume FFT in complex64 instead of complex128.
            volume = np.asarray(_source[t], dtype=np.float32)
            shift = _estimate_shift(chunk_template, volume, upsample_factor, normalization, max_shift)
            return _apply_shift(volume, shift), shift

        template = _register_in_chunks_3d(T, bin_width, workers, _process_one, registered, shifts, template)
        read_source = None  # later iterations refine `registered` in place

    return registered, shifts, template, initial_template
