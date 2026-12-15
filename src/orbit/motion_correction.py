"""Rigid and piecewise-rigid motion correction, ported from pyGraFT's
graft/motion_correction.py (same author), which is a Python port of the
core NoRMCorre registration algorithm. That module's docstring has the
design notes on Guizar-Sicairos subpixel registration and the
displacement-field warp, which also apply here.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
from scipy.fft import fftn, ifftn, next_fast_len
from scipy.ndimage import fourier_shift, map_coordinates

from ._blocks import chunked_median, iter_axis_slices
from ._concurrency import available_cpu_count

_DEFAULT_MAX_WORKERS = 4
_SMOOTH_ENOUGH_PRIME = 53  # an axis whose length has no prime factor above this is fast enough to FFT unpadded


def _largest_prime_factor(n: int) -> int:
    largest, f = 1, 2
    while f * f <= n:
        while n % f == 0:
            n //= f
            largest = f
        f += 1
    return max(largest, n)  # n is 1 here when the largest factor divided it more than once (e.g. 18, 59**2)


def _pad_to_fast_len(image: np.ndarray, mode: str = "constant") -> np.ndarray:
    """Pads ``image`` (at the end of each axis, using ``mode``) up to the
    next FFT-efficient size per axis (scipy.fft.next_fast_len). Works in
    any number of dimensions, so motion_correction_3d.py reuses
    _apply_shift and _estimate_shift unchanged on 3D volumes.

    A size with a large prime factor can make an FFT several times slower
    than a nearby size with only small prime factors. A 509x509 FFT took
    about 5x longer than padding to 512x512 first, including the cost of
    padding.

    An axis is padded only if its length has a prime factor larger than
    ``_SMOOTH_ENOUGH_PRIME``. pocketfft handles smaller factors well enough
    (a factor of 53 costs roughly 1.5x a transform with only small
    factors), while padding a whole 3D volume copies gigabytes. So a large
    prime like 509 is padded, but e.g. a 31 px patch is not. Returns
    ``image`` itself (no copy) when no axis needs padding."""
    target_shape = tuple(
        next_fast_len(n) if _largest_prime_factor(n) > _SMOOTH_ENOUGH_PRIME else n for n in image.shape
    )
    if target_shape == image.shape:
        return image
    pad_width = [(0, target - n) for n, target in zip(image.shape, target_shape)]
    return np.pad(image, pad_width, mode=mode)


def _resolve_max_workers(max_workers: int | None, bin_width: int, default: int = _DEFAULT_MAX_WORKERS) -> int:
    if max_workers is not None:
        return max_workers
    return max(1, min(default, available_cpu_count(), bin_width))


def _median_over_axis(arr: np.ndarray, axis: int) -> np.ndarray:
    """``np.median(arr, axis=axis)`` computed in blocks, with float32
    output (motion correction never needs more precision).
    ``max_block=None`` because only the byte budget matters here. A lower
    cap would only mean more np.median calls with no memory benefit.
    ``arr`` is not modified."""
    return chunked_median(arr, axis, out_dtype=np.float32, max_block=None)


def _as_float_working_copy(movie: np.ndarray) -> np.ndarray:
    """A float32 (H, W, T) copy of ``movie`` that registration can write
    into in place without modifying the caller's array.

    float32 instead of float64: phase-correlation shift estimates are not
    affected by the lower precision at realistic upsample factors (20-50).
    Raw microscopy movies (usually uint16 or float32) are large enough for
    a float64 copy to matter: a uint16 volume grows 4x as float64 but only
    2x as float32, while the original is still in memory. float32 also
    matches the FITS memmap that the chunked Commit path writes into (see
    _setup_registration's ``output``).

    Converting the dtype (the common case: uint16 or float64 input)
    already allocates a new writable array. Calling .copy() on top of that
    doubled peak memory for exactly the largest inputs (about 13x a uint16
    movie's raw size, versus about 7x without the extra copy). So an
    explicit copy is made only when the input is already float32, the one
    case where np.asarray would return the caller's data. The test is on
    the dtype, not object identity, because np.asarray of a float32
    np.memmap returns a plain-ndarray view (so an ``is`` check fails)
    that is also read-only, and writing into it would raise."""
    if movie.dtype == np.float32:
        return np.array(movie, dtype=np.float32)  # a writable copy we own
    return np.asarray(movie, dtype=np.float32)  # the conversion already made a new, writable array


def _apply_shift(frame: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Applies a rigid subpixel shift (one value per axis, e.g. (dy, dx))
    by phase shifting in the frequency domain.

    A Fourier shift is circular, so content moved past one edge would wrap
    around to the opposite edge. Every side is therefore first
    edge-padded by the shift's whole-pixel extent plus one, a margin the
    shifted content never crosses. The pixels the shift uncovers then take
    the nearest edge value instead of wrapped content. The array is then
    padded to an FFT-fast size (see _pad_to_fast_len), and the result is
    cropped back to ``frame``'s shape. Edge padding is used instead of
    zeros because this array is the output: zero padding would shift a
    sharp-edged zero region into view near the border.

    Uses scipy.fft (not np.fft) so a float32 ``frame`` (the working dtype,
    see _as_float_working_copy) stays complex64 instead of being upcast to
    complex128. That halves the temporary memory of a whole-volume 3D FFT
    (motion_correction_3d.py reuses this function). ``overwrite_x`` and
    ``output=`` let fftn, fourier_shift and ifftn share one complex buffer
    instead of three (each gigabytes for a real volume)."""
    margin = [int(np.ceil(abs(s))) + 1 for s in np.ravel(shift)]
    padded = _pad_to_fast_len(np.pad(frame, [(m, m) for m in margin], mode="edge"), mode="edge")
    spectrum = fftn(padded, overwrite_x=True)
    fourier_shift(spectrum, shift, output=spectrum)
    shifted = np.real(ifftn(spectrum, overwrite_x=True))
    return shifted[tuple(slice(m, m + n) for m, n in zip(margin, frame.shape))].astype(frame.dtype, copy=False)


def _apply_displacement_field(frame: np.ndarray, disp_y: np.ndarray, disp_x: np.ndarray) -> np.ndarray:
    """Applies a smooth per-pixel (dy, dx) displacement field by cubic spline interpolation."""
    H, W = frame.shape
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    coords = [yy - disp_y, xx - disp_x]
    return map_coordinates(frame, coords, order=3, mode="nearest")


def _bootstrap_template(
    movie: np.ndarray, template: np.ndarray | None, init_batch: int
) -> tuple[np.ndarray, np.ndarray]:
    """Starting reference image: ``template`` if supplied, else the median
    of the first ``init_batch`` frames. Returns ``(template, initial_template)``.

    _median_over_axis converts to float32 one block at a time, so the
    starting template is identical whether ``movie`` is the float32
    working copy (in-RAM path) or the caller's raw array (``output=``
    path), and ``init_batch`` frames are never all converted at once."""
    if template is None:
        template = _median_over_axis(movie[:, :, : min(init_batch, movie.shape[-1])], axis=2)
    return template, template.copy()


def _upsampled_dft(data, upsampled_region_size, upsample_factor, axis_offsets):
    """Upsampled DFT of ``data`` computed by matrix multiplication. It
    evaluates only an ``upsampled_region_size`` neighborhood instead of a
    full FFT upsample_factor times larger (the method of Guizar-Sicairos,
    Thurman & Fienup, Opt. Lett. 33, 156-158 (2008)).

    Copied unmodified from
    skimage.registration._phase_cross_correlation._upsampled_dft
    (BSD-3-Clause). See _phase_correlate_shift for why skimage is not
    called directly."""
    im2pi = 1j * 2 * np.pi
    for n_items, ups_size, ax_offset in zip(data.shape[::-1], upsampled_region_size[::-1], axis_offsets[::-1]):
        kernel = (np.arange(ups_size) - ax_offset)[:, None] * np.fft.fftfreq(n_items, upsample_factor)
        kernel = np.exp(-im2pi * kernel).astype(data.dtype, copy=False)
        data = np.tensordot(kernel, data, axes=(1, -1))
    return data


def _argmax_magnitude(arr: np.ndarray) -> tuple[int, ...]:
    """``np.unravel_index(np.argmax(np.abs(arr)), arr.shape)`` computed one
    axis-0 block at a time (see orbit._blocks) instead of building a
    whole-array magnitude buffer. The result is identical. On a whole
    volume's complex spectrum the temporary is about 64 MiB instead of
    several GB."""
    best_value = -1.0
    best_index: tuple[int, ...] | None = None
    for sl in iter_axis_slices(arr.shape, 0, itemsize=arr.itemsize):
        block_mag = np.abs(arr[sl])
        local_index = np.unravel_index(np.argmax(block_mag), block_mag.shape)
        value = block_mag[local_index]
        if value > best_value:
            best_value = value
            best_index = (local_index[0] + sl.start, *local_index[1:])
    return best_index


def _phase_correlate_shift(reference: np.ndarray, moving: np.ndarray, upsample_factor: int, normalization: str | None) -> np.ndarray:
    """Subpixel shift by phase correlation. A leaner reimplementation of
    ``skimage.registration.phase_cross_correlation`` (the same
    Guizar-Sicairos algorithm) that returns only the shift vector. It was
    checked to give bit-identical shifts to skimage across upsample
    factors, both normalization modes, and 2D and 3D shapes.

    skimage's version keeps several whole-array complex buffers alive at
    once, a few of them only for the error and phasediff outputs that are
    not used here. At a real volume's size each buffer is gigabytes. This
    version reuses buffers in place (``out=``, ``overwrite_x=True``) and
    never builds a whole-array magnitude (see _argmax_magnitude), so at
    most about 2 whole-array complex64 buffers exist at once. On a real
    (150, 3200, 530) pair, peak memory dropped from about 10x to about 4x
    one volume's size."""
    src_freq = fftn(reference, overwrite_x=False)
    target_freq = fftn(moving, overwrite_x=True)
    np.conjugate(target_freq, out=target_freq)
    image_product = src_freq
    np.multiply(src_freq, target_freq, out=image_product)
    del target_freq  # its conjugated values are now part of image_product

    shape = image_product.shape
    float_dtype = image_product.real.dtype

    if normalization == "phase":
        eps = np.finfo(float_dtype).eps
        denom = np.maximum(np.abs(image_product), 100 * eps)
        image_product /= denom
        del denom
    elif normalization is not None:
        raise ValueError("normalization must be either phase or None")

    cross_correlation = ifftn(image_product)  # a 2nd whole-array buffer; image_product is still needed below
    midpoint = np.array([n // 2 for n in shape])
    shift = np.array(_argmax_magnitude(cross_correlation), dtype=float_dtype)
    shift[shift > midpoint] -= np.array(shape)[shift > midpoint]
    del cross_correlation  # back down to one whole-array buffer

    if upsample_factor != 1:
        upsample_factor = np.asarray(upsample_factor, dtype=float_dtype)
        shift = np.round(shift * upsample_factor) / upsample_factor
        upsampled_region_size = np.ceil(upsample_factor * 1.5)
        dftshift = np.trunc(upsampled_region_size / 2.0)
        sample_region_offset = dftshift - shift * upsample_factor
        np.conjugate(image_product, out=image_product)  # last use of image_product, so conjugate it in place
        local_cc = _upsampled_dft(
            image_product, [upsampled_region_size] * len(shape), upsample_factor, list(sample_region_offset)
        ).conj()  # small: upsampled_region_size per axis, not whole-array
        local_max = np.array(np.unravel_index(np.argmax(np.abs(local_cc)), local_cc.shape), dtype=float_dtype)
        shift += (local_max - dftshift) / upsample_factor

    for dim, n in enumerate(shape):
        if n == 1:
            shift[dim] = 0.0
    return shift


def _estimate_shift(
    reference: np.ndarray, moving: np.ndarray, upsample_factor: int, normalization: str | None, max_shift: float
) -> np.ndarray:
    """Subpixel shift (one value per axis) of ``moving`` relative to
    ``reference``, with each component clipped to ``[-max_shift, max_shift]``.

    Both arrays are padded to an FFT-fast size first (see
    _pad_to_fast_len). Nothing is cropped afterward because only a shift
    vector is computed, not pixel data. The padding mode matters. Zero
    padding adds a sharp edge at the same place in both images, which
    dominates the cross-power spectrum. In a synthetic test with a known
    shift, it made the estimate exactly zero whatever the true shift.
    "edge" padding (repeating each border's pixel values outward) avoids
    that and tracked the true shift to within about 0.1 px at
    upsample_factor=50. That small error is a reasonable price for the
    speedup on a slow FFT size. Patch-based correction calls this once per
    patch per frame, and its patch widths (see _patch_centers) can land
    on any size.

    The shift itself comes from _phase_correlate_shift (see its
    docstring). Because only the shift is computed, not skimage's error
    term, the float32 overflow that skimage's error term warned about on
    whole volumes does not occur."""
    reference = _pad_to_fast_len(reference, mode="edge")
    moving = _pad_to_fast_len(moving, mode="edge")
    shift = _phase_correlate_shift(reference, moving, upsample_factor, normalization)
    return np.clip(shift, -max_shift, max_shift)


def _register_in_chunks(
    T: int,
    bin_width: int,
    max_workers: int | None,
    process_one: Callable[[int, np.ndarray], tuple[np.ndarray, np.ndarray]],
    registered: np.ndarray,
    accum: np.ndarray,
    template: np.ndarray,
) -> np.ndarray:
    """Registers frames 0..T-1 in chunks of ``bin_width`` frames. Each
    chunk is registered against the current template, which is then
    replaced by the median of that chunk's registered frames. Returns the
    last template. Frames in one chunk share a template and do not depend
    on each other, so they run in parallel in a thread pool (scipy's FFT,
    tensordot and spline routines release the GIL, Python's global
    interpreter lock). Each frame's ``delta`` is added to ``accum[t]``."""
    for chunk_start in range(0, T, bin_width):
        chunk_end = min(chunk_start + bin_width, T)
        chunk_template = template

        def _worker(t: int, _template: np.ndarray = chunk_template) -> tuple[int, np.ndarray, np.ndarray]:
            reg_frame, delta = process_one(t, _template)
            return t, reg_frame, delta

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for t, reg_frame, delta in pool.map(_worker, range(chunk_start, chunk_end)):
                registered[:, :, t] = reg_frame
                accum[t] += delta

        template = _median_over_axis(registered[:, :, chunk_start:chunk_end], axis=2)

    return template


def _setup_registration(
    movie: np.ndarray, template: np.ndarray | None, init_batch: int, bin_width: int,
    max_workers: int | None, output: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, int, int]:
    """Shared setup for rigid_motion_correct/patch_motion_correct.

    When ``output`` is given (typically a FITS-backed memmap, see
    StageTab._chunked_commit), registration reads frames from ``movie``
    (which may also be a memmap and is not modified) and writes corrected
    frames into ``output`` instead of an in-RAM working copy. This keeps a
    memmap Commit's peak memory set by the chunk size instead of the whole
    movie.

    Returns (registered, initial_read_source, template, initial_template,
    T, workers). ``initial_read_source`` is ``movie`` when writing to a
    separate ``output`` (which starts uninitialized). It is None when
    registering in place (the usual in-RAM case), meaning the first pass
    reads from ``registered``."""
    if output is not None:
        T = movie.shape[-1]
        template, initial_template = _bootstrap_template(movie, template, init_batch)
        registered = output
        initial_read_source = movie
    else:
        movie = _as_float_working_copy(movie)
        T = movie.shape[-1]
        template, initial_template = _bootstrap_template(movie, template, init_batch)
        registered = movie  # movie is already our own float32 copy, so no second copy is needed
        initial_read_source = None
    workers = _resolve_max_workers(max_workers, bin_width)
    return registered, initial_read_source, template, initial_template, T, workers


def rigid_motion_correct(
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
    """Whole-frame rigid motion correction (port of NoRMCorre's rigid path).

    ``movie`` is (H, W, T). Returns ``(registered_movie, shifts, template,
    initial_template)``:

    - ``shifts`` is (T, 2): each frame's (row, col) subpixel shift, summed
      over iterations. Each shift is measured against the template in use
      for that frame's chunk (the template is updated after every
      ``bin_width`` frames, see _register_in_chunks).
    - ``template`` is the final reference image, and ``initial_template``
      is the starting template before any registration. Comparing the two
      is a useful diagnostic (see orbit.motion_metrics).

    ``output``, if given, is written into instead of an in-RAM working
    copy (see _setup_registration).
    """
    normalization = "phase" if phase_flag else None
    registered, read_source, template, initial_template, T, workers = _setup_registration(
        movie, template, init_batch, bin_width, max_workers, output
    )
    shifts = np.zeros((T, 2))

    for _ in range(n_iter):
        source = read_source if read_source is not None else registered

        def _process_one(t: int, chunk_template: np.ndarray, _source: np.ndarray = source) -> tuple[np.ndarray, np.ndarray]:
            # One float32 frame. This is a view when _source is already the
            # float32 working copy. When it is the caller's raw movie (a
            # uint16 or float32 memmap, the ``output=`` path), it keeps each
            # worker's FFT in complex64 instead of complex128.
            frame = np.asarray(_source[:, :, t], dtype=np.float32)
            shift = _estimate_shift(chunk_template, frame, upsample_factor, normalization, max_shift)
            return _apply_shift(frame, shift), shift

        template = _register_in_chunks(T, bin_width, workers, _process_one, registered, shifts, template)
        read_source = None  # later iterations refine `registered` in place

    return registered, shifts, template, initial_template


def _patch_centers(size: int, grid_size: int) -> np.ndarray:
    n_patches = max(1, round(size / grid_size))
    edges = np.linspace(0, size, n_patches + 1)
    return 0.5 * (edges[:-1] + edges[1:]), edges.astype(int)


def _low_signal_patches(
    template: np.ndarray, y_edges: np.ndarray, x_edges: np.ndarray, min_relative_std: float
) -> list[tuple[int, int]]:
    """(i, j) indices of patches whose standard deviation in ``template``
    is below ``min_relative_std`` times the whole template's standard
    deviation. Such patches have little texture for phase correlation to
    lock onto."""
    global_std = template.std()
    if global_std == 0:
        return []
    ny, nx = len(y_edges) - 1, len(x_edges) - 1
    low = []
    for i in range(ny):
        for j in range(nx):
            r0, r1 = y_edges[i], y_edges[i + 1]
            c0, c1 = x_edges[j], x_edges[j + 1]
            if template[r0:r1, c0:c1].std() < min_relative_std * global_std:
                low.append((i, j))
    return low


def _estimate_patch_shift_field(
    template: np.ndarray,
    frame: np.ndarray,
    y_edges: np.ndarray,
    x_edges: np.ndarray,
    rigid_shift: np.ndarray,
    max_dev: float,
    upsample_factor: int,
    normalization: str | None,
) -> np.ndarray:
    """Per-patch (dy, dx) shift estimates, each component clipped to within
    ``max_dev`` of the whole-frame ``rigid_shift``."""
    ny, nx = len(y_edges) - 1, len(x_edges) - 1
    patch_shift = np.zeros((ny, nx, 2))
    for i in range(ny):
        r0, r1 = y_edges[i], y_edges[i + 1]
        for j in range(nx):
            c0, c1 = x_edges[j], x_edges[j + 1]
            p_shift = _estimate_shift(
                template[r0:r1, c0:c1], frame[r0:r1, c0:c1], upsample_factor, normalization, max_shift=np.inf
            )
            patch_shift[i, j] = np.clip(p_shift, rigid_shift - max_dev, rigid_shift + max_dev)
    return patch_shift


def _warn_if_low_signal(
    template: np.ndarray, y_edges: np.ndarray, x_edges: np.ndarray, min_patch_contrast: float
) -> None:
    """Warns about patches with too little contrast for reliable phase
    correlation (typically blank background in sparse movies). Does
    nothing if ``min_patch_contrast <= 0``."""
    if min_patch_contrast <= 0:
        return
    ny, nx = len(y_edges) - 1, len(x_edges) - 1
    low_signal = _low_signal_patches(template, y_edges, x_edges, min_patch_contrast)
    if not low_signal:
        return
    warnings.warn(
        f"patch_motion_correct: {len(low_signal)}/{ny * nx} patch(es) "
        f"{low_signal} have local contrast below {min_patch_contrast:.0%} of "
        "the reference template's overall std -- their shift estimates may "
        "be unreliable. Consider a larger grid_size (fewer, bigger patches).",
        stacklevel=3,
    )


def _upsample_shift_field(
    patch_shift: np.ndarray, y_centers: np.ndarray, x_centers: np.ndarray, H: int, W: int
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly upsamples a coarse (ny, nx, 2) per-patch shift grid to
    smooth (H, W) per-pixel displacement fields, returned as (disp_y,
    disp_x)."""
    ny, nx = patch_shift.shape[:2]
    y_query = np.interp(np.arange(H), y_centers, np.arange(ny)) if ny > 1 else np.zeros(H)
    x_query = np.interp(np.arange(W), x_centers, np.arange(nx)) if nx > 1 else np.zeros(W)
    yq, xq = np.meshgrid(y_query, x_query, indexing="ij")
    disp_y = map_coordinates(patch_shift[..., 0], [yq, xq], order=1, mode="nearest")
    disp_x = map_coordinates(patch_shift[..., 1], [yq, xq], order=1, mode="nearest")
    return disp_y, disp_x


def patch_motion_correct(
    movie: np.ndarray,
    template: np.ndarray | None = None,
    grid_size: int = 32,
    max_shift: float = 15.0,
    max_dev: float = 3.0,
    upsample_factor: int = 50,
    bin_width: int = 200,
    init_batch: int = 100,
    n_iter: int = 1,
    phase_flag: bool = False,
    min_patch_contrast: float = 0.1,
    max_workers: int | None = None,
    output: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Piecewise-rigid (non-rigid) motion correction, a port of
    NoRMCorre's non-rigid path. Splits each frame into a grid of
    non-overlapping patches about ``grid_size`` pixels on a side and
    estimates a shift per patch (within ``max_dev`` of the whole-frame
    rigid shift). The frame is then warped with a per-pixel displacement
    field upsampled bilinearly from the patch shifts, instead of
    NoRMCorre's blending of overlapping patches.

    ``movie`` is (H, W, T). Returns ``(registered_movie, shift_fields,
    template, initial_template)``. ``shift_fields`` is (T, n_patches_y,
    n_patches_x, 2): the coarse per-patch shifts before upsampling, summed
    over iterations.

    ``min_patch_contrast`` (default 0.1): warns, without failing, if any
    patch of the initial template has too little contrast for phase
    correlation (see _low_signal_patches). Pass 0 to disable. ``output``,
    if given, is written into instead of an in-RAM working copy (see
    _setup_registration).
    """
    normalization = "phase" if phase_flag else None
    registered, read_source, template, initial_template, T, workers = _setup_registration(
        movie, template, init_batch, bin_width, max_workers, output
    )
    H, W = registered.shape[:2]

    y_centers, y_edges = _patch_centers(H, grid_size)
    x_centers, x_edges = _patch_centers(W, grid_size)
    ny, nx = len(y_centers), len(x_centers)
    _warn_if_low_signal(initial_template, y_edges, x_edges, min_patch_contrast)

    shift_fields = np.zeros((T, ny, nx, 2))

    for _ in range(n_iter):
        source = read_source if read_source is not None else registered

        def _process_one(t: int, chunk_template: np.ndarray, _source: np.ndarray = source) -> tuple[np.ndarray, np.ndarray]:
            frame = np.asarray(_source[:, :, t], dtype=np.float32)  # see rigid_motion_correct's _process_one
            rigid_shift = _estimate_shift(chunk_template, frame, upsample_factor, normalization, max_shift)
            patch_shift = _estimate_patch_shift_field(
                chunk_template, frame, y_edges, x_edges, rigid_shift, max_dev, upsample_factor, normalization
            )
            disp_y, disp_x = _upsample_shift_field(patch_shift, y_centers, x_centers, H, W)
            return _apply_displacement_field(frame, disp_y, disp_x), patch_shift

        template = _register_in_chunks(T, bin_width, workers, _process_one, registered, shift_fields, template)
        read_source = None  # later iterations refine `registered` in place

    return registered, shift_fields, template, initial_template


def motion_correct(
    movie: np.ndarray, method: str = "rigid", **kwargs
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dispatches to ``rigid_motion_correct``, ``patch_motion_correct``,
    or ``patchwarp_motion_correct`` by name. Stage tabs and pipelines call
    this one entry point, so the algorithm is a parameter instead of a
    different function to import."""
    if method == "rigid":
        return rigid_motion_correct(movie, **kwargs)
    if method == "patch":
        return patch_motion_correct(movie, **kwargs)
    if method == "patchwarp":
        from .patchwarp import patchwarp_motion_correct  # deferred: patchwarp imports rigid_motion_correct from here

        return patchwarp_motion_correct(movie, **kwargs)
    raise ValueError(f"Unknown motion correction method: {method!r} (expected 'rigid', 'patch', or 'patchwarp')")
