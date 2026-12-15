"""Loading for volumetric (time x length x width x depth) movies, separate
from orbitapp.io's (H, W, T) loader and used when the Load tab's
"Volumetric" toggle is on (see AppState.volumetric). It reuses
orbitapp.fits_io.open_fits_memmap for memory mapping and orbitapp.io.is_memmap
to detect it, and does not change the 2D loading path.

Two source formats, both giving a (T, L, W, D) array:

load_volumetric_movie: a single 4D FITS file with that shape. astropy
already converts between FITS's reversed axis order and numpy's (a
(T, L, W, D) array written with fits.PrimaryHDU reads back with the same
shape), so no axis handling is needed.

load_volumetric_tiff_folder: a folder of TIFF files. A folder does not
say where one volume ends and the next begins, so the caller chooses with
the ``mode`` argument (orbitapp.widgets.volumetric_load_dialog asks the
user).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Callable

import numpy as np
from astropy.io import fits

from .fits_io import open_fits_memmap
from .io import is_memmap

ONE_VOLUME_PER_STACK = "one_volume_per_stack"
INTERLEAVED = "interleaved"


def preview_slice_volumetric(
    movie: np.ndarray, max_frames: int = 5000, max_voxels: int | None = None
) -> np.ndarray:
    """The leading timepoints of a (T, L, W, D) ``movie`` as a view (no
    copy), like orbitapp.io.preview_slice but cut along axis 0, since
    volumetric movies put time first.

    ``max_frames`` only trims a disk-backed movie, as in preview_slice.
    ``max_voxels``, if given, also trims any movie (memmap or in RAM) to at
    most that many voxels, keeping at least one timepoint. A frame count
    alone is not enough for a large volume, where a few (L, W, D)
    timepoints take many GB once converted to float for registration.
    Callers that run per-voxel computation on the preview (the stage tabs'
    Apply) pass it; display-only callers do not."""
    T = movie.shape[0]
    limit = T
    if is_memmap(movie) and T > max_frames:
        limit = max_frames
    if max_voxels is not None:
        per_timepoint = movie.size // T
        limit = min(limit, max(1, max_voxels // per_timepoint))
    return movie[:limit] if limit < T else movie


def load_volumetric_movie(path: str | Path, mmap: bool = False) -> np.ndarray:
    """Load a 4D (T, L, W, D) volumetric movie from a FITS file.

    ``mmap=True`` keeps it disk-backed through
    orbitapp.fits_io.open_fits_memmap. If astropy refuses to memory-map the
    file (a ValueError, e.g. for unsigned-integer data stored with a
    BZERO/BSCALE offset; see fits_io.py), it is loaded into RAM with a
    warning.
    """
    path = Path(path)
    if mmap:
        try:
            movie = open_fits_memmap(path, mode="r")
        except ValueError as exc:
            warnings.warn(
                f"Memory mapping requested but {path} can't be memory-mapped ({exc}) -- loaded "
                "fully into RAM instead.", stacklevel=2,
            )
            movie = _load_full(path)
    else:
        movie = _load_full(path)

    if movie.ndim != 4:
        raise ValueError(f"Expected a 4D (T, L, W, D) volumetric FITS file, got shape {movie.shape} from {path}")
    return movie


def _load_full(path: Path) -> np.ndarray:
    with fits.open(path) as hdul:
        return np.ascontiguousarray(hdul[0].data)


def load_volumetric_tiff_folder(
    path: str | Path, mode: str, depth: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Load every TIFF file in ``path`` (.tif files sorted by name, then
    .tiff files) as a (T, L, W, D) volumetric movie. ``mode`` sets how
    files map to volumes:

    ``ONE_VOLUME_PER_STACK``: each file is one volume at one time point.
    T is the number of files. Each file's pages are the D slices of shape
    (L, W). Every file must have the same shape; a single-page file is a
    1-slice volume.

    ``INTERLEAVED``: all pages of all files, in file then page order, form
    one sequence of 2D slices, and every ``depth`` consecutive slices
    make one volume. ``depth`` is required and must divide the total slice
    count.

    Most of the time goes to TIFF decompression (tens of seconds per file
    for a large compressed stack), one file at a time. ``progress_callback``,
    if given, is called as ``(files_read, total_files)`` after each file.
    """
    import tifffile

    path = Path(path)
    files = sorted(path.glob("*.tif")) + sorted(path.glob("*.tiff"))
    if not files:
        raise ValueError(f"No .tif/.tiff files found in {path}")

    stacks = []
    for i, f in enumerate(files):
        stack = tifffile.imread(f)
        if stack.ndim == 2:
            stack = stack[None, ...]  # a single-page file is a 1-slice stack
        elif stack.ndim != 3:
            raise ValueError(f"Expected a 2D or 3D (page, H, W) TIFF stack, got shape {stack.shape} from {f}")
        stacks.append(stack)  # each (n_pages, L, W)
        if progress_callback is not None:
            progress_callback(i + 1, len(files))

    if mode == ONE_VOLUME_PER_STACK:
        shapes = {s.shape for s in stacks}
        if len(shapes) > 1:
            raise ValueError(
                f"One volume per TIFF stack requires every file to share the same shape, got: "
                f"{ {str(f.name): s.shape for f, s in zip(files, stacks)} }"
            )
        return np.stack([np.moveaxis(s, 0, -1) for s in stacks], axis=0)  # (T, L, W, D)

    if mode == INTERLEAVED:
        if not depth or depth < 1:
            raise ValueError("depth (slices per volume) is required for interleaved mode")
        flat = np.concatenate(stacks, axis=0)  # (total_slices, L, W)
        total_slices = flat.shape[0]
        if total_slices % depth != 0:
            raise ValueError(
                f"Total slice count ({total_slices}) across all files isn't an exact multiple of "
                f"depth ({depth})"
            )
        volumes = flat.reshape(total_slices // depth, depth, *flat.shape[1:])  # (T, D, L, W)
        return np.moveaxis(volumes, 1, -1)  # (T, L, W, D)

    raise ValueError(f"Unknown mode: {mode!r} (expected {ONE_VOLUME_PER_STACK!r} or {INTERLEAVED!r})")
