"""Disk-backed (H, W, T) arrays stored as FITS files, for a stage's chunked
Commit output when the input movie is memory-mapped and too large for an
in-RAM result.

astropy's ``HDUList[0].data``, even with ``memmap=True``, is not a
``numpy.memmap``: it is a view onto a plain ``mmap.mmap`` (``arr.base.base``)
and fails ``isinstance(array, np.memmap)``. ``orbitapp.io.is_memmap`` is the
check the app uses to choose the bounded-memory chunked path, so that would
break for every committed FITS output. The functions below therefore use
astropy only for the header (so the files are standard FITS) and open the
data as a ``numpy.memmap`` at the byte offset astropy reports.

Supported dtypes are those FITS stores natively (its BITPIX values): float32,
float64, int16, int32, int64 and uint8. For uint16/32/64, astropy's writer
adds a BZERO/BSCALE offset, and astropy then refuses to memory-map the file
("Cannot load a memory-mapped image: BZERO/BSCALE/BLANK header keywords
present"). Stage outputs are floating point (subpixel shifts, filtering and
normalization give continuous values), so callers should convert to float32
before writing.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from astropy.io import fits

_BLOCK_SIZE = 2880  # FITS header/data records are always padded to a multiple of this many bytes


def _round_up_to_block(n_bytes: int) -> int:
    return ((n_bytes + _BLOCK_SIZE - 1) // _BLOCK_SIZE) * _BLOCK_SIZE


def create_fits_memmap(path: str | Path, shape: tuple[int, ...], dtype: np.dtype | type) -> np.memmap:
    """Create a FITS file of the given ``shape`` and ``dtype`` on disk and
    return a writable ``numpy.memmap`` onto its data block. The full array
    is never held in RAM: a header with a zero-length data block is
    written, then the file is extended to full size with one seek and a
    1-byte write. The caller writes into slices of the returned array (e.g.
    one time chunk at a time) and should call ``.flush()`` when done.

    FITS data is big-endian, so the memmap's dtype is too (e.g. ``>f4`` for
    float32). numpy byte-swaps values written into it, so callers need no
    special handling.
    """
    path = str(path)
    dtype = np.dtype(dtype).newbyteorder(">")

    # A stub with 0 rows along the first axis, so tofile() writes only the
    # header (a few KB). NAXIS1..NAXISn are then set to the final shape (FITS
    # axis order is numpy's shape reversed) before the file is extended.
    stub_shape = (0,) + tuple(shape[1:])
    hdu = fits.PrimaryHDU(data=np.zeros(stub_shape, dtype=dtype))
    header = hdu.header
    while len(header) < (36 * 4 - 1):  # reserve header room so later edits do not need a rewrite
        header.append()
    for i, dim in enumerate(reversed(shape), start=1):
        header[f"NAXIS{i}"] = dim
    header.tofile(path, overwrite=True)

    header_bytes = os.path.getsize(path)
    data_bytes = int(np.prod(shape)) * dtype.itemsize
    with open(path, "rb+") as f:
        f.seek(header_bytes + _round_up_to_block(data_bytes) - 1)
        f.write(b"\0")

    return np.memmap(path, dtype=dtype, mode="r+", offset=header_bytes, shape=tuple(shape))


def open_fits_memmap(path: str | Path, mode: str = "r") -> np.memmap:
    """Open the primary data block of a FITS file (e.g. one written by
    ``create_fits_memmap``) as a ``numpy.memmap``. ``mode`` is passed to
    ``numpy.memmap`` (``"r"`` read-only, ``"r+"`` to keep writing)."""
    path = str(path)
    with fits.open(path, memmap=True) as hdul:
        data = hdul[0].data
        shape, dtype = data.shape, data.dtype
        offset = hdul.fileinfo(0)["datLoc"]
    return np.memmap(path, dtype=dtype, mode=mode, offset=offset, shape=shape)
