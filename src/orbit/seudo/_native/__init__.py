"""Optional compiled version of the per-cell FISTA solve. fista_native.cpp
is a C++ port of this project's own fista_nonneg_weighted_l1 (solver.py),
not the upstream `seudo` package's native solver, which measured slower.
See the header comment of fista_native.cpp for details.

estimate.py's _setup_cell_window and _solve_one_frame_cell fall back to the
pure-Python solver when NATIVE_AVAILABLE is False. That is the case until
someone runs `bash build_native.sh` in this directory, which needs a C++14
compiler, pybind11 and FFTW3 (see the script's header comment)."""

from __future__ import annotations

try:
    from . import _fista_native
    NATIVE_AVAILABLE = True
except ImportError:
    _fista_native = None
    NATIVE_AVAILABLE = False


def make_native_blob_conv(kernel, n_y: int, n_x: int):
    """A BlobConv handle for an (n_y, n_x) cell window. Build it once per
    cell setup and reuse it for every frame solved against that window (see
    the BlobConv comment in fista_native.cpp). Only call this when
    NATIVE_AVAILABLE is True."""
    return _fista_native.BlobConv(kernel, n_y, n_x)


def fista_native(conv, rois, b, lam, tol: float, max_iter: int, l0: float = 1.0):
    """Solve minimize_{x>=0} 0.5*||Ax-b||^2 + lam.x given a pre-built
    BlobConv (see make_native_blob_conv). Same problem and algorithm as
    fista_nonneg_weighted_l1 (solver.py), compiled. Returns
    (weights, n_iter, L). When the operator does not change between calls
    (e.g. the same known cell's window, frame to frame), pass L back in as
    the next call's l0 so the backtracking search does not have to find the
    same step size again. Only call this when NATIVE_AVAILABLE is True."""
    return _fista_native.fista_native(conv, rois, b, lam, tol, max_iter, l0)
