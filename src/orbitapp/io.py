"""Movie loading for orbitapp: a TIFF stack or folder, .npy, .h5/.hdf5 or
.mat file is loaded as a single (H, W, T) array. Adapted from pyGraFT's
graftapp/io.py. Each loader imports its format library when called, so
importing this module does not require all of them (tests/test_io.py uses
importorskip for the same reason).
"""

from __future__ import annotations

import tempfile
import urllib.request
import warnings
from pathlib import Path

import numpy as np

# Dropbox share links serve an HTML preview page unless dl=1 asks for the
# raw file. No API or login is needed.
_DEFAULT_DATASET_URL = (
    "https://www.dropbox.com/scl/fi/agql0ng6zbilpmf5dk4cw/file_00001.tif"
    "?rlkey=67fjgkves4y9rj2msd3cvg40d&st=t6p7taa4&dl=1"
)
DEFAULT_DATASET_PATH = Path(tempfile.gettempdir()) / "orbit_gui_default_dataset.tif"


def load_default_dataset(mmap: bool = False) -> np.ndarray:
    """Load the example movie. It is downloaded from Dropbox into the
    temp directory the first time, and later calls (including from later
    app launches) reuse that file."""
    if not DEFAULT_DATASET_PATH.exists():
        urllib.request.urlretrieve(_DEFAULT_DATASET_URL, DEFAULT_DATASET_PATH)
    return load_movie(DEFAULT_DATASET_PATH, mmap=mmap)


def load_movie(path: str | Path, mmap: bool = False) -> np.ndarray:
    """Load a movie, returning a (H, W, T) array.

    By default the result is a contiguous in-RAM array, not a memmap view,
    even though _load_tiff_stack tries memmap first. A memmap is read from
    disk when first touched, and that touch was MovieSliderWidget.show_movie's
    histogram on the GUI thread (5 s measured, with no busy bar). Reading
    here instead puts the cost inside this function, which callers run in a
    background FunctionWorker with a busy indicator.

    ``mmap=True`` keeps the movie disk-backed, for files too large for RAM.
    Only single .tif/.tiff files and .npy support this. TIFF folders, .h5
    and .mat are loaded fully into RAM with a warning.
    """
    path = Path(path)
    if path.is_dir():
        movie = _load_tiff_folder(path)
        if mmap:
            warnings.warn(
                f"Memory mapping requested but a folder of TIFF frames ({path}) has no single "
                "memmap-able file -- loaded fully into RAM instead.", stacklevel=2,
            )
    else:
        suffix = path.suffix.lower()
        if suffix in (".tif", ".tiff"):
            movie = _load_tiff_stack(path, mmap=mmap)
        elif suffix == ".npy":
            movie = np.load(path, mmap_mode="r") if mmap else np.load(path)
        elif suffix in (".h5", ".hdf5"):
            movie = _load_h5(path)
            if mmap:
                warnings.warn(
                    f"Memory mapping requested but .h5/.hdf5 isn't yet supported for it ({path}) "
                    "-- loaded fully into RAM instead.", stacklevel=2,
                )
        elif suffix == ".mat":
            movie = _load_mat(path)
            if mmap:
                warnings.warn(
                    f"Memory mapping requested but .mat isn't yet supported for it ({path}) "
                    "-- loaded fully into RAM instead.", stacklevel=2,
                )
        else:
            raise ValueError(f"Unsupported file type: {suffix!r}")
    # _load_tiff_stack tries tifffile.memmap() even when mmap=False (one
    # fewer copy), so a memmap here does not mean the caller asked for one.
    # Return it disk-backed only when mmap=True; otherwise copy it into RAM.
    if mmap and isinstance(movie, np.memmap):
        return movie
    return np.ascontiguousarray(movie)


def is_memmap(array: np.ndarray) -> bool:
    """Whether ``array`` is disk-backed (numpy.memmap) rather than in RAM.
    Stage tabs and widgets use this to choose the bounded-memory chunked
    path, instead of a separate "memmap mode" flag that could disagree with
    the loaded data."""
    return isinstance(array, np.memmap)


def preview_slice(movie: np.ndarray, max_frames: int = 5000) -> np.ndarray:
    """The first ``max_frames`` frames of ``movie`` as a memmap view (no
    copy) when ``movie`` is disk-backed and longer than that, otherwise
    ``movie`` unchanged. Used wherever a movie reaches a viewer
    (MovieSliderWidget.show_movie and its popouts), because those compute a
    pixel histogram over the whole array, which would read a memmap movie
    from disk in full."""
    if is_memmap(movie) and movie.shape[-1] > max_frames:
        return movie[:, :, :max_frames]
    return movie


def _load_tiff_stack(path: Path, mmap: bool = False) -> np.ndarray:
    import tifffile

    try:
        # With mmap=False, load_movie() copies the result into RAM right
        # away, but copying from the mapped file is one copy fewer than
        # imread() (a new buffer) followed by moveaxis/ascontiguousarray (a
        # second copy). With mmap=True the movie stays disk-backed.
        arr = tifffile.memmap(str(path), mode="r")
    except Exception:
        # Most multi-page stacks cannot be memory-mapped, because per-page
        # metadata (IFDs) between frames breaks contiguity. Load into RAM.
        arr = tifffile.imread(path)
        if mmap:
            warnings.warn(
                f"Memory mapping requested but {path} isn't memmap-able (non-contiguous TIFF "
                "layout) -- loaded fully into RAM instead.", stacklevel=3,
            )
    if arr.ndim == 2:
        arr = arr[None, ...]
    return np.moveaxis(arr, 0, -1)  # (T, H, W) -> (H, W, T), a view either way


def _load_tiff_folder(path: Path) -> np.ndarray:
    import tifffile

    files = sorted(path.glob("*.tif")) + sorted(path.glob("*.tiff"))
    if not files:
        raise ValueError(f"No .tif/.tiff files found in {path}")
    return np.stack([tifffile.imread(f) for f in files], axis=-1)  # (H, W, n_files)


def _pick_largest_array(candidates: dict) -> np.ndarray:
    """The array with the most elements among the variables of a loaded
    .h5/.mat file. The movie is far larger than any metadata stored with it
    (frame rate, notes, ROI info), so this is more reliable than taking
    whichever key sorts first."""
    arrays = {key: np.asarray(value) for key, value in candidates.items()}
    return arrays[max(arrays, key=lambda key: arrays[key].size)]


def _load_h5(path: Path) -> np.ndarray:
    import h5py

    with h5py.File(path, "r") as f:
        candidates = {k: f[k][()] for k in f.keys() if isinstance(f[k], h5py.Dataset)}
        if not candidates:
            raise ValueError(f"No datasets found in {path}")
        return _pick_largest_array(candidates)


def _load_mat(path: Path) -> np.ndarray:
    from scipy.io import loadmat

    try:
        data = loadmat(path)
    except NotImplementedError:
        # MATLAB v7.3+ .mat files are HDF5, which scipy's reader cannot
        # open (it raises this error). h5py can, with two MATLAB-specific
        # differences from a plain .h5 file: arrays come back with axes
        # reversed relative to MATLAB's size() (HDF5 is row-major, MATLAB
        # column-major; .T undoes it), and cell arrays and strings are
        # stored in a "#refs#" group that must be skipped.
        import h5py

        with h5py.File(path, "r") as f:
            candidates = {
                k: f[k][()] for k in f.keys() if not k.startswith("#") and isinstance(f[k], h5py.Dataset)
            }
            if not candidates:
                raise ValueError(f"No variables found in {path}")
            return _pick_largest_array(candidates).T

    candidates = {k: v for k, v in data.items() if not k.startswith("__")}
    if not candidates:
        raise ValueError(f"No variables found in {path}")
    return _pick_largest_array(candidates)
