import tracemalloc
import warnings

import numpy as np
import pytest

pytest.importorskip("PySide6")

from movieslider.algorithms import contrast  # noqa: E402
from movieslider.gui.movie_slider_widget import MovieSliderWidget  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orbitapp.widgets import movie_contrast  # noqa: E402 -- importing orbitapp.widgets installs it


@pytest.fixture(scope="module", autouse=True)
def qapp():
    return QApplication.instance() or QApplication([])


def _roiapp_0_1_0_rebin_frames(movie, group_size):
    # movieslider.algorithms.contrast.rebin_frames as roiapp 0.1.0 ships it.
    movie = np.asarray(movie, dtype=np.float64)
    n_frames = movie.shape[-1]
    n_groups = -(-n_frames // group_size)
    pad = n_groups * group_size - n_frames
    if pad:
        pad_shape = movie.shape[:-1] + (pad,)
        movie = np.concatenate([movie, np.full(pad_shape, np.nan)], axis=-1)
    grouped = movie.reshape(movie.shape[:-1] + (n_groups, group_size))
    return np.nanmean(grouped, axis=-1)


def test_importing_orbitapp_widgets_replaces_movieslider_rebin_frames():
    assert contrast.rebin_frames is movie_contrast.rebin_frames


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_frames", [29, 30, 600, 613])
def test_rebin_frames_returns_what_roiapps_returns(monkeypatch, n_frames, dtype):
    # A budget of 2 groups per block, so a long movie takes many blocks; a
    # short last group when n_frames isn't a multiple of 30; scattered
    # NaNs; and one all-NaN group (NaN either way, with numpy's "Mean of
    # empty slice" warning).
    monkeypatch.setattr(movie_contrast, "_BLOCK_BYTES", 2 * 8 * 30 * 7 * 5)
    rng = np.random.default_rng(0)
    movie = (rng.random((7, 5, n_frames)) * 100).astype(dtype)
    movie[1, 2, ::7] = np.nan
    movie[3, 4, :30] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        want = _roiapp_0_1_0_rebin_frames(movie, 30)
        got = movie_contrast.rebin_frames(movie, 30)
    np.testing.assert_array_equal(got, want)


def test_showing_a_long_movie_needs_no_float64_copy_of_it():
    # Every movie player builds its contrast histogram from the 30-frame
    # means of the whole movie it is given (the Load tab's shows each
    # movie right after it loads). roiapp 0.1.0's rebin_frames built them
    # from a float64 copy of the movie, a padded copy of that (1210 frames
    # leave the last group short) and np.nanmean's copy: about 4.5x a
    # float32 movie in new allocations.
    rng = np.random.default_rng(1)
    movie = rng.random((500, 100, 1210), dtype=np.float32) * 100
    widget = MovieSliderWidget()

    tracemalloc.start()
    widget.show_movie(movie)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < movie.nbytes, f"peak {peak / movie.nbytes:.2f}x the float32 movie"
