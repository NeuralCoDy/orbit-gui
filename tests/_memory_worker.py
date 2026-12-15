"""Runs one pipeline stage on a synthetic movie in its own process.
test_memory_usage.py launches it as a subprocess so each measurement starts
in a fresh process, unaffected by earlier tests in the same pytest session.
The parent measures peak memory by polling /proc/<pid>/status (VmHWM). The
ru_maxrss value printed at the end is not used by the tests, because it can
be inflated by the parent's memory (see test_memory_usage.py).
"""

from __future__ import annotations

import resource
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402


def _random(shape: tuple[int, ...], dtype: str) -> np.ndarray:
    rng = np.random.default_rng(0)
    if np.issubdtype(np.dtype(dtype), np.integer):
        high = min(4000, int(np.iinfo(np.dtype(dtype)).max))
        return rng.integers(0, high, size=shape, dtype=dtype)
    return rng.standard_normal(shape).astype(dtype) * 100 + 500


def _make_movie(height: int, width: int, n_frames: int, dtype: str) -> np.ndarray:
    return _random((height, width, n_frames), dtype)


def _make_volume(n_frames: int, length: int, width: int, depth: int, dtype: str) -> np.ndarray:
    return _random((n_frames, length, width, depth), dtype)


def _run(stage: str, height: int, width: int, n_frames: int, dtype: str, n_stages: int = 5) -> None:
    if stage == "motion_rigid_3d":
        # Whole-volume 3D rigid registration on a (T, L, W, D) movie. Like
        # "motion_rigid" but for volumetric data, which once ran out of
        # memory in a real session. The trailing arg (n_stages' slot) is the
        # depth D here. init_batch is capped as MotionCorrectionTab caps it,
        # so the initial median template does not scan every volume.
        from orbit.motion_correction_3d import rigid_motion_correct_3d

        volume = _make_volume(n_frames, height, width, n_stages, dtype)
        rigid_motion_correct_3d(volume, bin_width=200, n_iter=1, init_batch=min(n_frames, 30))
        return

    _PROJECTIONS_3D = {
        "proj_mean_3d": "mean_projection_volumetric",
        "proj_median_3d": "median_projection_volumetric",
        "proj_variance_3d": "variance_projection_volumetric",
        "proj_fano_3d": "fano_factor_projection_volumetric",
        "proj_mode_3d": "mode_projection_volumetric",
    }
    if stage in _PROJECTIONS_3D:
        import orbit.projections as projections

        volume = _make_volume(n_frames, height, width, n_stages, dtype)
        getattr(projections, _PROJECTIONS_3D[stage])(volume)
        return

    _PROJECTIONS_2D = {
        "proj_mean": "mean_projection",
        "proj_median": "median_projection",
        "proj_variance": "variance_projection",
        "proj_fano": "fano_factor_projection",
        "proj_local_corr": "local_correlation_projection",
        "proj_mode": "mode_projection",
    }
    if stage in _PROJECTIONS_2D:
        import orbit.projections as projections

        movie = _make_movie(height, width, n_frames, dtype)
        getattr(projections, _PROJECTIONS_2D[stage])(movie)
        return

    movie = _make_movie(height, width, n_frames, dtype)

    if stage == "motion_rigid":
        from orbit.motion_correction import rigid_motion_correct

        rigid_motion_correct(movie, bin_width=200, n_iter=1)
    elif stage == "motion_rigid_memmap":
        # The chunked path used at Commit (StageTab._chunked_commit /
        # MotionCorrectionTab._chunked_commit). Input is a real memmap and
        # output is a new FITS-backed memmap written chunk by chunk, so peak
        # RSS should depend on chunk size, not total frame count.
        from orbitapp.fits_io import create_fits_memmap
        from orbitapp.io import load_movie
        from orbit.motion_correction import rigid_motion_correct

        with tempfile.TemporaryDirectory() as d:
            src_path = Path(d) / "movie.npy"
            np.save(src_path, movie)
            source = load_movie(src_path, mmap=True)
            output = create_fits_memmap(Path(d) / "out.fits", source.shape, np.float32)
            rigid_motion_correct(source, bin_width=50, n_iter=1, output=output)
            output.flush()
    elif stage == "motion_patch":
        from orbit.motion_correction import patch_motion_correct

        patch_motion_correct(movie, grid_size=32, bin_width=200, n_iter=1, min_patch_contrast=0)
    elif stage == "cnmf":
        from orbit.cnmf import cnmf_source_extraction

        cnmf_source_extraction(movie.astype(np.float64), n_components=8, n_iterations=1)
    elif stage == "patch_cnmf":
        from orbit.cnmf import patch_cnmf_source_extraction

        patch_cnmf_source_extraction(
            movie.astype(np.float64), patch_size=(80, 80), overlap=20, n_components_per_patch=6, n_iterations=1
        )
    elif stage == "graft":
        from orbit.roi_extraction_graft import graft_source_extraction

        graft_source_extraction(movie.astype(np.float64), n_dict=10)
    elif stage == "patch_graft":
        from orbit.roi_extraction_graft import patch_graft_source_extraction

        patch_graft_source_extraction(
            movie.astype(np.float64), patch_size=(80, 80), overlap=(20, 20), n_dict_per_patch=6,
        )
    elif stage == "gui_pipeline":
        _run_gui_pipeline(movie, n_stages)
    elif stage == "patchwarp":
        from orbit.patchwarp import patchwarp_motion_correct

        patchwarp_motion_correct(movie.astype(np.float64), grid_size=2, ecc_iterations=20, max_workers=4)
    else:
        raise ValueError(f"unknown stage: {stage!r}")


def _run_gui_pipeline(movie: np.ndarray, n_stages: int) -> None:
    """Runs ``n_stages`` real StageTab commits in sequence (Motion Correction
    -> Mask -> Denoising -> Normalization -> Detrending). This is the GUI-layer
    counterpart of the algorithm stages above. It catches movies kept alive
    by StageTab/FunctionWorker references (self._input_movie, the panel's
    "after" movie, FunctionWorker.args/kwargs), not memory use inside one
    algorithm. See the docstrings of StageTab._clear_stale_candidate and
    FunctionWorker for the bug: without them, every StageTab-derived tab
    keeps its full-size input/candidate movie alive for the rest of the app's
    lifetime after one click of Apply. On a real 5-stage run with a ~1GB
    dataset this wasted ~9.4GB, plus ~5GB held by finished FunctionWorker
    instances that were still referenced. ``n_stages`` lets
    test_memory_usage.py compare the peak RSS of a short and a long pipeline
    instead of checking one absolute number, which is what catches memory
    that grows with pipeline depth."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    # The QApplication singleton stays alive globally once constructed (as
    # in the tests' ``QApplication.instance() or QApplication([])`` qapp
    # fixtures, e.g. tests/test_stage_tab.py), so no local reference is
    # needed.
    QApplication.instance() or QApplication([])

    from orbitapp.state import AppState
    from orbitapp.tabs.denoising_tab import DenoisingTab
    from orbitapp.tabs.detrending_tab import DetrendingTab
    from orbitapp.tabs.mask_tab import MaskTab
    from orbitapp.tabs.motion_correction_tab import MotionCorrectionTab
    from orbitapp.tabs.normalization_tab import NormalizationTab

    def _wait(tab) -> None:
        if tab.worker is not None:
            tab.worker.wait(30000)
        for _ in range(50):
            QApplication.processEvents()

    state = AppState()
    state.load("movie.npy", movie.astype(np.float64))
    all_tabs = [
        MotionCorrectionTab(state), MaskTab(state), DenoisingTab(state),
        NormalizationTab(state), DetrendingTab(state),
    ]
    tabs = all_tabs[:n_stages]
    for t in tabs:
        t.on_data_loaded()

    for tab in tabs:
        tab._apply()
        _wait(tab)
        if tab._pending_result is None:
            continue
        tab._commit()
        _wait(tab)
        for other in tabs:
            other.on_data_loaded()


if __name__ == "__main__":
    _stage, _h, _w, _t, _dtype = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    # optional trailing arg: number of StageTab commits for "gui_pipeline"
    # (see _run_gui_pipeline), or the depth D for "motion_rigid_3d" and the
    # "proj_*_3d" stages. Every other stage ignores it.
    _n_stages = int(sys.argv[6]) if len(sys.argv) > 6 else 5
    _run(_stage, _h, _w, _t, _dtype, _n_stages)
    # ru_maxrss is in KB on Linux and bytes on macOS; this repo targets Linux.
    print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
