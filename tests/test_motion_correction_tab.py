import functools

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from orbitapp.io import is_memmap, load_movie  # noqa: E402
from orbitapp.state import AppState  # noqa: E402
from orbitapp.tabs.motion_correction_tab import MotionCorrectionTab  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def qapp():
    return QApplication.instance() or QApplication([])


def _wait(worker, timeout=15000):
    if worker is not None:
        worker.wait(timeout)
    for _ in range(50):
        QApplication.processEvents()


def _memmapped_movie(tmp_path, height=16, width=16, n_frames=40, seed=0):
    rng = np.random.default_rng(seed)
    movie = gaussian_filter(rng.standard_normal((height, width, n_frames)), (2, 2, 0)).astype(np.float32) * 10 + 100
    path = tmp_path / "movie.npy"
    np.save(path, movie)
    return path, load_movie(path, mmap=True)


def test_rigid_commit_of_a_memmap_movie_produces_a_fits_memmap_covering_the_whole_movie(tmp_path):
    path, movie = _memmapped_movie(tmp_path, n_frames=30)
    state = AppState()
    state.load(str(path), movie)
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()

    tab.method_combo.setCurrentText("Rigid")
    tab.max_shift_spin.setValue(5.0)
    tab.upsample_spin.setValue(10)
    tab._chunk_frames = 8  # small, so a 30-frame movie spans multiple chunks
    tab._apply()
    _wait(tab.worker)
    assert tab.commit_controls.commit_btn.isEnabled()

    tab._commit()
    _wait(tab.worker)

    committed = state.active_data()
    assert is_memmap(committed)
    assert committed.shape == movie.shape  # the WHOLE movie, not just the 5000-frame preview
    assert np.all(np.isfinite(np.asarray(committed)))
    assert state.pipeline == ["Load", "Rigid"]


def test_patch_based_commit_of_a_memmap_movie_also_produces_a_fits_memmap(tmp_path):
    path, movie = _memmapped_movie(tmp_path, height=24, width=24, n_frames=20)
    state = AppState()
    state.load(str(path), movie)
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()

    tab.method_combo.setCurrentText("Patch-based (non-rigid)")
    tab.max_shift_spin.setValue(5.0)
    tab.grid_size_spin.setValue(12)
    tab.upsample_spin.setValue(10)
    tab._chunk_frames = 7
    tab._apply()
    _wait(tab.worker)

    tab._commit()
    _wait(tab.worker)

    committed = state.active_data()
    assert is_memmap(committed)
    assert committed.shape == movie.shape


def test_apply_on_a_memmap_movie_only_previews_the_first_5000_frames(tmp_path, monkeypatch):
    path, movie = _memmapped_movie(tmp_path, n_frames=20)
    state = AppState()
    state.load(str(path), movie)
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()

    seen = {}
    real_start = tab._start_worker

    def _spy(m):
        seen["shape"] = m.shape
        real_start(m)

    monkeypatch.setattr(tab, "_start_worker", _spy)
    tab._apply()
    _wait(tab.worker)

    assert seen["shape"][-1] == 20  # movie is shorter than 5000, so preview == whole movie
    assert tab._input_movie.shape[-1] == 20  # commit-time source stays the real (memmap) movie


def test_patchwarp_commit_of_a_memmap_movie_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr("orbitapp.tabs.stage_tab.QMessageBox.critical", lambda *a, **k: None)

    path, movie = _memmapped_movie(tmp_path, n_frames=15)
    state = AppState()
    state.load(str(path), movie)
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()

    tab.method_combo.setCurrentText("PatchWarp (piecewise-affine)")
    tab._apply()
    _wait(tab.worker)

    tab._commit()
    _wait(tab.worker)

    assert state.active_data() is movie  # nothing got committed
    assert tab.commit_controls.commit_btn.isEnabled()  # candidate still there to retry with a different method


def test_non_memmap_movie_commit_is_unaffected_direct_promotion(tmp_path):
    state = AppState()
    movie = gaussian_filter(np.random.default_rng(1).standard_normal((10, 10, 15)), (1, 1, 0))
    state.load("movie.tif", movie)
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()

    tab.method_combo.setCurrentText("Rigid")
    tab._apply()
    _wait(tab.worker)
    tab._commit()

    assert not is_memmap(state.active_data())
    assert state.active_data().shape == movie.shape


def test_current_fingerprint_only_includes_rigid_relevant_params():
    state = AppState()
    tab = MotionCorrectionTab(state)
    tab.method_combo.setCurrentText("Rigid")

    params = tab._current_fingerprint()

    assert set(params) == {"method", "max_shift", "n_iter", "n_components", "upsample_factor", "bin_width"}


def test_current_fingerprint_only_includes_patch_based_relevant_params():
    state = AppState()
    tab = MotionCorrectionTab(state)
    tab.method_combo.setCurrentText("Patch-based (non-rigid)")

    params = tab._current_fingerprint()

    assert set(params) == {
        "method", "max_shift", "n_iter", "n_components", "upsample_factor", "grid_size", "max_dev", "bin_width",
    }


def test_current_fingerprint_only_includes_patchwarp_relevant_params():
    state = AppState()
    tab = MotionCorrectionTab(state)
    tab.method_combo.setCurrentText("PatchWarp (piecewise-affine)")

    params = tab._current_fingerprint()

    assert set(params) == {
        "method", "max_shift", "n_iter", "n_components",
        "patchwarp_grid", "overlap_frac", "ecc_iterations", "pyramid_levels",
    }


def test_current_fingerprint_switching_methods_drops_the_other_methods_fields():
    state = AppState()
    tab = MotionCorrectionTab(state)
    tab.method_combo.setCurrentText("PatchWarp (piecewise-affine)")
    assert "patchwarp_grid" in tab._current_fingerprint()

    tab.method_combo.setCurrentText("Rigid")

    assert "patchwarp_grid" not in tab._current_fingerprint()
    assert "grid_size" not in tab._current_fingerprint()


# -- Volumetric (state.volumetric) path ---------------------------------


def _volumetric_movie(shape=(6, 10, 10, 5), seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return gaussian_filter(rng.standard_normal(shape), (0, 2, 2, 0)).astype(np.float32) * 10 + 100


def _memmapped_volumetric_movie(tmp_path, shape=(20, 8, 8, 4), seed=0):
    fits = pytest.importorskip("astropy.io.fits")
    from orbitapp.volumetric_io import load_volumetric_movie

    movie = _volumetric_movie(shape, seed)
    path = tmp_path / "movie.fits"
    fits.PrimaryHDU(data=movie).writeto(path, overwrite=True)
    return str(path), load_volumetric_movie(path, mmap=True)


def test_on_modality_changed_restricts_method_combo_to_rigid_when_volumetric():
    state = AppState()
    tab = MotionCorrectionTab(state)
    tab.method_combo.setCurrentText("Patch-based (non-rigid)")

    state.volumetric = True
    tab.on_modality_changed()

    assert tab.method_combo.currentText() == "Rigid"
    model = tab.method_combo.model()
    assert not model.item(1).isEnabled()
    assert not model.item(2).isEnabled()

    state.volumetric = False
    tab.on_modality_changed()
    assert model.item(1).isEnabled()
    assert model.item(2).isEnabled()


def test_on_modality_changed_disables_compare_and_sweep_without_a_reload():
    # Regression check: toggling Volumetric on/off (app.py's wiring)
    # calls on_modality_changed directly, with no accompanying
    # on_data_loaded -- both buttons must react to that alone, not just
    # to a fresh load.
    state = AppState()
    state.load("movie.tif", gaussian_filter(np.random.default_rng(5).standard_normal((10, 10, 12)), (1, 1, 0)))
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()
    assert tab.compare_btn.isEnabled()
    assert tab.sweep_btn.isEnabled()

    state.volumetric = True
    tab.on_modality_changed()
    assert not tab.compare_btn.isEnabled()
    assert not tab.sweep_btn.isEnabled()

    state.volumetric = False
    tab.on_modality_changed()
    assert tab.compare_btn.isEnabled()
    assert tab.sweep_btn.isEnabled()


def test_volumetric_apply_and_commit_produces_a_true_4d_array(tmp_path):
    pytest.importorskip("astropy")
    state = AppState()
    state.volumetric = True
    movie = _volumetric_movie()
    state.load(str(tmp_path / "movie.fits"), movie)
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()

    tab.max_shift_spin.setValue(3.0)
    tab.upsample_spin.setValue(10)
    tab._apply()
    _wait(tab.worker)
    assert tab.commit_controls.commit_btn.isEnabled()

    tab._commit()
    _wait(tab.worker)

    committed = state.active_data()
    assert not is_memmap(committed)
    assert committed.shape == movie.shape  # true (T, L, W, D), not the depth-projected display movie
    assert np.all(np.isfinite(committed))
    assert state.pipeline == ["Load", "Rigid (3D)"]


def test_volumetric_commit_of_a_memmap_movie_produces_a_4d_fits_memmap(tmp_path):
    path, movie = _memmapped_volumetric_movie(tmp_path)
    state = AppState()
    state.volumetric = True
    state.load(path, movie)
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()

    tab.max_shift_spin.setValue(3.0)
    tab.upsample_spin.setValue(10)
    tab._chunk_frames = 6  # small, so a 20-timepoint movie spans multiple chunks
    tab._apply()
    _wait(tab.worker)

    tab._commit()
    _wait(tab.worker)

    committed = state.active_data()
    assert is_memmap(committed)
    assert committed.shape == movie.shape  # the WHOLE volumetric movie, not just the preview
    assert np.all(np.isfinite(np.asarray(committed)))


# -- Method comparison (orbit.motion_selection) ------------------------


class _FakeRankingDialog:
    """Stands in for MethodComparisonDialog/ParameterSweepDialog -- the
    real ones' exec() would block on a real event loop waiting for a
    user click. Captures what the tab built the dialog with, and exec()
    returns as if the user either picked ``accept_row`` (None = closed
    without picking)."""

    last_instance: "_FakeRankingDialog | None" = None

    def __init__(self, ranked, extra, parent=None, accept_row=None):
        self.ranked = ranked
        self.extra = extra  # method_labels (comparison) or method_label (sweep) -- unused by these tests
        self.selected_candidate = None
        self._accept_row = accept_row
        type(self).last_instance = self

    def exec(self):
        if self._accept_row is None:
            return 0
        self.selected_candidate = self.ranked[self._accept_row]
        return 1


class _FakeComparisonDialog(_FakeRankingDialog):
    last_instance: "_FakeComparisonDialog | None" = None


class _FakeSweepDialog(_FakeRankingDialog):
    last_instance: "_FakeSweepDialog | None" = None


def _patch_dialog(monkeypatch, target_name: str, fake_cls, accept_row=None):
    monkeypatch.setattr(
        f"orbitapp.tabs.motion_correction_tab.{target_name}", functools.partial(fake_cls, accept_row=accept_row)
    )


def _comparison_movie(seed=4):
    rng = np.random.default_rng(seed)
    return gaussian_filter(rng.standard_normal((16, 16, 20)), (2, 2, 0)).astype(np.float32) * 10 + 100


def test_compare_methods_runs_all_three_defaults_and_ranks_them(monkeypatch):
    _patch_dialog(monkeypatch, "MethodComparisonDialog", _FakeComparisonDialog)

    state = AppState()
    state.load("movie.tif", _comparison_movie())
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()
    assert tab.compare_btn.isEnabled()

    tab._compare_methods()
    assert not tab.compare_btn.isEnabled()  # disabled while the comparison runs
    _wait(tab._compare_worker, timeout=30000)

    ranked = _FakeComparisonDialog.last_instance.ranked
    assert {c["method_key"] for c in ranked} == {"rigid", "patch", "patchwarp"}
    assert sorted(c["rank"] for c in ranked) == [1, 2, 3]
    assert all("registered" not in c for c in ranked)  # movie-shaped fields stripped
    assert tab.compare_btn.isEnabled()  # re-enabled once the dialog's been shown
    assert tab.commit_controls.apply_btn.isEnabled()


def test_compare_methods_use_this_method_adopts_params_via_restore_params(monkeypatch):
    _patch_dialog(monkeypatch, "MethodComparisonDialog", _FakeComparisonDialog, accept_row=0)

    state = AppState()
    state.load("movie.tif", _comparison_movie())
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()
    tab.method_combo.setCurrentText("PatchWarp (piecewise-affine)")  # something the winner should overwrite

    tab._compare_methods()
    _wait(tab._compare_worker, timeout=30000)

    winner = _FakeComparisonDialog.last_instance.ranked[0]
    assert tab.method_combo.currentText() == winner["params"]["method"]
    assert tab._pending_result is None  # adopting params never applies or commits anything


def test_compare_methods_disabled_for_volumetric_data():
    state = AppState()
    state.volumetric = True
    state.load("movie.fits", _volumetric_movie())
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()

    assert not tab.compare_btn.isEnabled()
    assert not tab.sweep_btn.isEnabled()  # shares _method_tools_available() with Compare Methods


def test_compare_methods_disables_and_restores_commit_based_on_the_pending_candidate(monkeypatch):
    _patch_dialog(monkeypatch, "MethodComparisonDialog", _FakeComparisonDialog)

    state = AppState()
    state.load("movie.tif", _comparison_movie())
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()
    tab.method_combo.setCurrentText("Rigid")
    tab._apply()
    _wait(tab.worker)
    assert tab.commit_controls.commit_btn.isEnabled()  # a candidate from Apply is sitting there

    tab._compare_methods()
    assert not tab.commit_controls.commit_btn.isEnabled()  # a second worker must not share busy_bar concurrently
    _wait(tab._compare_worker, timeout=30000)

    # Comparing methods never touches _pending_result -- the earlier Apply
    # candidate is still exactly what it was, so Commit goes back to enabled.
    assert tab.commit_controls.commit_btn.isEnabled()


def test_compare_finished_does_not_hardcode_enabled_if_state_changed_mid_run():
    # Regression check: the compare worker's own finished/failed handlers
    # must recompute _method_tools_available() rather than unconditionally
    # re-enabling compare_btn, or a volumetric toggle (or a data reset)
    # that happens to land while a comparison is still running would be
    # silently overwritten the moment it finishes.
    state = AppState()
    state.load("movie.tif", _comparison_movie())
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()
    tab.compare_btn.setEnabled(False)  # as _compare_methods would leave it mid-run

    state.volumetric = True  # flips while the (simulated) comparison is "in flight"
    tab._restore_controls_after_background_job()

    assert not tab.compare_btn.isEnabled()  # must reflect current state, not snap back to True


# -- Parameter sweep (orbit.motion_sweep) -------------------------------


def test_sweep_parameters_runs_the_selected_methods_sweep_and_ranks_it(monkeypatch):
    _patch_dialog(monkeypatch, "ParameterSweepDialog", _FakeSweepDialog)

    state = AppState()
    state.load("movie.tif", _comparison_movie())
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()
    tab.method_combo.setCurrentText("Rigid")
    assert tab.sweep_btn.isEnabled()

    tab._sweep_parameters()
    assert not tab.sweep_btn.isEnabled()  # disabled while the sweep runs
    assert not tab.compare_btn.isEnabled()  # the other background-job button, too (shares busy_bar)
    _wait(tab._sweep_worker, timeout=60000)

    ranked = _FakeSweepDialog.last_instance.ranked
    assert len(ranked) >= 3  # at least the grid stage's own combinations
    expected_keys = {"max_shift", "n_iter", "upsample_factor", "bin_width", "init_batch", "phase_flag"}
    assert all(set(c["params"]) == expected_keys for c in ranked)
    assert [c["rank"] for c in ranked] == list(range(1, len(ranked) + 1))
    assert tab.sweep_btn.isEnabled()
    assert tab.compare_btn.isEnabled()
    assert tab.commit_controls.apply_btn.isEnabled()


def test_sweep_parameters_use_these_params_adopts_the_winner_via_restore_params(monkeypatch):
    _patch_dialog(monkeypatch, "ParameterSweepDialog", _FakeSweepDialog, accept_row=0)

    state = AppState()
    state.load("movie.tif", _comparison_movie())
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()
    tab.method_combo.setCurrentText("Rigid")

    tab._sweep_parameters()
    _wait(tab._sweep_worker, timeout=60000)

    winner = _FakeSweepDialog.last_instance.ranked[0]["params"]
    assert tab.max_shift_spin.value() == winner["max_shift"]
    assert tab.upsample_spin.value() == winner["upsample_factor"]
    assert tab.bin_width_spin.value() == winner["bin_width"]
    assert tab._pending_result is None  # adopting params never applies or commits anything


def test_sweep_parameters_for_patchwarp_translates_algorithm_kwargs_to_widget_names(monkeypatch):
    # Regression check: _SWEEP_SPECS is in motion_correct's own kwarg
    # names, and PatchWarp's own names (grid_size, rigid_max_shift,
    # rigid_n_iter) disagree with this tab's widget-facing ones
    # (patchwarp_grid, max_shift, n_iter) -- restore_params alone would
    # silently drop them without _sweep_params_to_widget_params's
    # translation (see motion_correction_tab.py).
    _patch_dialog(monkeypatch, "ParameterSweepDialog", _FakeSweepDialog, accept_row=0)

    state = AppState()
    state.load("movie.tif", _comparison_movie())
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()
    tab.method_combo.setCurrentText("PatchWarp (piecewise-affine)")

    tab._sweep_parameters()
    _wait(tab._sweep_worker, timeout=60000)

    winner = _FakeSweepDialog.last_instance.ranked[0]["params"]
    assert tab.patchwarp_grid_spin.value() == winner["grid_size"]
    assert tab.max_shift_spin.value() == winner["rigid_max_shift"]
    assert tab.n_iter_spin.value() == winner["rigid_n_iter"]
    assert tab.ecc_iterations_spin.value() == winner["ecc_iterations"]
    assert tab.overlap_frac_spin.value() == winner["overlap_frac"]


def test_sweep_specs_translate_to_keys_restore_params_recognizes():
    # Guards against _SWEEP_SPECS (or _PATCHWARP_SWEEP_TO_WIDGET_KEYS)
    # drifting from what restore_params actually knows how to set --
    # a param added to a _SWEEP_SPECS entry with no matching widget
    # would otherwise show up fine in the sweep results table but
    # silently fail to load when the user adopts it.
    from orbitapp.tabs.motion_correction_tab import _SWEEP_SPECS, _sweep_params_to_widget_params

    state = AppState()
    tab = MotionCorrectionTab(state)
    known_keys = set(tab._param_spins())
    for method, spec in _SWEEP_SPECS.items():
        swept = {**spec["grid"], **spec["coordinate"]}
        widget_params = _sweep_params_to_widget_params(method, {key: 0 for key in swept})
        assert set(widget_params) <= known_keys, f"{method}: unrecognized keys {set(widget_params) - known_keys}"


# -- Adopted-candidate provenance recorded on commit --------------------


def test_commit_after_adopting_a_comparison_winner_records_its_score_and_candidate_count(monkeypatch):
    _patch_dialog(monkeypatch, "MethodComparisonDialog", _FakeComparisonDialog, accept_row=0)

    state = AppState()
    state.load("movie.tif", _comparison_movie())
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()

    tab._compare_methods()
    _wait(tab._compare_worker, timeout=30000)
    winner = _FakeComparisonDialog.last_instance.ranked[0]

    tab._apply()
    _wait(tab.worker)
    tab._commit()
    _wait(tab.worker)

    metrics = state.steps[-1].metrics
    assert metrics["adopted_from"] == "Method comparison"
    assert metrics["adopted_score"] == winner["score"]
    assert metrics["adopted_candidate_count"] == len(_FakeComparisonDialog.last_instance.ranked)


def test_commit_after_adopting_a_sweep_winner_records_its_score_and_candidate_count(monkeypatch):
    _patch_dialog(monkeypatch, "ParameterSweepDialog", _FakeSweepDialog, accept_row=0)

    state = AppState()
    state.load("movie.tif", _comparison_movie())
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()
    tab.method_combo.setCurrentText("Rigid")

    tab._sweep_parameters()
    _wait(tab._sweep_worker, timeout=60000)
    winner = _FakeSweepDialog.last_instance.ranked[0]

    tab._apply()
    _wait(tab.worker)
    tab._commit()
    _wait(tab.worker)

    metrics = state.steps[-1].metrics
    assert metrics["adopted_from"] == "Parameter sweep"
    assert metrics["adopted_score"] == winner["score"]
    assert metrics["adopted_candidate_count"] == len(_FakeSweepDialog.last_instance.ranked)


def test_commit_metrics_omit_adoption_info_if_a_parameter_changed_after_adopting(monkeypatch):
    # Regression check: adopting a winner, then tweaking a widget by hand
    # before Apply, must not mislabel the resulting commit with a score
    # that no longer describes what actually ran.
    _patch_dialog(monkeypatch, "MethodComparisonDialog", _FakeComparisonDialog, accept_row=0)

    state = AppState()
    state.load("movie.tif", _comparison_movie())
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()

    tab._compare_methods()
    _wait(tab._compare_worker, timeout=30000)
    tab.max_shift_spin.setValue(tab.max_shift_spin.value() + 1)  # touched after adopting

    tab._apply()
    _wait(tab.worker)
    tab._commit()
    _wait(tab.worker)

    metrics = state.steps[-1].metrics
    assert "adopted_from" not in metrics
    assert "adopted_score" not in metrics
    assert "adopted_candidate_count" not in metrics


def test_commit_metrics_omit_adoption_info_after_committing_and_applying_again_unchanged(monkeypatch):
    # Regression check: Commit replaces state.active_data() with the
    # just-corrected movie, so clicking Apply again afterward -- even
    # with every widget untouched -- runs against different data. The
    # staleness guard has to catch this via movie identity, not just by
    # comparing parameter values (which would look unchanged).
    _patch_dialog(monkeypatch, "MethodComparisonDialog", _FakeComparisonDialog, accept_row=0)

    state = AppState()
    state.load("movie.tif", _comparison_movie())
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()

    tab._compare_methods()
    _wait(tab._compare_worker, timeout=30000)

    tab._apply()
    _wait(tab.worker)
    tab._commit()
    _wait(tab.worker)
    assert "adopted_from" in state.steps[-1].metrics  # sanity: the first commit still has it

    tab._apply()  # same widgets, but now against the just-committed movie
    _wait(tab.worker)
    tab._commit()
    _wait(tab.worker)

    assert "adopted_from" not in state.steps[-1].metrics


def test_adopted_provenance_cleared_when_modality_toggles_to_volumetric(monkeypatch):
    # Regression check: on_modality_changed switches Apply onto an
    # entirely different (3D rigid) code path without reloading data, so
    # a candidate adopted beforehand no longer describes what Apply is
    # about to run -- same reasoning _on_data_reset already applies.
    _patch_dialog(monkeypatch, "MethodComparisonDialog", _FakeComparisonDialog, accept_row=0)

    state = AppState()
    state.load("movie.tif", _comparison_movie())
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()

    tab._compare_methods()
    _wait(tab._compare_worker, timeout=30000)
    assert tab._adopted_provenance is not None

    state.volumetric = True
    tab.on_modality_changed()

    assert tab._adopted_provenance is None


def test_commit_metrics_omit_adoption_info_when_nothing_was_ever_adopted():
    state = AppState()
    state.load("movie.tif", _comparison_movie())
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()

    tab._apply()
    _wait(tab.worker)
    tab._commit()
    _wait(tab.worker)

    metrics = state.steps[-1].metrics
    assert "adopted_from" not in metrics


def test_turning_volumetric_off_leaves_the_2d_path_unaffected(tmp_path):
    # A regression check for the core constraint this whole feature was
    # built under: with the toggle off, Apply/Commit behave exactly as
    # they did before any volumetric code existed.
    state = AppState()
    movie = gaussian_filter(np.random.default_rng(2).standard_normal((10, 10, 12)), (1, 1, 0))
    state.load("movie.tif", movie)
    tab = MotionCorrectionTab(state)
    tab.on_data_loaded()

    tab.method_combo.setCurrentText("Rigid")
    tab._apply()
    _wait(tab.worker)
    tab._commit()

    assert not is_memmap(state.active_data())
    assert state.active_data().shape == movie.shape
    assert state.pipeline == ["Load", "Rigid"]
