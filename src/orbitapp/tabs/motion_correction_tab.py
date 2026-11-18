"""Motion Correction tab: rigid, piecewise-rigid, or PatchWarp-style
piecewise-affine registration (orbit.motion_correction.motion_correct),
with quality metrics computed and shown alongside the before/after
images rather than as an afterthought -- mMD/mCM/ECC (PatchWarp) plus
singular-value-spectrum tightening and spatial PC maps (halo/crescent
inspection).

Same Apply-produces-a-candidate / Commit-makes-it-active pattern as
every StageTab -- see that module's docstring.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from orbit._volumetric import depth_project
from orbit.motion_correction import motion_correct, rigid_motion_correct, patch_motion_correct
from orbit.motion_correction_3d import rigid_motion_correct_3d
from orbit.motion_metrics import (
    enhanced_correlation_coefficient,
    mean_correlation_to_reference,
    mean_max_intensity_difference,
    spatiotemporal_svd,
)
from orbit.motion_selection import rank_candidates

from ..fits_io import create_fits_memmap
from ..io import preview_slice
from ..state import AppState
from ..theme import add_legend
from ..volumetric_io import preview_slice_volumetric
from ..widgets import ImageSlideshow, MethodComparisonDialog, ParametersDialog, make_spinbox
from ..workers import run_worker
from .stage_tab import StageTab

_DEFAULT_N_COMPONENTS = 20

# Volumes to median for the bootstrap template. Each volume carries far
# more signal than a 2D frame, so a small batch is plenty -- and the
# median of the whole set would be another multi-GB transient.
_INIT_BATCH_3D = 30

# Short, pipeline-breadcrumb-friendly names per method -- "Patch Warp"
# matches how the user refers to it, not the combo box's longer label.
_METHOD_LABELS = {"rigid": "Rigid", "patch": "Patch-based", "patchwarp": "Patch Warp"}

# The method combo box's own display text, by internal method key -- the
# single source of truth for both the combo's addItems (_build_controls_row)
# and _METHOD_DEFAULT_PARAMS' "method" field below, so the two can't drift
# apart into a combo entry restore_params can no longer setCurrentText to.
_METHOD_COMBO_TEXT = {
    "rigid": "Rigid", "patch": "Patch-based (non-rigid)", "patchwarp": "PatchWarp (piecewise-affine)",
}

# Each method's own built-in defaults (see their signatures in
# orbit.motion_correction/orbit.patchwarp) restated as widget-facing
# params dicts -- exactly _current_fingerprint's/restore_params's own
# schema, so MethodComparisonDialog's "Use This Method" can hand its
# chosen candidate's params straight to restore_params unchanged. Used
# by the method-comparison stage (_run_method_comparison) to run every
# method's out-of-the-box behavior, not whatever the OTHER method's
# widgets currently happen to hold. Nothing enforces these numbers
# against the real function signatures -- keep them in sync by hand if
# rigid_motion_correct/patch_motion_correct/patchwarp_motion_correct's
# own defaults ever change.
_METHOD_DEFAULT_PARAMS = {
    "rigid": {"method": _METHOD_COMBO_TEXT["rigid"], "max_shift": 15.0, "upsample_factor": 50, "n_iter": 1},
    "patch": {
        "method": _METHOD_COMBO_TEXT["patch"], "max_shift": 15.0, "upsample_factor": 50, "n_iter": 1,
        "grid_size": 32,
    },
    "patchwarp": {
        "method": _METHOD_COMBO_TEXT["patchwarp"], "max_shift": 15.0, "n_iter": 1,
        "patchwarp_grid": 4, "overlap_frac": 0.1, "ecc_iterations": 50, "pyramid_levels": 1,
    },
}


def _run_and_assess(movie: np.ndarray, method: str, n_components: int, **kwargs) -> dict:
    """Runs off the GUI thread: registration plus every metric needed to
    populate the tab, packaged into one dict.

    Every metric that depends only on the input movie (sv_before,
    mcm_before) is computed *before* motion_correct allocates its
    float32 working copy, so the SVD's own scratch array and that copy
    never coexist -- keeps Apply's peak near one working copy rather
    than two-plus."""
    sv_before, _pc_before = spatiotemporal_svd(movie, n_components=n_components)
    mcm_before = mean_correlation_to_reference(movie)

    registered, shifts, template, initial_template = motion_correct(movie, method=method, **kwargs)

    mmd = mean_max_intensity_difference(movie, registered)
    sv_after, pc_after = spatiotemporal_svd(registered, n_components=n_components)
    return {
        "registered": registered,
        "shifts": shifts,
        "template": template,
        "initial_template": initial_template,
        "mmd": mmd,
        "mcm_before": mcm_before,
        "mcm_after": mean_correlation_to_reference(registered),
        "ecc": enhanced_correlation_coefficient(initial_template, template),
        "sv_before": sv_before,
        "sv_after": sv_after,
        "pc_after": pc_after,
    }


def _run_and_assess_3d(movie: np.ndarray, n_components: int, **kwargs) -> dict:
    """Volumetric (T, L, W, D) counterpart of _run_and_assess -- runs the
    3D rigid registration, then depth-projects both the input and the
    registered volume to (L, W, T) so every 2D display widget and
    orbit.motion_metrics function below can be reused unmodified rather
    than duplicated in 3D (see orbit._volumetric.depth_project). ECC
    compares the raw (L, W, D) templates directly instead -- it's just a
    flattened Pearson correlation, already dimension-agnostic."""
    # Everything derived from the input volume is computed (and its
    # scratch freed) before rigid_motion_correct_3d allocates the
    # full-size float32 registered volume, so the depth projection, the
    # SVD's own working copy, and that registered volume don't all pile
    # up at once.
    projected_before = depth_project(movie)
    sv_before, _pc_before = spatiotemporal_svd(projected_before, n_components=n_components)
    mcm_before = mean_correlation_to_reference(projected_before)

    registered, shifts, template, initial_template = rigid_motion_correct_3d(movie, **kwargs)

    projected_after = depth_project(registered)
    mmd = mean_max_intensity_difference(projected_before, projected_after)
    del projected_before
    sv_after, pc_after = spatiotemporal_svd(projected_after, n_components=n_components)
    return {
        "registered": projected_after,  # (L, W, T) -- for display/metrics only
        "registered_3d": registered,  # (T, L, W, D) -- the real array, for Commit
        "shifts": shifts,
        "template": template,
        "initial_template": initial_template,
        "mmd": mmd,
        "mcm_before": mcm_before,
        "mcm_after": mean_correlation_to_reference(projected_after),
        "ecc": enhanced_correlation_coefficient(initial_template, template),
        "sv_before": sv_before,
        "sv_after": sv_after,
        "pc_after": pc_after,
    }


def _register_and_score(
    movie: np.ndarray, method: str, params: dict, n_components: int, sv_before: np.ndarray, mcm_before: float,
) -> dict:
    """One method-comparison candidate: runs ``method``'s own defaults
    and returns just the small, candidate-sized fields rank_candidates
    needs. ``sv_before``/``mcm_before`` are passed in rather than
    recomputed here -- they depend only on ``movie``, which is identical
    across every method being compared, so _run_method_comparison
    computes them once rather than three times. The registration
    output (registered/shifts/template/initial_template/pc_after) stays
    local to this call and is freed on return, so the candidate list
    never holds more than one method's movie-shaped arrays alive at a
    time."""
    registered, _shifts, template, initial_template = motion_correct(movie, method=method)
    sv_after, _pc_after = spatiotemporal_svd(registered, n_components=n_components)
    return {
        "method_key": method,
        "params": {**params, "n_components": n_components},
        "mmd": mean_max_intensity_difference(movie, registered),
        "mcm_before": mcm_before,
        "mcm_after": mean_correlation_to_reference(registered),
        "ecc": enhanced_correlation_coefficient(initial_template, template),
        "sv_before": sv_before,
        "sv_after": sv_after,
    }


def _run_method_comparison(movie: np.ndarray, n_components: int) -> list[dict]:
    """Method-comparison stage: runs every 2D method once with its own
    defaults (_METHOD_DEFAULT_PARAMS) against the same preview movie,
    then ranks them via orbit.motion_selection.rank_candidates --
    answers "which algorithm suits this data" before either one's own
    parameters get tuned (the separate sweep stage)."""
    sv_before, _pc_before = spatiotemporal_svd(movie, n_components=n_components)
    mcm_before = mean_correlation_to_reference(movie)
    candidates = [
        _register_and_score(movie, method, params, n_components, sv_before, mcm_before)
        for method, params in _METHOD_DEFAULT_PARAMS.items()
    ]
    return rank_candidates(candidates)


class MotionCorrectionTab(StageTab):
    _stage_name = "Motion correction"
    _result_key = "registered"
    _result_key_3d = "registered_3d"
    _stage_key = "motion_correction"
    _supports_volumetric = True

    def __init__(self, state: AppState, parent=None) -> None:
        self._compare_worker = None
        super().__init__(state, apply_label="Apply Motion Correction", parent=parent)
        self.on_modality_changed()  # reflects state.volumetric's initial value, if already set

    def _build_controls_row(self) -> QHBoxLayout:
        # All per-algorithm parameters live in the ParametersDialog popup
        # below rather than sprawling across the tab -- this row is the
        # only thing always visible: which algorithm, its parameters
        # button, and the two actions (Apply / Commit).
        self.method_combo = QComboBox()
        self.method_combo.addItems(list(_METHOD_COMBO_TEXT.values()))

        self.max_shift_spin = make_spinbox(0, 200, 15, decimal=True)
        self.upsample_spin = make_spinbox(1, 200, 20)
        self.n_iter_spin = make_spinbox(1, 20, 1)
        self.grid_size_spin = make_spinbox(4, 2000, 32)
        self.patchwarp_grid_spin = make_spinbox(1, 16, 4)
        self.overlap_frac_spin = make_spinbox(0.0, 0.5, 0.1, step=0.05, decimal=True)
        self.ecc_iterations_spin = make_spinbox(1, 500, 30)
        self.pyramid_levels_spin = make_spinbox(1, 4, 1)
        self.pc_count_spin = make_spinbox(1, 100, _DEFAULT_N_COMPONENTS)

        self.params_dialog = ParametersDialog(title="Motion Correction Parameters", parent=self)
        self.params_dialog.add_row("max_shift (rigid stage, all methods)", self.max_shift_spin)
        self.params_dialog.add_row("upsample_factor (rigid/patch-based only)", self.upsample_spin)
        self.params_dialog.add_row("n_iter (rigid stage, all methods)", self.n_iter_spin)
        self.params_dialog.add_row("grid_size in pixels (patch-based only)", self.grid_size_spin)
        self.params_dialog.add_row("patch grid (N x N, PatchWarp only)", self.patchwarp_grid_spin)
        self.params_dialog.add_row("overlap_frac (PatchWarp only)", self.overlap_frac_spin)
        self.params_dialog.add_row("ecc_iterations (PatchWarp only)", self.ecc_iterations_spin)
        self.params_dialog.add_row("pyramid_levels (PatchWarp only)", self.pyramid_levels_spin)
        self.params_dialog.add_row("number of spatial PCs (spectrum + slideshow)", self.pc_count_spin)

        controls_row = QHBoxLayout()
        controls_row.addWidget(QLabel("Method:"))
        controls_row.addWidget(self.method_combo)
        self.params_btn = QPushButton("Parameters...")
        self.params_btn.clicked.connect(self.params_dialog.exec)
        controls_row.addWidget(self.params_btn)
        self.compare_btn = QPushButton("Compare Methods...")
        self.compare_btn.setEnabled(False)
        self.compare_btn.setToolTip(
            "Runs Rigid, Patch-based, and PatchWarp once each with their own defaults on the "
            "current preview, ranked by mMD/mCM gain/SVD tightening, to help pick a method."
        )
        self.compare_btn.clicked.connect(self._compare_methods)
        controls_row.addWidget(self.compare_btn)
        controls_row.addWidget(self.commit_controls)
        controls_row.addStretch()
        return controls_row

    def _build_metrics(self) -> None:
        self.metrics_label = QLabel("Run motion correction to see quality metrics.")
        self.panel.add_metric_widget(self.metrics_label)

        self.sv_plot = pg.PlotWidget(title="Singular value spectrum (tighter after = better)")
        add_legend(self.sv_plot)
        self.sv_plot.setLabel("bottom", "singular value number")
        self.sv_plot.setLabel("left", "normalized singular value")
        self.panel.add_metric_widget(self.sv_plot)

        pc_container = QWidget()
        pc_layout = QVBoxLayout(pc_container)
        pc_layout.addWidget(QLabel("Top spatial PCs (candidate) -- halos/crescents mean residual motion"))
        self.pc_slideshow = ImageSlideshow()
        pc_layout.addWidget(self.pc_slideshow)
        self.panel.add_metric_widget(pc_container)

    def _compare_available(self) -> bool:
        """Whether Compare Methods should be enabled right now -- mirrors
        commit_controls' own apply-enabled condition, since method
        comparison only runs the 2D methods and needs data loaded. One
        place for this so _on_data_reset, on_modality_changed, and the
        compare worker's own finished/failed handlers can't drift apart
        -- a handler that instead hardcoded True would re-enable the
        button even with no data loaded or with volumetric data active,
        if either flipped while the comparison was running."""
        return self.state.active_data() is not None and not self.state.volumetric

    def _on_data_reset(self) -> None:
        self.compare_btn.setEnabled(self._compare_available())

    def _current_fingerprint(self) -> dict:
        """Only the fields the *selected* method actually uses -- e.g.
        Rigid never touches patchwarp_grid/ecc_iterations/pyramid_levels,
        so recording them (alongside every other method's own unused
        fields) would misrepresent what this commit actually ran with,
        both in a saved session and in the "Generate Report" PDF. Mirrors
        _method_and_kwargs's own per-method branching, kept separate
        from it since that one also needs init_batch/max_dev (derived,
        not user-set) and algorithm-facing key names (rigid_max_shift)
        rather than these widget-facing ones."""
        method_text = self.method_combo.currentText()
        params = dict(
            method=method_text, max_shift=self.max_shift_spin.value(), n_iter=self.n_iter_spin.value(),
            n_components=self.pc_count_spin.value(),
        )
        if method_text.startswith("Rigid"):
            params["upsample_factor"] = self.upsample_spin.value()
        elif method_text.startswith("Patch-based"):
            params["upsample_factor"] = self.upsample_spin.value()
            params["grid_size"] = self.grid_size_spin.value()
        else:  # PatchWarp
            params["patchwarp_grid"] = self.patchwarp_grid_spin.value()
            params["overlap_frac"] = self.overlap_frac_spin.value()
            params["ecc_iterations"] = self.ecc_iterations_spin.value()
            params["pyramid_levels"] = self.pyramid_levels_spin.value()
        return params

    def restore_params(self, params: dict) -> None:
        if "method" in params:
            self.method_combo.setCurrentText(params["method"])
        for key, spin in (
            ("max_shift", self.max_shift_spin), ("upsample_factor", self.upsample_spin),
            ("n_iter", self.n_iter_spin), ("grid_size", self.grid_size_spin),
            ("patchwarp_grid", self.patchwarp_grid_spin), ("overlap_frac", self.overlap_frac_spin),
            ("ecc_iterations", self.ecc_iterations_spin), ("pyramid_levels", self.pyramid_levels_spin),
            ("n_components", self.pc_count_spin),
        ):
            if key in params:
                spin.setValue(params[key])

    def _extract_metrics(self, result: dict) -> dict:
        return dict(mmd=result["mmd"], mcm_before=result["mcm_before"], mcm_after=result["mcm_after"], ecc=result["ecc"])

    def _method_and_kwargs(self, init_batch: int) -> tuple[str, dict]:
        """The algorithm name + kwargs _start_worker/_chunked_commit both
        need, built from the current widget values. ``init_batch`` is
        passed in rather than derived from a movie array here, since
        Apply (preview, <=5000 frames) and a memmap Commit (the whole
        movie, which could be far larger) need very different bounds --
        the template bootstrap must never scan an entire huge movie."""
        method_text = self.method_combo.currentText()
        if method_text.startswith("Rigid"):
            method = "rigid"
        elif method_text.startswith("Patch-based"):
            method = "patch"
        else:
            method = "patchwarp"

        max_shift = self.max_shift_spin.value()
        n_iter = self.n_iter_spin.value()

        if method in ("rigid", "patch"):
            kwargs = dict(
                max_shift=max_shift, upsample_factor=self.upsample_spin.value(), n_iter=n_iter,
                init_batch=init_batch,
            )
            if method == "patch":
                kwargs["grid_size"] = self.grid_size_spin.value()
                kwargs["max_dev"] = max(1.0, max_shift / 3)
        else:
            kwargs = dict(
                grid_size=self.patchwarp_grid_spin.value(), overlap_frac=self.overlap_frac_spin.value(),
                rigid_max_shift=max_shift, rigid_n_iter=n_iter, ecc_iterations=self.ecc_iterations_spin.value(),
                pyramid_levels=self.pyramid_levels_spin.value(),
            )
        return method, kwargs

    def _start_worker(self, movie: np.ndarray) -> None:
        method, kwargs = self._method_and_kwargs(init_batch=movie.shape[-1])
        self._pending_step_label = _METHOD_LABELS[method]
        kwargs["n_components"] = self.pc_count_spin.value()

        self.worker = run_worker(
            self.busy_bar, "Running motion correction and metrics (this can take a while)...",
            _run_and_assess, movie, method, on_success=self._on_finished, on_failure=self._on_failed, **kwargs,
        )

    def _compare_methods(self) -> None:
        """Runs the method-comparison stage (_run_method_comparison) in
        the background and shows its ranking in a MethodComparisonDialog
        -- entirely separate from self.worker/_pending_result/Commit, so
        running it never touches whatever Apply candidate (if any) is
        already sitting in the panel. "Use This Method" only populates
        the parameter widgets via restore_params; the user still has to
        click Apply/Commit themselves, same as every other StageTab
        action -- comparison never applies or commits on its own.

        Apply and Commit are disabled for the run's duration too (both
        share self.busy_bar with this worker, and Commit would otherwise
        be free to fire while a *different* FunctionWorker is already
        using it) -- restored in _on_compare_finished/_on_compare_failed
        from the actual state (_compare_available(), self._pending_result)
        rather than unconditionally, so a data reset or volumetric toggle
        that happened mid-run isn't overwritten once this finishes."""
        movie = self.state.active_data()
        if movie is None:
            QMessageBox.warning(self, "No data", "Load data on the Load tab first.")
            return

        self.compare_btn.setEnabled(False)
        self.commit_controls.set_apply_enabled(False)
        self.commit_controls.set_commit_enabled(False)
        self._compare_worker = run_worker(
            self.busy_bar, "Comparing motion correction methods (running each once with its own defaults)...",
            _run_method_comparison, preview_slice(movie), self.pc_count_spin.value(),
            on_success=self._on_compare_finished, on_failure=self._on_compare_failed,
        )

    def _restore_controls_after_compare(self) -> None:
        self.compare_btn.setEnabled(self._compare_available())
        self.commit_controls.set_apply_enabled(self.state.active_data() is not None)
        self.commit_controls.set_commit_enabled(self._pending_result is not None)

    def _on_compare_finished(self, ranked: list[dict]) -> None:
        self.busy_bar.stop("")
        self._restore_controls_after_compare()
        dialog = MethodComparisonDialog(ranked, _METHOD_LABELS, parent=self)
        if dialog.exec() and dialog.selected_params is not None:
            self.restore_params(dialog.selected_params)
            self.status_label.setText(
                f"Adopted {dialog.selected_params['method']}'s defaults from method comparison -- "
                "click Apply to run it."
            )

    def _on_compare_failed(self, message: str) -> None:
        self.busy_bar.stop("Comparison failed.")
        self._restore_controls_after_compare()
        QMessageBox.critical(self, "Method comparison failed", message)

    def _chunked_commit(self, source: np.ndarray, output_path: Path) -> np.ndarray:
        method, kwargs = self._method_and_kwargs(init_batch=min(source.shape[-1], 5000))
        if method == "patchwarp":
            raise NotImplementedError(
                "PatchWarp doesn't yet support committing a memory-mapped movie -- use Rigid or "
                "Patch-based for very large files, or turn off memory mapping on the Load tab."
            )
        kwargs["bin_width"] = self._chunk_frames
        output = create_fits_memmap(output_path, source.shape, np.float32)
        fn = rigid_motion_correct if method == "rigid" else patch_motion_correct
        fn(source, output=output, **kwargs)
        output.flush()
        return output

    def _render_result(self, result: dict) -> None:
        # preview_slice/preview_slice_volumetric bound this to the same
        # (<=5000-frame) preview Apply actually ran against -- self._input_movie
        # can be a much longer memmap movie now that Commit re-runs against the
        # whole thing, and a full mean over that would force a full read just
        # to draw the "before" thumbnail.
        if self.state.volumetric:
            self.panel.set_before_volume(preview_slice_volumetric(self._input_movie))
            self.panel.set_after_volume(result[self._result_key_3d])
        else:
            before = preview_slice(self._input_movie)
            self.panel.before_view.setImage(before.mean(axis=2))
            self.panel.after_view.setImage(result["registered"].mean(axis=2))
            self.panel.set_after_movie(result["registered"])

        self.metrics_label.setText(
            f"mMD: {result['mmd']:.2f}\n"
            f"self-mCM before -> after: {result['mcm_before']:.3f} -> {result['mcm_after']:.3f}\n"
            f"ECC(initial -> final template): {result['ecc']:.3f}"
        )

        # Both curves normalized to "before"'s own peak, so "after" tightening
        # (or not) reads directly off the same 0-1 scale "before" is plotted on.
        sv_before = result["sv_before"]
        norm = sv_before.max() if sv_before.max() > 0 else 1.0
        self.sv_plot.clear()
        self.sv_plot.plot(sv_before / norm, pen="r", name="Before")
        self.sv_plot.plot(result["sv_after"] / norm, pen="g", name="After")

        self.pc_slideshow.set_stack(result["pc_after"])

    # -- Volumetric (state.volumetric) path -----------------------------
    #
    # A totally separate branch through each entry point below -- same
    # pattern LoadTab._browse_folder established for the volumetric
    # loader: check self.state.volumetric first, fall through to the
    # unmodified 2D behavior above when it's off. Only Rigid has a 3D
    # implementation (orbit.motion_correction_3d.rigid_motion_correct_3d),
    # so the method combo is restricted to it whenever volumetric data is
    # in play (see on_modality_changed). Registration always runs against
    # the true (T, L, W, D) volume; depth_project (see _run_and_assess_3d)
    # is only ever used to feed a display-friendly (L, W, T) projection
    # into the existing 2D panel/metrics widgets above, unmodified.

    def on_modality_changed(self) -> None:
        """Reacts to the Load tab's Volumetric toggle (wired in app.py) --
        disables Patch-based/PatchWarp (no 3D implementation yet) and
        forces the combo onto Rigid whenever volumetric data is in play."""
        volumetric = self.state.volumetric
        model = self.method_combo.model()
        for i in (1, 2):  # "Patch-based (non-rigid)", "PatchWarp (piecewise-affine)"
            item = model.item(i)
            item.setEnabled(not volumetric)
            item.setToolTip("Not yet available for volumetric data." if volumetric else "")
        if volumetric and self.method_combo.currentIndex() != 0:
            self.method_combo.setCurrentIndex(0)
        self.compare_btn.setEnabled(self._compare_available())

    def _start_worker_volumetric(self, movie: np.ndarray) -> None:
        self._pending_step_label = "Rigid (3D)"
        self.worker = run_worker(
            self.busy_bar, "Running 3D motion correction and metrics (this can take a while)...",
            _run_and_assess_3d, movie, self.pc_count_spin.value(),
            max_shift=self.max_shift_spin.value(), upsample_factor=self.upsample_spin.value(),
            n_iter=self.n_iter_spin.value(), init_batch=min(movie.shape[0], _INIT_BATCH_3D),
            on_success=self._on_finished, on_failure=self._on_failed,
        )

    def _chunked_commit_volumetric(self, source: np.ndarray, output_path: Path) -> np.ndarray:
        output = create_fits_memmap(output_path, source.shape, np.float32)
        rigid_motion_correct_3d(
            source, output=output, bin_width=self._chunk_frames,
            max_shift=self.max_shift_spin.value(), upsample_factor=self.upsample_spin.value(),
            n_iter=self.n_iter_spin.value(), init_batch=min(source.shape[0], _INIT_BATCH_3D),
        )
        output.flush()
        return output
