"""Denoising tab: wavelet shrinkage (temporal or spatial), Gaussian
filtering (temporal or spatial), or median filtering, via orbit.denoising.
Residual energy fraction (how much signal was treated as noise and
removed), the change in mean local-pixel-correlation (denoising should
raise it, since it suppresses spatially-independent noise while
preserving spatially-coherent signal), and how many pixels' residual
fails a Ljung-Box whiteness test (evidence real signal, not just noise,
was removed there) are shown alongside the images.

The Ljung-Box check excludes a per-algorithm number of the residual's
own smallest lags before testing it -- see _ljung_box_n_exclude -- since
the residual of any temporal smoothing filter has some autocorrelation
inherent to the filter's own reach even for pure noise input, which
would otherwise swamp the metric with false positives unrelated to
whether real signal was actually removed.

Same Apply-produces-a-candidate / Commit-makes-it-active pattern as
every StageTab -- see that module's docstring.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QMessageBox, QPushButton

from orbit._blocks import iter_axis_slices
from orbit._volumetric import depth_project
from orbit.denoising import (
    denoise_gaussian,
    denoise_median,
    denoise_wavelet_space,
    denoise_wavelet_time,
    residual_autocorrelation_failures,
    residual_energy_fraction,
)
from orbit.denoising_3d import denoise_gaussian_3d, denoise_median_3d
from orbit.denoising_selection import rank_candidates as denoising_rank_candidates
from orbit.ljung_box import default_max_lag
from orbit.parameter_sweep import sweep_method
from orbit.pca_denoise import pca_denoise
from orbit.projections import local_correlation_projection
from orbit.qc_traces import qc_trace_samples

from ..fits_io import create_fits_memmap
from ..io import preview_slice
from ..state import AppState
from ..volumetric_io import preview_slice_volumetric
from ..widgets import (
    ParametersDialog,
    ParameterSweepDialog,
    QCPlotGrid,
    add_location_markers,
    make_spinbox,
    pixels_to_data_pos,
    split_by_kind,
)
from ..workers import run_worker
from .stage_tab import StageTab

_WAVELETS = ("sym4", "db4", "haar", "coif2")
_THRESHOLD_METHODS = ("bayes", "universal")

# (combo box label, dispatch key) -- key is deliberately not called
# "method", since the wavelet threshold method ("bayes"/"universal") is
# itself passed as a same-named kwarg; a name collision there previously
# raised a TypeError on every denoise run.
_ALGORITHMS = (
    ("Wavelet - Temporal (per pixel)", "wavelet_time"),
    ("Wavelet - Spatial (per frame)", "wavelet_space"),
    ("Gaussian Filter", "gaussian"),
    ("Median Filter", "median"),
    ("PCA Denoising", "pca"),
)
_ALGORITHM_KEYS = dict(_ALGORITHMS)
_DENOISE_FUNCS = {
    "wavelet_time": denoise_wavelet_time,
    "wavelet_space": denoise_wavelet_space,
    "gaussian": denoise_gaussian,
    "median": denoise_median,
    "pca": pca_denoise,
}
# Which ParametersDialog group each algorithm's fields belong to --
# several algorithms can share a group (both wavelet domains use the
# same wavelet/level/threshold fields).
_GROUP_BY_ALGORITHM = {
    "wavelet_time": "wavelet",
    "wavelet_space": "wavelet",
    "gaussian": "gaussian",
    "median": "median",
    "pca": "pca",
}
# Pipeline-breadcrumb label per algorithm -- specific enough to tell
# denoising methods apart in the header ("Load > Gaussian Denoising >
# ...") rather than a single generic "Denoise" for all of them.
_PIPELINE_LABELS = {
    "wavelet_time": "Wavelet Denoising (Temporal)",
    "wavelet_space": "Wavelet Denoising (Spatial)",
    "gaussian": "Gaussian Denoising",
    "median": "Median Filtering",
    "pca": "PCA Denoising",
}
# Only Gaussian and Median have a literal "spatial width" parameter to
# generalize to 3D (wavelet uses a wavelet family + level, PCA a block
# tiling) -- see orbit.denoising_3d.
_DENOISE_FUNCS_3D = {
    "gaussian": denoise_gaussian_3d,
    "median": denoise_median_3d,
}

# Parameter-sweep stage (see _run_parameter_sweep/orbit.parameter_sweep)
# -- one spec per 2D algorithm, in each denoise function's OWN kwarg
# names (unlike _ALGORITHM_KEYS above, which is widget-facing). "grid"
# holds each algorithm's 2 highest-impact parameters (the warm-start
# grid); "coordinate" holds the rest, swept one at a time in the order
# given; "fixed" holds everything else, held constant throughout.
# Candidate values are the user's own confirmed sweep ranges, not
# derived from anything -- keep them in sync by hand if those ranges
# change. block_size is fixed rather than swept so PCA's sweep never
# needs to build a (int, int) tuple from a scalar grid value.
_SWEEP_SPECS = {
    "wavelet_time": {
        "grid": {"level": [3, 4, 5], "wavelet": ["sym4", "db4"]},
        "coordinate": {"method": ["bayes", "universal"]},
        "fixed": {},
    },
    "wavelet_space": {
        "grid": {"level": [3, 4, 5], "wavelet": ["sym4", "db4"]},
        "coordinate": {"method": ["bayes", "universal"]},
        "fixed": {},
    },
    "gaussian": {
        "grid": {"spatial_sigma": [1.0, 2.0, 3.0], "temporal_sigma": [0.0, 1.0]},
        "coordinate": {},
        "fixed": {},
    },
    "median": {
        "grid": {"space_window": [3, 5, 7], "time_window": [1, 3]},
        "coordinate": {},
        "fixed": {},
    },
    "pca": {
        "grid": {"n_components": [10, 20, 40], "block_frames": [2000, 5000]},
        "coordinate": {"spatial_overlap": [15, 30, 60], "temporal_overlap": [250, 500, 1000]},
        "fixed": {"block_size": (250, 250)},
    },
}

# _SWEEP_SPECS is in each denoise function's own kwarg names, which
# disagree with this tab's widget-facing ones for the wavelet threshold
# method ("method" here vs. "threshold_method" on the widget/
# restore_params side) and for every PCA field (this tab's own widgets
# are all "pca_"-prefixed) -- translates a sweep winner's params before
# handing them to restore_params, which expects the same widget-facing
# schema _current_fingerprint produces. Keys not in this map (every
# gaussian/median key) pass through unchanged.
_SWEEP_TO_WIDGET_KEYS = {
    "method": "threshold_method",
    "n_components": "pca_n_components",
    "block_frames": "pca_block_frames",
    "spatial_overlap": "pca_spatial_overlap",
    "temporal_overlap": "pca_temporal_overlap",
}


def _sweep_params_to_widget_params(params: dict) -> dict:
    return {_SWEEP_TO_WIDGET_KEYS.get(key, key): value for key, value in params.items()}


# Metric columns for the parameter-sweep results table (ParameterSweepDialog)
# -- this stage's own counterpart to orbitapp.widgets.method_comparison_dialog's
# MOTION_METRIC_COLUMNS/motion_metric_values.
DENOISING_METRIC_COLUMNS = ("Score", "Corr gain", "Ljung-Box pass rate", "Residual energy frac (info)")


def denoising_metric_values(candidate: dict) -> tuple[str, str, str, str]:
    components = candidate["score_components"]
    return (
        f"{candidate['score']:.3f}",
        f"{components['corr_gain']:.3f}",
        f"{100 * components['ljung_box_pass_rate']:.1f}%",
        f"{candidate['residual_energy_fraction']:.3f}",
    )


def _ljung_box_n_exclude(algorithm: str, kwargs: dict) -> int:
    """How many of the residual's own smallest lags to exclude before
    testing it for whiteness. The residual of ANY temporal smoothing
    filter has autocorrelation inherent to the filter's own reach, even
    for pure noise input with no real signal in it at all -- confirmed
    empirically: Gaussian temporal smoothing's residual on pure noise
    failed the whiteness test at 100% of pixels with no exclusion.
    Without this, the metric mostly measures "did this algorithm smooth
    over time at all", not "did it remove real signal".

    Excluding roughly the filter's own reach substantially reduces that
    false-positive rate (verified empirically for every case below), but
    for gaussian/median it doesn't fully reach the ~5% textbook
    baseline no matter how far out the exclusion goes -- rank-based
    (median) and smoothing (gaussian) filters both leave a long,
    slowly-decaying tail of real (not spurious) residual correlation
    that a single fixed cutoff can't fully absorb, and pushing the
    cutoff further eventually just reduces the test's own power (fewer
    lags left to sum over). Treat this metric as comparative ("did this
    run look worse than that one") rather than a calibrated p-value for
    those two. _temporal_margin's own value (chunked Commit's boundary
    margin) is reused for gaussian, since going further didn't help
    much there (confirmed); median needed its own larger value
    (_temporal_margin's time_window//2 barely moved the failure rate at
    all). wavelet_time has no fixed window the same way, so this uses a
    cruder decomposition-level-based estimate (2**level). pca and
    wavelet_space need no exclusion -- confirmed empirically already at
    the ~5% baseline with none, since neither leaves the same kind of
    smoothing "leftover" in its residual."""
    if algorithm == "gaussian":
        return DenoisingTab._temporal_margin(algorithm, kwargs)
    if algorithm == "median":
        return kwargs["time_window"]
    if algorithm == "wavelet_time":
        return 2 ** kwargs["level"]
    return 0


# "Play Residual Movie" keeps its array alive for as long as this
# candidate is live (see StageTab._clear_stale_candidate), so on a very
# long recording it would otherwise scale with the whole movie just for
# a preview. Capped at this many frames instead -- below it, nothing
# changes; a typical movie is shown in full.
_RESIDUAL_PREVIEW_MAX_FRAMES = 5000


def _residual_preview_slice(n_frames: int) -> slice:
    """The frame range "Play Residual Movie" actually shows -- the full
    range below _RESIDUAL_PREVIEW_MAX_FRAMES, the first
    _RESIDUAL_PREVIEW_MAX_FRAMES frames above it."""
    return slice(0, min(n_frames, _RESIDUAL_PREVIEW_MAX_FRAMES))


def _run_and_assess(movie: np.ndarray, algorithm: str, **kwargs) -> dict:
    """Runs off the GUI thread."""
    denoised = _DENOISE_FUNCS[algorithm](movie, **kwargs)
    n_frames = movie.shape[-1]
    n_exclude = min(_ljung_box_n_exclude(algorithm, kwargs), default_max_lag(n_frames) - 1)

    preview = _residual_preview_slice(n_frames)
    residual = movie[..., preview].astype(np.float64) - denoised[..., preview].astype(np.float64)
    if preview.stop == n_frames:
        # The preview already covers every frame -- reuse it for the
        # whiteness test too instead of having that function build its
        # own copy of the exact same array (see its docstring).
        ljung_box_failed, ljung_box_total = residual_autocorrelation_failures(
            movie, denoised, n_exclude=n_exclude, residual=residual
        )
    else:
        # The preview is a truncated subset, but the whiteness test
        # still covers the FULL movie -- built block-at-a-time (see that
        # function's docstring) so the preview's cap doesn't also shrink
        # the test's own statistical scope.
        ljung_box_failed, ljung_box_total = residual_autocorrelation_failures(movie, denoised, n_exclude=n_exclude)
    return {
        "denoised": denoised,
        "residual": residual,
        "residual_energy_fraction": residual_energy_fraction(movie, denoised),
        "corr_before": float(local_correlation_projection(movie).mean()),
        "corr_after": float(local_correlation_projection(denoised).mean()),
        "qc_traces": qc_trace_samples(movie, denoised),
        "ljung_box_failed": ljung_box_failed,
        "ljung_box_total": ljung_box_total,
    }


def _run_sweep_candidate(movie: np.ndarray, algorithm: str, corr_before: float, params: dict) -> dict:
    """The run_candidate callback orbit.parameter_sweep.sweep_method
    calls once per parameter combination -- ``params`` is already in
    the denoise function's own kwarg names (see _SWEEP_SPECS), so it's
    passed straight through with no translation. ``corr_before`` is
    passed in rather than recomputed here, since it depends only on
    ``movie``, which is identical across every candidate in the sweep
    (same optimization _run_method_comparison uses for motion
    correction's sv_before/mcm_before). Returns just the metrics;
    sweep_method attaches "params" itself (see its own _SweepRunner)."""
    denoised = _DENOISE_FUNCS[algorithm](movie, **params)
    n_exclude = min(_ljung_box_n_exclude(algorithm, params), default_max_lag(movie.shape[-1]) - 1)
    ljung_box_failed, ljung_box_total = residual_autocorrelation_failures(movie, denoised, n_exclude=n_exclude)
    return {
        "corr_before": corr_before,
        "corr_after": float(local_correlation_projection(denoised).mean()),
        "ljung_box_failed": ljung_box_failed,
        "ljung_box_total": ljung_box_total,
        "residual_energy_fraction": residual_energy_fraction(movie, denoised),
    }


def _run_parameter_sweep(movie: np.ndarray, algorithm: str) -> list[dict]:
    """Parameter-sweep stage for one already-chosen denoising algorithm:
    a small warm-start grid over _SWEEP_SPECS[algorithm]'s 2 highest-
    impact parameters, then a coordinate (one-at-a-time) search over the
    rest, seeded from the grid's winner (orbit.parameter_sweep.sweep_method,
    with orbit.denoising_selection's own ranking injected)."""
    corr_before = float(local_correlation_projection(movie).mean())
    spec = _SWEEP_SPECS[algorithm]
    return sweep_method(
        spec["fixed"], spec["grid"], spec["coordinate"],
        run_candidate=lambda params: _run_sweep_candidate(movie, algorithm, corr_before, params),
        rank_candidates=denoising_rank_candidates,
    )


def _depth_projected_residual_3d(movie: np.ndarray, denoised: np.ndarray) -> np.ndarray:
    """(T, L, W, D) ``movie``/``denoised`` -> the (L, W, T) max-projected
    residual the tab plays as a movie -- computed a frame-block at a time
    (see orbit._blocks) so a large volume never materializes a whole
    ``movie - denoised`` array (float64 *or* float32). Same max-over-depth
    projection as ``depth_project(movie - denoised)`` -- the projection is
    within a single volume, so blocking the time axis doesn't change it."""
    T, L, W = movie.shape[:3]
    out = np.empty((L, W, T), dtype=np.float32)
    for s in iter_axis_slices(movie.shape, axis=0):
        block = np.subtract(movie[s], denoised[s], dtype=np.float32)  # (frames-in-block, L, W, D)
        out[:, :, s] = depth_project(block)  # (L, W, frames-in-block)
    return out


def _run_and_assess_3d(movie: np.ndarray, algorithm: str, **kwargs) -> dict:
    """Volumetric (T, L, W, D) counterpart of _run_and_assess -- runs the
    3D Gaussian/median filter, then depth-projects the movie/denoised
    pair to (L, W, T) so the existing 2D QC pipeline (local correlation,
    qc_trace_samples, Ljung-Box) is reused unmodified rather than
    duplicated in 3D (see orbit._volumetric.depth_project).
    residual_energy_fraction is dimension-agnostic (just a sum of
    squares) and runs on the true 4D arrays directly for a faithful
    whole-volume number, not just a projected slice."""
    denoised = _DENOISE_FUNCS_3D[algorithm](movie, **kwargs)
    projected_before = depth_project(movie)
    projected_after = depth_project(denoised)
    n_exclude = min(_ljung_box_n_exclude(algorithm, kwargs), default_max_lag(projected_before.shape[-1]) - 1)
    ljung_box_failed, ljung_box_total = residual_autocorrelation_failures(
        projected_before, projected_after, n_exclude=n_exclude
    )
    preview = _residual_preview_slice(movie.shape[0])
    return {
        "denoised": projected_after,  # (L, W, T) -- for display/metrics only
        "denoised_3d": denoised,  # (T, L, W, D) -- the real array, for Commit
        "residual": _depth_projected_residual_3d(movie[preview], denoised[preview]),
        "residual_energy_fraction": residual_energy_fraction(movie, denoised),
        "corr_before": float(local_correlation_projection(projected_before).mean()),
        "corr_after": float(local_correlation_projection(projected_after).mean()),
        "qc_traces": qc_trace_samples(projected_before, projected_after),
        "ljung_box_failed": ljung_box_failed,
        "ljung_box_total": ljung_box_total,
    }


def _plot_trace(plots, sample: dict) -> None:
    plot = plots[0]
    plot.plot(sample["before"], pen="r", name="Before")
    plot.plot(sample["after"], pen="g", name="After")


class DenoisingTab(StageTab):
    _stage_name = "Denoising"
    _result_key = "denoised"
    _result_key_3d = "denoised_3d"
    _stage_key = "denoising"
    _supports_volumetric = True

    def __init__(self, state: AppState, parent=None) -> None:
        self._sweep_worker = None
        self._sweep_algorithm_key: str | None = None
        super().__init__(state, apply_label="Apply Denoising", parent=parent)
        self.on_modality_changed()  # reflects state.volumetric's initial value, if already set

    def _build_controls_row(self) -> QHBoxLayout:
        self.method_combo = QComboBox()
        self.method_combo.addItems([label for label, _key in _ALGORITHMS])
        self.method_combo.currentTextChanged.connect(self._update_visible_params)

        self.wavelet_combo = QComboBox()
        self.wavelet_combo.addItems(_WAVELETS)
        self.level_spin = make_spinbox(1, 10, 4)
        self.threshold_combo = QComboBox()
        self.threshold_combo.addItems(_THRESHOLD_METHODS)
        self.gaussian_spatial_spin = make_spinbox(0.0, 50.0, 2.0, step=0.5, decimal=True)
        self.gaussian_temporal_spin = make_spinbox(0.0, 50.0, 0.0, step=0.5, decimal=True)
        self.median_space_spin = make_spinbox(1, 51, 3)
        self.median_time_spin = make_spinbox(1, 51, 1)
        self.pca_n_components_spin = make_spinbox(1, 500, 20)
        self.pca_block_size_spin = make_spinbox(10, 2000, 250)
        self.pca_block_frames_spin = make_spinbox(10, 50000, 5000)
        self.pca_spatial_overlap_spin = make_spinbox(0, 500, 30)
        self.pca_temporal_overlap_spin = make_spinbox(0, 20000, 500)

        self.params_dialog = ParametersDialog(title="Denoising Parameters", parent=self)
        self.params_dialog.add_row("wavelet", self.wavelet_combo, group="wavelet")
        self.params_dialog.add_row("level", self.level_spin, group="wavelet")
        self.params_dialog.add_row("threshold method", self.threshold_combo, group="wavelet")
        self.params_dialog.add_row("spatial width (pixels, 0 = temporal only)", self.gaussian_spatial_spin, group="gaussian")
        self.params_dialog.add_row("temporal width (frames, 0 = spatial only)", self.gaussian_temporal_spin, group="gaussian")
        self.params_dialog.add_row("space_window", self.median_space_spin, group="median")
        self.params_dialog.add_row("time_window", self.median_time_spin, group="median")
        self.params_dialog.add_row("number of components", self.pca_n_components_spin, group="pca")
        self.params_dialog.add_row("block size (pixels)", self.pca_block_size_spin, group="pca")
        self.params_dialog.add_row("block length (frames)", self.pca_block_frames_spin, group="pca")
        self.params_dialog.add_row("spatial overlap (pixels)", self.pca_spatial_overlap_spin, group="pca")
        self.params_dialog.add_row("temporal overlap (frames)", self.pca_temporal_overlap_spin, group="pca")
        self._update_visible_params(self.method_combo.currentText())

        controls_row = QHBoxLayout()
        controls_row.addWidget(QLabel("Method:"))
        controls_row.addWidget(self.method_combo)
        self.params_btn = QPushButton("Parameters...")
        self.params_btn.clicked.connect(self.params_dialog.exec)
        controls_row.addWidget(self.params_btn)
        self.sweep_btn = QPushButton("Sweep Parameters...")
        self.sweep_btn.setEnabled(False)
        self.sweep_btn.setToolTip(
            "Sweeps the CURRENTLY SELECTED algorithm's parameters: a small warm-start grid over "
            "its 2 highest-impact parameters, then a one-at-a-time search over the rest, seeded "
            "from the grid's winner."
        )
        self.sweep_btn.clicked.connect(self._sweep_parameters)
        controls_row.addWidget(self.sweep_btn)
        controls_row.addWidget(self.commit_controls)
        controls_row.addStretch()
        return controls_row

    def _build_metrics(self) -> None:
        self.metrics_label = QLabel("Run denoising to see quality metrics.")
        self.panel.add_metric_widget(self.metrics_label)
        self.panel.add_extra_movie_button("after", "residual", "Play Residual Movie")

        self._location_markers = add_location_markers(self.panel.before_view)
        self.trace_grid = QCPlotGrid("Example signal pixels", "Example noise pixels", xlabel="frame", ylabel="intensity")
        self.panel.add_metric_widget(self.trace_grid)

    def _update_visible_params(self, label: str) -> None:
        """Only the fields relevant to the selected algorithm are shown
        in the Parameters popup -- e.g. wavelet/level/threshold method
        stay hidden while a Gaussian or Median method is selected."""
        group = _GROUP_BY_ALGORITHM[_ALGORITHM_KEYS[label]]
        self.params_dialog.show_only_group(group)

    def _method_tools_available(self) -> bool:
        """Whether Sweep Parameters should be enabled right now -- mirrors
        commit_controls' own apply-enabled condition, since the sweep only
        covers the 2D algorithms (_SWEEP_SPECS has no volumetric entry)
        and needs data loaded. One place for this so _on_data_reset,
        on_modality_changed, and the worker's own finished/failed handlers
        can't drift apart (same reasoning as MotionCorrectionTab's own
        _method_tools_available)."""
        return self.state.active_data() is not None and not self.state.volumetric

    def _on_data_reset(self) -> None:
        self._location_markers.clear()
        self.sweep_btn.setEnabled(self._method_tools_available())

    def _current_fingerprint(self) -> dict:
        """Only the fields the *selected* algorithm actually uses -- e.g.
        Gaussian never touches wavelet/level/pca_block_size/etc., so
        recording every algorithm's own unused fields alongside it would
        misrepresent what this commit actually ran with, both in a saved
        session and in the "Generate Report" PDF. Shared by both the 2D
        and volumetric paths (only gaussian/median are selectable when
        volumetric, so this same branching already covers that case)."""
        algorithm = _ALGORITHM_KEYS[self.method_combo.currentText()]
        params = dict(algorithm=self.method_combo.currentText())
        if algorithm in ("wavelet_time", "wavelet_space"):
            params["wavelet"] = self.wavelet_combo.currentText()
            params["level"] = self.level_spin.value()
            params["threshold_method"] = self.threshold_combo.currentText()
        elif algorithm == "gaussian":
            params["spatial_sigma"] = self.gaussian_spatial_spin.value()
            params["temporal_sigma"] = self.gaussian_temporal_spin.value()
        elif algorithm == "median":
            params["space_window"] = self.median_space_spin.value()
            params["time_window"] = self.median_time_spin.value()
        else:  # pca
            params["pca_n_components"] = self.pca_n_components_spin.value()
            params["pca_block_size"] = self.pca_block_size_spin.value()
            params["pca_block_frames"] = self.pca_block_frames_spin.value()
            params["pca_spatial_overlap"] = self.pca_spatial_overlap_spin.value()
            params["pca_temporal_overlap"] = self.pca_temporal_overlap_spin.value()
        return params

    def restore_params(self, params: dict) -> None:
        if "algorithm" in params:
            self.method_combo.setCurrentText(params["algorithm"])
        if "threshold_method" in params:
            self.threshold_combo.setCurrentText(params["threshold_method"])
        if "wavelet" in params:
            self.wavelet_combo.setCurrentText(params["wavelet"])
        for key, spin in (
            ("level", self.level_spin), ("spatial_sigma", self.gaussian_spatial_spin),
            ("temporal_sigma", self.gaussian_temporal_spin), ("space_window", self.median_space_spin),
            ("time_window", self.median_time_spin), ("pca_n_components", self.pca_n_components_spin),
            ("pca_block_size", self.pca_block_size_spin), ("pca_block_frames", self.pca_block_frames_spin),
            ("pca_spatial_overlap", self.pca_spatial_overlap_spin),
            ("pca_temporal_overlap", self.pca_temporal_overlap_spin),
        ):
            if key in params:
                spin.setValue(params[key])

    def _extract_metrics(self, result: dict) -> dict:
        return dict(
            residual_energy_fraction=result["residual_energy_fraction"], corr_before=result["corr_before"],
            corr_after=result["corr_after"], ljung_box_failed=result["ljung_box_failed"],
            ljung_box_total=result["ljung_box_total"],
        )

    def _algorithm_and_kwargs(self) -> tuple[str, dict]:
        algorithm = _ALGORITHM_KEYS[self.method_combo.currentText()]
        if algorithm in ("wavelet_time", "wavelet_space"):
            kwargs = dict(
                wavelet=self.wavelet_combo.currentText(),
                level=self.level_spin.value(),
                method=self.threshold_combo.currentText(),
            )
        elif algorithm == "gaussian":
            kwargs = dict(
                spatial_sigma=self.gaussian_spatial_spin.value(), temporal_sigma=self.gaussian_temporal_spin.value()
            )
        elif algorithm == "median":
            kwargs = dict(space_window=self.median_space_spin.value(), time_window=self.median_time_spin.value())
        else:
            block = self.pca_block_size_spin.value()
            kwargs = dict(
                n_components=self.pca_n_components_spin.value(), block_size=(block, block),
                block_frames=self.pca_block_frames_spin.value(),
                spatial_overlap=self.pca_spatial_overlap_spin.value(),
                temporal_overlap=self.pca_temporal_overlap_spin.value(),
            )
        return algorithm, kwargs

    def _start_worker(self, movie: np.ndarray) -> None:
        algorithm, kwargs = self._algorithm_and_kwargs()
        self._pending_step_label = _PIPELINE_LABELS[algorithm]

        self.worker = run_worker(
            self.busy_bar, "Running denoising and metrics (this can take a while)...",
            _run_and_assess, movie, algorithm, on_success=self._on_finished, on_failure=self._on_failed, **kwargs,
        )

    def _disable_controls_for_background_job(self) -> None:
        """Sweep Parameters is an independent FunctionWorker sharing
        self.busy_bar with Apply/Commit's own worker, so only one may
        run at a time (same reasoning as MotionCorrectionTab's own
        version of this method)."""
        self.sweep_btn.setEnabled(False)
        self.commit_controls.set_apply_enabled(False)
        self.commit_controls.set_commit_enabled(False)

    def _restore_controls_after_background_job(self) -> None:
        """Inverse of _disable_controls_for_background_job -- recomputed
        from the actual current state rather than unconditionally
        re-enabled, so a data reset or volumetric toggle that happened
        mid-sweep isn't overwritten once the worker finishes."""
        self.sweep_btn.setEnabled(self._method_tools_available())
        self.commit_controls.set_apply_enabled(self.state.active_data() is not None)
        self.commit_controls.set_commit_enabled(self._pending_result is not None)

    def _sweep_parameters(self) -> None:
        """Runs the parameter-sweep stage (_run_parameter_sweep) for
        whichever algorithm is CURRENTLY SELECTED in the combo, in the
        background, and shows its ranking in a ParameterSweepDialog --
        never touches self.worker/_pending_result/Commit on its own, same
        as MotionCorrectionTab's own version of this button. The
        algorithm is captured now (self._sweep_algorithm_key) rather than
        re-read from the combo once the worker finishes, so switching
        algorithms while the sweep is running can't mislabel its own
        results."""
        movie = self.state.active_data()
        if movie is None:
            QMessageBox.warning(self, "No data", "Load data on the Load tab first.")
            return

        self._sweep_algorithm_key = _ALGORITHM_KEYS[self.method_combo.currentText()]
        self._disable_controls_for_background_job()
        self._sweep_worker = run_worker(
            self.busy_bar, "Sweeping parameters (grid warm start, then a one-at-a-time search)...",
            _run_parameter_sweep, preview_slice(movie), self._sweep_algorithm_key,
            on_success=self._on_sweep_finished, on_failure=self._on_sweep_failed,
        )

    def _on_sweep_finished(self, ranked: list[dict]) -> None:
        self.busy_bar.stop("")
        self._restore_controls_after_background_job()
        dialog = ParameterSweepDialog(
            ranked, _PIPELINE_LABELS[self._sweep_algorithm_key], parent=self,
            metric_columns=DENOISING_METRIC_COLUMNS, render_metrics=denoising_metric_values,
            score_description=(
                "Score combines local-correlation gain and Ljung-Box pass rate (equal weight, each\n"
                "normalized across these candidates); residual energy fraction is shown for "
                "information only."
            ),
        )
        if dialog.exec() and dialog.selected_candidate is not None:
            widget_params = _sweep_params_to_widget_params(dialog.selected_candidate["params"])
            self.restore_params(widget_params)
            self.status_label.setText(
                f"Adopted a parameter combination from the {_PIPELINE_LABELS[self._sweep_algorithm_key]} "
                "sweep -- click Apply to run it."
            )

    def _on_sweep_failed(self, message: str) -> None:
        self.busy_bar.stop("Sweep failed.")
        self._restore_controls_after_background_job()
        QMessageBox.critical(self, "Parameter sweep failed", message)

    @staticmethod
    def _temporal_margin(algorithm: str, kwargs: dict) -> int:
        """Extra frames to read on each side of a chunk so a temporal
        filter's edge frames aren't computed from a truncated window --
        0 for algorithms with no temporal reach (wavelet_space, or
        gaussian/median with their temporal parameter left at its
        no-op default). Matches scipy.ndimage's own default truncate=4.0
        for the Gaussian case; verified numerically identical to the
        whole-movie result for both gaussian and median (see tests)."""
        if algorithm == "gaussian":
            temporal_sigma = kwargs["temporal_sigma"]
            return int(np.ceil(4 * temporal_sigma)) if temporal_sigma > 0 else 0
        if algorithm == "median":
            return kwargs["time_window"] // 2
        return 0

    def _chunked_commit(self, source: np.ndarray, output_path: Path) -> np.ndarray:
        algorithm, kwargs = self._algorithm_and_kwargs()
        if algorithm == "wavelet_time":
            raise NotImplementedError(
                "Wavelet Denoising (Temporal) needs each pixel's whole time series and can't be "
                "committed chunk-by-chunk against a memory-mapped movie -- use Wavelet (Spatial), "
                "Gaussian, or Median for very large files, or turn off memory mapping on the Load tab."
            )
        if algorithm == "pca":
            # Unlike the local-window filters below, PCA Denoising's
            # blocks are a *global* tiling of the whole movie, blended
            # where they overlap -- chunking Commit at any granularity
            # other than that exact same tiling would silently diverge
            # from what one whole-movie call produces (not just an
            # approximation of it), and reproducing that tiling exactly
            # would require accumulator arrays sized to the whole movie,
            # defeating chunked Commit's entire bounded-memory point.
            raise NotImplementedError(
                "PCA Denoising's blocks span a large, blended region of the whole movie and can't "
                "be committed chunk-by-chunk without changing the result -- use Wavelet (Spatial), "
                "Gaussian, or Median for very large memory-mapped files, or turn off memory "
                "mapping on the Load tab."
            )

        margin = self._temporal_margin(algorithm, kwargs)
        denoise_fn = _DENOISE_FUNCS[algorithm]
        T = source.shape[-1]
        output = create_fits_memmap(output_path, source.shape, np.float32)

        for t0 in range(0, T, self._chunk_frames):
            t1 = min(t0 + self._chunk_frames, T)
            pad_lo = min(margin, t0)
            pad_hi = min(margin, T - t1)
            chunk = np.asarray(source[:, :, t0 - pad_lo : t1 + pad_hi], dtype=np.float32)
            denoised_chunk = denoise_fn(chunk, **kwargs)
            output[:, :, t0:t1] = denoised_chunk[:, :, pad_lo : pad_lo + (t1 - t0)]

        output.flush()
        return output

    def _render_result(self, result: dict) -> None:
        if self.state.volumetric:
            self.panel.set_before_volume(preview_slice_volumetric(self._input_movie))
            self.panel.set_after_volume(result[self._result_key_3d])
        else:
            before = preview_slice(self._input_movie)
            self.panel.before_view.setImage(before.mean(axis=2))
            self.panel.after_view.setImage(result["denoised"].mean(axis=2))
            self.panel.set_after_movie(result["denoised"])
        self.panel.set_movie("residual", result["residual"])

        ljung_box_pct = 100 * result["ljung_box_failed"] / result["ljung_box_total"] if result["ljung_box_total"] else 0.0
        self.metrics_label.setText(
            f"Residual energy fraction: {result['residual_energy_fraction']:.3f}\n"
            f"Mean local correlation before -> after: "
            f"{result['corr_before']:.3f} -> {result['corr_after']:.3f}\n"
            f"Residual fails whiteness test (Ljung-Box): "
            f"{result['ljung_box_failed']}/{result['ljung_box_total']} pixels ({ljung_box_pct:.1f}%)"
        )

        qc_traces = result["qc_traces"]
        if not self.state.volumetric:  # markers sit on the 2D before_view, hidden in 3D mode
            marker_xs, marker_ys = pixels_to_data_pos(
                self.panel.before_view.getImageItem(),
                [s["row"] + 0.5 for s in qc_traces], [s["col"] + 0.5 for s in qc_traces],
            )
            self._location_markers.setData(marker_xs, marker_ys)
        peak_samples, low_samples = split_by_kind(qc_traces)
        self.trace_grid.fill(peak_samples, low_samples, _plot_trace)

    # -- Volumetric (state.volumetric) path -----------------------------
    #
    # Same branching pattern as MotionCorrectionTab: each entry point
    # checks self.state.volumetric first, falling through to the
    # unmodified 2D behavior above when it's off. Only Gaussian/Median
    # have a 3D implementation (orbit.denoising_3d), so the method combo
    # is restricted to them whenever volumetric data is in play (see
    # on_modality_changed). Filtering always runs against the true
    # (T, L, W, D) volume; depth_project (see _run_and_assess_3d) is only
    # ever used to feed a display-friendly (L, W, T) projection into the
    # existing 2D panel/metrics widgets above, unmodified.

    def on_modality_changed(self) -> None:
        """Reacts to the Load tab's Volumetric toggle (wired in app.py) --
        disables Wavelet (Temporal/Spatial)/PCA (no 3D implementation
        yet) and forces the combo onto Gaussian or Median whenever
        volumetric data is in play."""
        volumetric = self.state.volumetric
        model = self.method_combo.model()
        for i, (_label, key) in enumerate(_ALGORITHMS):
            if key in _DENOISE_FUNCS_3D:
                continue
            item = model.item(i)
            item.setEnabled(not volumetric)
            item.setToolTip("Not yet available for volumetric data." if volumetric else "")
        if volumetric and _ALGORITHM_KEYS[self.method_combo.currentText()] not in _DENOISE_FUNCS_3D:
            self.method_combo.setCurrentIndex(2)  # "Gaussian Filter"
        self.sweep_btn.setEnabled(self._method_tools_available())

    def _volumetric_algorithm_and_kwargs(self) -> tuple[str, dict]:
        algorithm = _ALGORITHM_KEYS[self.method_combo.currentText()]
        if algorithm == "gaussian":
            kwargs = dict(
                spatial_sigma=self.gaussian_spatial_spin.value(), temporal_sigma=self.gaussian_temporal_spin.value()
            )
        else:
            kwargs = dict(space_window=self.median_space_spin.value(), time_window=self.median_time_spin.value())
        return algorithm, kwargs

    def _start_worker_volumetric(self, movie: np.ndarray) -> None:
        algorithm, kwargs = self._volumetric_algorithm_and_kwargs()
        self._pending_step_label = _PIPELINE_LABELS[algorithm]
        self.worker = run_worker(
            self.busy_bar, "Running denoising and metrics (this can take a while)...",
            _run_and_assess_3d, movie, algorithm, on_success=self._on_finished, on_failure=self._on_failed, **kwargs,
        )

    def _chunked_commit_volumetric(self, source: np.ndarray, output_path: Path) -> np.ndarray:
        algorithm, kwargs = self._volumetric_algorithm_and_kwargs()
        margin = self._temporal_margin(algorithm, kwargs)
        denoise_fn = _DENOISE_FUNCS_3D[algorithm]
        T = source.shape[0]
        output = create_fits_memmap(output_path, source.shape, np.float32)

        for t0 in range(0, T, self._chunk_frames):
            t1 = min(t0 + self._chunk_frames, T)
            pad_lo = min(margin, t0)
            pad_hi = min(margin, T - t1)
            chunk = np.asarray(source[t0 - pad_lo : t1 + pad_hi], dtype=np.float32)
            denoised_chunk = denoise_fn(chunk, **kwargs)
            output[t0:t1] = denoised_chunk[pad_lo : pad_lo + (t1 - t0)]

        output.flush()
        return output
