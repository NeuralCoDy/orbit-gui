"""Source Extraction tab: finds candidate ROI masks and traces. Correlation-
based click-to-add seeding (ported from roiapp) is always available. The
batch Methods are PCA-ICA, CNMF, CNMF-E, GraFT and Real-SEUDO.

Unlike the earlier stages, this one does not turn the movie into a new movie.
It produces a variable-size collection of ROIs, so it does not subclass
StageTab, whose Apply/Commit pattern assumes one candidate movie (see
stage_tab.py).

"Method" only chooses between the batch algorithms. Correlation-based
click-to-add is a separate tool that is always active: clicking the
field-of-view image grows a new ROI preview. As in roiapp, nothing is kept
until "Add ROI" is clicked. Until then the preview is listed as "ROI -1"
(see ROIReviewPanel) and shows its trace when selected, like any added ROI.
Auto-select-seeds and the batch methods skip the preview step and add their
whole batch at once, to be reviewed in the table. No candidate is accepted
automatically. Each needs an explicit Accept before Commit includes it.
Commit adds to AppState.rois rather than replacing it, so one committed set
can mix ROIs from different methods.

Each ROI's neuropil trace (from a dilated ring around its mask, excluding
other ROIs' pixels; see orbit.neuropil) is recomputed for the whole set
whenever the set changes, since one ROI's ring can overlap a newly added
mask.
"""

from __future__ import annotations

import functools
from collections import Counter

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from orbit._masks import masked_mean_trace
from orbit._volumetric import depth_project
from orbit.cnmf import CNMFResult, cnmf_source_extraction, patch_cnmf_source_extraction
from orbit.cnmf_e import cnmf_e_source_extraction, patch_cnmf_e_source_extraction
from orbit.neuropil import compute_neuropil_traces
from orbit.projections import local_correlation_projection
from orbit.roi_extraction_corr import find_seed_candidates, roi_from_seed
from orbit.roi_extraction_graft import GraFTResult, graft_source_extraction, patch_graft_source_extraction
from orbit.roi_extraction_graft_3d import (
    GraFTResult3D,
    _masked_mean_trace_3d,
    graft_source_extraction_3d,
    patch_graft_source_extraction_3d,
)
from orbit.roi_extraction_pca_ica import PCAICAResult, pca_ica_source_extraction
from orbit.roi_extraction_realseudo import RealSeudoResult, real_seudo_source_extraction

from ..io import is_memmap, preview_slice
from ..state import AppState, ROI
from ..theme import WARNING
from ..volumetric_io import preview_slice_volumetric
from ..widgets import BusyBar, ParametersDialog, ROIReviewPanel, confirm_recompute, make_spinbox
from ..workers import FunctionWorker, run_worker

_METHODS = (
    ("PCA-ICA", "pca_ica"),
    ("CNMF", "cnmf"),
    ("CNMF-E", "cnmf_e"),
    ("GraFT", "graft"),
    ("Real-SEUDO", "real_seudo"),
)
_METHOD_KEYS = dict(_METHODS)
_METHOD_ORDER = [key for _label, key in _METHODS]
_PIPELINE_LABELS = {
    "correlation": "Correlation ROIs", "pca_ica": "PCA-ICA", "cnmf": "CNMF", "cnmf_e": "CNMF-E", "graft": "GraFT",
    "real_seudo": "Real-SEUDO",
}

# "Run <N>-frame test" button: runs the selected method with its current
# parameters on only the movie's first N frames, as a quick check of the
# parameters before a possibly very slow full run. Real-SEUDO in particular
# fits one frame at a time, so its cost grows with the frame count (see
# orbit.roi_extraction_realseudo). Disabled when the movie has fewer than N
# frames (see _update_test_button_enabled).
_TEST_N_FRAMES = 10000


def _grow_seeds(movie: np.ndarray, seeds: list[tuple[int, int]], kwargs: dict) -> list[dict]:
    """Worker function (runs off the GUI thread). Returns plain dicts rather
    than ROI objects, because ROI ids are assigned on the GUI thread
    (self._next_id is not safe to touch from a worker thread)."""
    results = []
    for seed in seeds:
        result = roi_from_seed(movie, seed, **kwargs)
        results.append({"seed_loc": seed, "mask": result.mask, "trace": result.trace, "thresh": result.thresh})
    return results


def _reextract_traces(rois: list[ROI], movie: np.ndarray) -> list[ROI]:
    """Worker function (runs off the GUI thread). Recomputes each ROI's
    primary trace from the whole movie. Used at Commit time for a
    memmap-backed dataset, since the batch methods' traces may cover only
    the 5000-frame preview they were fit on (see _capped_worker_movie).
    masked_mean_trace reads only the ROI's pixels (memory grows with mask
    size times T, not with the whole field of view), so this is safe on a
    memmap. Correlation-based ROIs were not fit on a preview, so their
    traces are recomputed to the same values."""
    for roi in rois:
        roi.trace = masked_mean_trace(movie, roi.mask)
    return rois


def _reextract_traces_3d(rois: list[ROI], movie: np.ndarray) -> list[ROI]:
    """Volumetric counterpart of _reextract_traces. Uses
    _masked_mean_trace_3d (time first, 3D mask) instead of
    masked_mean_trace."""
    for roi in rois:
        roi.trace = _masked_mean_trace_3d(movie, roi.mask)
    return rois


def _corr_shared_params(kwargs: dict) -> dict:
    """The part of _corr_kwargs() recorded as each ROI's parameters.
    Excludes local_corr_image (a large array, not a meaningful saved
    parameter) and thresh. Each ROI's resolved threshold (explicit or found
    by the automatic search) comes back as result.thresh and is recorded
    per ROI instead."""
    return {k: v for k, v in kwargs.items() if k not in ("local_corr_image", "thresh")}


class SourceExtractionTab(QWidget):
    data_changed = Signal()  # emitted whenever state.rois changes: Commit, or Clear All

    def __init__(self, state: AppState, parent=None) -> None:
        super().__init__(parent)
        self.state = state
        self.worker: FunctionWorker | None = None
        self._candidates: list[ROI] = []
        self._next_id = 0
        self._corr_image: np.ndarray | None = None
        self._preview_roi: ROI | None = None  # grown but not yet added; listed as "ROI -1"
        self._last_batch_run: tuple | None = None  # (id(movie), fn, sorted kwargs) of the last successful batch run
        # source_method -> number of candidates that method has produced
        # since its last commit. _finish_commit pops it to compute
        # rois_deleted (produced - committed - still pending, at least 0).
        self._produced_since_commit: Counter[str] = Counter()
        self._pending_corr_params: dict = {}  # shared corr_kwargs for the running seed-growing worker
        self._pending_batch_params: dict = {}  # kwargs for the running batch-method worker

        layout = QVBoxLayout(self)

        self.method_combo = QComboBox()
        self.method_combo.addItems([label for label, _key in _METHODS])
        self.method_combo.currentTextChanged.connect(self._on_method_changed)

        self.max_dist_spin = make_spinbox(1, 200, 15, decimal=True)
        self.growth_method_combo = QComboBox()
        self.growth_method_combo.addItems(["local_corr_threshold", "fixed_seed", "flood_fill"])
        self.seed_block_radius_spin = make_spinbox(0, 10, 0)
        self.n_auto_seeds_spin = make_spinbox(1, 200, 10)
        # The correlation widgets are on the main panel, not in the
        # Parameters dialog (see _build_correlation_rows), since the
        # threshold is adjusted often.
        self.corr_thresh_spin = make_spinbox(0.0, 0.95, 0.0, step=0.05, decimal=True)

        self.n_pca_components_spin = make_spinbox(1, 500, 50)
        self.n_ica_components_spin = make_spinbox(1, 200, 40)
        self.cnmf_n_components_spin = make_spinbox(1, 500, 30)
        self.cnmf_search_radius_spin = make_spinbox(1, 200, 10, decimal=True)
        self.cnmf_merge_thresh_spin = make_spinbox(0.0, 1.0, 0.8, step=0.05, decimal=True)

        # Patch-based CNMF splits the field of view (FOV) into overlapping
        # square patches and runs CNMF on each separately. Several costs of
        # whole-FOV CNMF grow with frame area regardless of component count,
        # and patching bounds them (see orbit.cnmf). The patch rows are their
        # own "cnmf_patch" dialog group, shown only when CNMF is selected and
        # this checkbox is checked (_update_patch_rows_visibility).
        self.cnmf_patch_check = QCheckBox("Use patch-based extraction (for large fields of view)")
        self.cnmf_patch_check.toggled.connect(
            lambda: self._update_patch_rows_visibility("cnmf", "cnmf_patch", self.cnmf_patch_check)
        )
        self.cnmf_patch_size_spin = make_spinbox(10, 2000, 80)
        self.cnmf_patch_overlap_spin = make_spinbox(0, 500, 20)
        self.cnmf_components_per_patch_spin = make_spinbox(1, 200, 10)

        # CNMF-E (Zhou et al. 2018), for 1-photon (1P) microendoscopic data.
        # It uses the same alternating spatial/temporal updates as CNMF, but
        # seeds components at peaks of correlation times peak-to-noise ratio
        # (min_corr, min_pnr) instead of intensity peaks, and models the
        # background per pixel from a surrounding ring (ring_inner_radius,
        # ring_outer_radius) instead of only a global low-rank background
        # (see orbit.cnmf_e). ring_downsample and ring_max_fit_frames trade
        # the ring model's fit speed against accuracy (see
        # orbit.cnmf_e_background). They are exposed because no single
        # default suits every field-of-view size.
        self.cnmf_e_n_components_spin = make_spinbox(1, 500, 30)
        self.cnmf_e_search_radius_spin = make_spinbox(1, 200, 10, decimal=True)
        self.cnmf_e_merge_thresh_spin = make_spinbox(0.0, 1.0, 0.8, step=0.05, decimal=True)
        self.cnmf_e_min_corr_spin = make_spinbox(0.0, 1.0, 0.8, step=0.05, decimal=True)
        self.cnmf_e_min_pnr_spin = make_spinbox(0.0, 100.0, 8.0, step=0.5, decimal=True)
        self.cnmf_e_ring_inner_radius_spin = make_spinbox(1, 500, 20, decimal=True)
        self.cnmf_e_ring_outer_radius_spin = make_spinbox(1, 500, 25, decimal=True)
        self.cnmf_e_ring_downsample_spin = make_spinbox(1, 16, 4)
        self.cnmf_e_ring_downsample_spin.setToolTip(
            "How much to spatially shrink the field of view before fitting the ring background model -- "
            "higher is much faster (grid size shrinks quadratically) but coarser. 4 is a reasonable default "
            "at typical recording sizes."
        )
        self.cnmf_e_ring_max_fit_frames_spin = make_spinbox(10, 20000, 500)
        self.cnmf_e_ring_max_fit_frames_spin.setToolTip(
            "How many (evenly-spaced) frames to use when fitting the ring background model's weights -- "
            "more is slower with diminishing accuracy gains past a few hundred."
        )

        self.cnmf_e_patch_check = QCheckBox("Use patch-based extraction (for large fields of view)")
        self.cnmf_e_patch_check.toggled.connect(
            lambda: self._update_patch_rows_visibility("cnmf_e", "cnmf_e_patch", self.cnmf_e_patch_check)
        )
        self.cnmf_e_patch_size_spin = make_spinbox(10, 2000, 80)
        self.cnmf_e_patch_overlap_spin = make_spinbox(0, 500, 20)
        self.cnmf_e_components_per_patch_spin = make_spinbox(1, 200, 10)

        # GraFT (Graph-Filtered Temporal dictionary learning, from the
        # pygraft-gui dependency). Same whole-FOV/patch-based split as CNMF,
        # for the same reason. Patch-based mode is required for a memmap
        # movie (see _on_run_graft_clicked).
        self.graft_n_dict_spin = make_spinbox(1, 500, 20)
        # lambda, lamForb, lamCorr, lamCont and learn_eps are the same params
        # keys that pyGraFT's GUI exposes (ParametersTab in graftapp/tabs.py).
        # Unlike n_dict, they are shared by whole-FOV and patch-based GraFT,
        # since these regularization and convergence settings mean the same
        # in both modes. The lamForb, lamCorr and lamCont defaults are
        # deliberately higher than pyGraFT's GUI defaults (all 0.0), at the
        # user's request.
        self.graft_lambda_spin = make_spinbox(0.0, 100.0, 0.6, step=0.05, decimal=True, decimals=4)
        self.graft_lam_forb_spin = make_spinbox(0.0, 100.0, 0.9, step=0.05, decimal=True, decimals=4)
        self.graft_lam_corr_spin = make_spinbox(0.0, 100.0, 0.5, step=0.05, decimal=True, decimals=4)
        self.graft_lam_cont_spin = make_spinbox(0.0, 100.0, 0.1, step=0.05, decimal=True, decimals=4)
        self.graft_learn_eps_spin = make_spinbox(0.0, 10.0, 0.01, decimal=True, decimals=6)
        self.graft_patch_check = QCheckBox("Use patch-based extraction (for large fields of view)")
        self.graft_patch_check.toggled.connect(
            lambda: self._update_patch_rows_visibility("graft", "graft_patch", self.graft_patch_check)
        )
        self.graft_patch_size_spin = make_spinbox(10, 2000, 50)
        self.graft_patch_overlap_spin = make_spinbox(0, 500, 10)
        self.graft_n_dict_per_patch_spin = make_spinbox(1, 200, 10)

        # Real-SEUDO fits one frame at a time against a growing set of known
        # cells, and adds new cells as their activity is detected (see
        # orbit.roi_extraction_realseudo and orbit.seudo.streaming). It never
        # needs the whole movie in RAM, so it has no patch-based mode and is
        # already safe on a memmap. Defaults match the wrapper's values,
        # which were tuned on real data.
        self.real_seudo_sigma2_spin = make_spinbox(0.0, 10.0, 0.0020, decimal=True, decimals=4)
        self.real_seudo_lambda_blob_spin = make_spinbox(0.0, 1000.0, 10.0, step=0.5, decimal=True)
        self.real_seudo_blob_radius_spin = make_spinbox(0.1, 50.0, 3.0, step=0.1, decimal=True)
        self.real_seudo_pad_space_spin = make_spinbox(0, 200, 5)
        self.real_seudo_lookahead_frames_spin = make_spinbox(1, 100, 3)
        self.real_seudo_lookahead_frames_spin.setToolTip(
            "Forward-looking averaging window before reporting a frame's activity -- improves detection "
            "quality at the cost of this many frames of latency. 1 disables lookahead entirely (immediate, "
            "strictly causal results)."
        )
        self.real_seudo_cutoff_multiplier_spin = make_spinbox(0.1, 100.0, 4.0, step=0.5, decimal=True)
        self.real_seudo_min_roi_size_spin = make_spinbox(1, 100000, 50)
        self.real_seudo_min_avg_px_spin = make_spinbox(-1000.0, 1000.0, -1.0, step=0.5, decimal=True)
        self.real_seudo_min_avg_px_spin.setToolTip(
            "Minimum average brightness for a candidate region -- negative values are multiples of the "
            "local noise level, positive values are an absolute threshold."
        )
        self.real_seudo_mask_blur_rad_spin = make_spinbox(0, 50, 1)
        self.real_seudo_consecutive_frames_spin = make_spinbox(1, 1000, 5)
        self.real_seudo_max_track_gap_spin = make_spinbox(0, 100, 1)
        self.real_seudo_eq8_merge_thresh_spin = make_spinbox(0.0, 1.0, 0.2, step=0.05, decimal=True)
        self.real_seudo_eq9_merge_thresh_spin = make_spinbox(0.0, 1.0, 0.2, step=0.05, decimal=True)

        # Correlation click-to-add's parameters are on the main screen (see
        # _build_correlation_rows) because that tool does not depend on the
        # Method combo. This dialog holds one group per batch Method, and
        # _on_method_changed shows only the selected one (as in
        # DenoisingTab).
        self.params_dialog = ParametersDialog(title="Source Extraction Parameters", parent=self)
        self.params_dialog.add_row("number of PCA components", self.n_pca_components_spin, group="pca_ica")
        self.params_dialog.add_row("number of ICA components", self.n_ica_components_spin, group="pca_ica")
        self.params_dialog.add_row("number of components", self.cnmf_n_components_spin, group="cnmf")
        self.params_dialog.add_row("search radius (px)", self.cnmf_search_radius_spin, group="cnmf")
        self.params_dialog.add_row("merge threshold", self.cnmf_merge_thresh_spin, group="cnmf")
        self.params_dialog.add_row("", self.cnmf_patch_check, group="cnmf")
        self.params_dialog.add_row("patch size (px)", self.cnmf_patch_size_spin, group="cnmf_patch")
        self.params_dialog.add_row("patch overlap (px)", self.cnmf_patch_overlap_spin, group="cnmf_patch")
        self.params_dialog.add_row("components per patch", self.cnmf_components_per_patch_spin, group="cnmf_patch")
        self.params_dialog.add_row("number of components", self.cnmf_e_n_components_spin, group="cnmf_e")
        self.params_dialog.add_row("search radius (px)", self.cnmf_e_search_radius_spin, group="cnmf_e")
        self.params_dialog.add_row("merge threshold", self.cnmf_e_merge_thresh_spin, group="cnmf_e")
        self.params_dialog.add_row("min correlation (seeding)", self.cnmf_e_min_corr_spin, group="cnmf_e")
        self.params_dialog.add_row("min peak-to-noise ratio (seeding)", self.cnmf_e_min_pnr_spin, group="cnmf_e")
        self.params_dialog.add_row("ring model inner radius (px)", self.cnmf_e_ring_inner_radius_spin, group="cnmf_e")
        self.params_dialog.add_row("ring model outer radius (px)", self.cnmf_e_ring_outer_radius_spin, group="cnmf_e")
        self.params_dialog.add_row("ring model downsample factor", self.cnmf_e_ring_downsample_spin, group="cnmf_e")
        self.params_dialog.add_row("ring model max fit frames", self.cnmf_e_ring_max_fit_frames_spin, group="cnmf_e")
        self.params_dialog.add_row("", self.cnmf_e_patch_check, group="cnmf_e")
        self.params_dialog.add_row("patch size (px)", self.cnmf_e_patch_size_spin, group="cnmf_e_patch")
        self.params_dialog.add_row("patch overlap (px)", self.cnmf_e_patch_overlap_spin, group="cnmf_e_patch")
        self.params_dialog.add_row("components per patch", self.cnmf_e_components_per_patch_spin, group="cnmf_e_patch")
        self.params_dialog.add_row("number of dictionary components", self.graft_n_dict_spin, group="graft")
        self.params_dialog.add_row("sparsity (lambda)", self.graft_lambda_spin, group="graft")
        self.params_dialog.add_row("Frobenius regularization (lamForb)", self.graft_lam_forb_spin, group="graft")
        self.params_dialog.add_row("correlation regularization (lamCorr)", self.graft_lam_corr_spin, group="graft")
        self.params_dialog.add_row("continuation regularization (lamCont)", self.graft_lam_cont_spin, group="graft")
        self.params_dialog.add_row("convergence threshold (learn_eps)", self.graft_learn_eps_spin, group="graft")
        self.params_dialog.add_row("", self.graft_patch_check, group="graft")
        self.params_dialog.add_row("patch size (px)", self.graft_patch_size_spin, group="graft_patch")
        self.params_dialog.add_row("patch overlap (px)", self.graft_patch_overlap_spin, group="graft_patch")
        self.params_dialog.add_row("dictionary components per patch", self.graft_n_dict_per_patch_spin, group="graft_patch")
        self.params_dialog.add_row("noise level (sigma2)", self.real_seudo_sigma2_spin, group="real_seudo")
        self.params_dialog.add_row("blob sparsity (lambda_blob)", self.real_seudo_lambda_blob_spin, group="real_seudo")
        self.params_dialog.add_row("blob radius (px)", self.real_seudo_blob_radius_spin, group="real_seudo")
        self.params_dialog.add_row("fit window padding (px)", self.real_seudo_pad_space_spin, group="real_seudo")
        self.params_dialog.add_row("lookahead frames", self.real_seudo_lookahead_frames_spin, group="real_seudo")
        self.params_dialog.add_row("detection cutoff (x noise)", self.real_seudo_cutoff_multiplier_spin, group="real_seudo")
        self.params_dialog.add_row("min ROI size (px)", self.real_seudo_min_roi_size_spin, group="real_seudo")
        self.params_dialog.add_row("min average brightness", self.real_seudo_min_avg_px_spin, group="real_seudo")
        self.params_dialog.add_row("mask blur radius (px)", self.real_seudo_mask_blur_rad_spin, group="real_seudo")
        self.params_dialog.add_row("consecutive frames to promote", self.real_seudo_consecutive_frames_spin, group="real_seudo")
        self.params_dialog.add_row("max track gap (frames)", self.real_seudo_max_track_gap_spin, group="real_seudo")
        self.params_dialog.add_row("merge threshold (candidate-candidate)", self.real_seudo_eq8_merge_thresh_spin, group="real_seudo")
        self.params_dialog.add_row("merge threshold (candidate-known)", self.real_seudo_eq9_merge_thresh_spin, group="real_seudo")

        controls_row = QHBoxLayout()
        controls_row.addWidget(QLabel("Method:"))
        controls_row.addWidget(self.method_combo)
        self.params_btn = QPushButton("Parameters...")
        self.params_btn.clicked.connect(self.params_dialog.exec)
        controls_row.addWidget(self.params_btn)

        self.action_stack = QStackedWidget()
        self.run_pca_ica_btn = self._add_run_action("Run PCA-ICA", self._on_run_pca_ica_clicked)
        self.run_cnmf_btn = self._add_run_action("Run CNMF", self._on_run_cnmf_clicked)
        self.run_cnmf_e_btn = self._add_run_action("Run CNMF-E", self._on_run_cnmf_e_clicked)
        self.run_graft_btn = self._add_run_action("Run GraFT", self._on_run_graft_clicked)
        self.run_real_seudo_btn = self._add_run_action("Run Real-SEUDO", self._on_run_real_seudo_clicked)
        controls_row.addWidget(self.action_stack)

        self.run_test_btn = QPushButton(f"Run {_TEST_N_FRAMES}-frame test")
        self.run_test_btn.clicked.connect(self._on_run_test_clicked)
        self.run_test_btn.setToolTip(
            f"Runs the currently-selected method with its current parameters, capped to just the movie's "
            f"first {_TEST_N_FRAMES} frames -- a quick way to sanity-check parameters before committing to "
            f"a potentially very slow full run. Grayed out if the loaded movie has fewer than "
            f"{_TEST_N_FRAMES} frames."
        )
        controls_row.addWidget(self.run_test_btn)

        self.commit_btn = QPushButton("Commit Accepted ROIs")
        self.commit_btn.clicked.connect(self._commit)
        controls_row.addWidget(self.commit_btn)

        self.clear_all_btn = QPushButton("Clear All Traces / Undo Committed ROIs")
        self.clear_all_btn.clicked.connect(self._on_clear_all_clicked)
        controls_row.addWidget(self.clear_all_btn)
        controls_row.addStretch()
        layout.addLayout(controls_row)

        # Warning label (not a modal dialog) about a poor method/modality
        # pairing, e.g. CNMF-E on 2P data or CNMF on dendritic data. Updated
        # whenever the Method or a Load tab modality toggle changes (see
        # _update_modality_warning).
        self.modality_warning_label = QLabel()
        self.modality_warning_label.setWordWrap(True)
        self.modality_warning_label.setStyleSheet(f"color: {WARNING};")
        self.modality_warning_label.setVisible(False)
        layout.addWidget(self.modality_warning_label)

        layout.addLayout(self._build_correlation_rows())

        self.busy_bar = BusyBar()
        layout.addWidget(self.busy_bar)

        self.status_label = QLabel("No data loaded.")
        layout.addWidget(self.status_label)

        self.review_panel = ROIReviewPanel()
        self.review_panel.pixel_clicked.connect(self._on_pixel_clicked)
        self.review_panel.roi_deleted.connect(self._on_roi_deleted)
        # Clicking the FOV view always seeds a new ROI (there is no separate
        # click mode), so panning (pyqtgraph's default for left-drag) is
        # turned off there.
        self.review_panel.fov_view.getView().setMouseEnabled(x=False, y=False)
        layout.addWidget(self.review_panel)

        self._on_method_changed(self.method_combo.currentText())
        self.on_modality_changed()  # apply state.volumetric's initial value, if already set
        self._update_test_button_enabled()

    def _build_correlation_rows(self) -> QVBoxLayout:
        """Rows for correlation-based click-to-add. This tool does not
        depend on the Method combo (see module docstring), so its
        parameters are on the main screen rather than in the Parameters
        dialog."""
        rows = QVBoxLayout()

        params_row = QHBoxLayout()
        params_row.addWidget(QLabel("Correlation growth -- max_dist (px):"))
        params_row.addWidget(self.max_dist_spin)
        params_row.addWidget(QLabel("growth_method:"))
        params_row.addWidget(self.growth_method_combo)
        params_row.addWidget(QLabel("seed_block_radius (px):"))
        params_row.addWidget(self.seed_block_radius_spin)
        params_row.addStretch()
        rows.addLayout(params_row)

        action_row = QHBoxLayout()
        action_row.addWidget(QLabel("Click FOV to add ROI. Correlation threshold (0 = auto-search):"))
        action_row.addWidget(self.corr_thresh_spin)
        self.add_roi_btn = QPushButton("Add ROI")
        self.add_roi_btn.setEnabled(False)
        self.add_roi_btn.clicked.connect(self._on_add_roi_clicked)
        action_row.addWidget(self.add_roi_btn)
        action_row.addWidget(QLabel("number of auto seeds:"))
        action_row.addWidget(self.n_auto_seeds_spin)
        self.auto_seed_btn = QPushButton("Auto-select seeds...")
        self.auto_seed_btn.clicked.connect(self._on_auto_seed_clicked)
        action_row.addWidget(self.auto_seed_btn)
        action_row.addStretch()
        rows.addLayout(action_row)

        return rows

    def _add_run_action(self, label: str, slot) -> QPushButton:
        """Adds one "Run <Method>" button as its own action_stack page.
        Shared by every batch method.

        The button connects to ``lambda: slot()``, not to ``slot`` directly.
        QPushButton.clicked emits a ``checked: bool`` argument, which a
        direct connection would pass as the first parameter of ``slot``.
        Every ``_on_run_*_clicked`` takes an optional ``n_frames_limit``
        there (for run_test_btn), so a click would pass
        ``n_frames_limit=False``. Since ``False is not None``, that took the
        capped branch and sliced the movie to ``movie[:, :, :False]``, which
        has 0 frames (GraFT then failed with "Found array with 0
        feature(s)"). The lambda drops the argument."""
        widget = QWidget()
        row = QHBoxLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        btn = QPushButton(label)
        btn.clicked.connect(lambda: slot())
        row.addWidget(btn)
        self.action_stack.addWidget(widget)
        return btn

    def _on_method_changed(self, label: str) -> None:
        method = _METHOD_KEYS[label]
        self.params_dialog.show_only_group(method)
        # show_only_group hides the "*_patch" groups, so reapply their visibility
        self._update_patch_rows_visibility("cnmf", "cnmf_patch", self.cnmf_patch_check)
        self._update_patch_rows_visibility("cnmf_e", "cnmf_e_patch", self.cnmf_e_patch_check)
        self._update_patch_rows_visibility("graft", "graft_patch", self.graft_patch_check)
        self.action_stack.setCurrentIndex(_METHOD_ORDER.index(method))
        self._update_modality_warning()

    def _update_modality_warning(self) -> None:
        """Updates the warning about a poor Method/modality pairing, based
        on the Load tab's somatic_1p, somatic_2p, dendrites, axons and
        widefield toggles. It never prevents Run, since a mismatch is not
        necessarily wrong for a given dataset. Called on every Method change
        and every modality-toggle change (see _on_method_changed and
        on_modality_changed)."""
        method = _METHOD_KEYS[self.method_combo.currentText()]
        messages = []

        if self.state.somatic_2p and method == "cnmf_e":
            messages.append("CNMF-E is designed for 1P (microendoscopic) data, but 2P-Somatic is checked.")
        if self.state.somatic_1p and method in ("cnmf", "pca_ica"):
            messages.append(
                f"{self.method_combo.currentText()} is better suited to 2P data, but 1P-Somatic is checked "
                "-- consider CNMF-E instead."
            )
        dendritic_or_axonal_or_widefield = [
            name for name, on in (
                ("Dendrites", self.state.dendrites), ("Axons", self.state.axons), ("Widefield", self.state.widefield),
            ) if on
        ]
        if dendritic_or_axonal_or_widefield and method != "graft":
            messages.append(
                f"{', '.join(dendritic_or_axonal_or_widefield)} is checked -- GraFT is the only method here "
                "well suited to dendritic/axonal/widefield data."
            )

        self.modality_warning_label.setText("⚠ " + "  ".join(messages))
        self.modality_warning_label.setVisible(bool(messages))

    def _update_patch_rows_visibility(self, method: str, group: str, patch_check: QCheckBox) -> None:
        """Shows ``group``'s patch-only rows only when ``method`` is the
        selected Method and its patch checkbox is checked. Shared by the
        batch methods with a patch-based mode (CNMF, CNMF-E, GraFT)."""
        visible = _METHOD_KEYS[self.method_combo.currentText()] == method and patch_check.isChecked()
        self.params_dialog.set_group_visible(group, visible)

    def on_modality_changed(self) -> None:
        """Reacts to the Load tab's Volumetric toggle (wired in app.py).
        Only GraFT has a 3D implementation, so for volumetric data every
        other batch method is disabled and the combo switches to GraFT.
        Correlation-based seeding has no volumetric version yet either.
        self._corr_image stays None for volumetric data (see on_data_loaded),
        so FOV clicks are ignored, and the Auto-select seeds button is
        disabled here rather than showing a misleading "no data" warning."""
        volumetric = self.state.volumetric
        model = self.method_combo.model()
        for i, (_label, key) in enumerate(_METHODS):
            if key == "graft":
                continue
            item = model.item(i)
            item.setEnabled(not volumetric)
            item.setToolTip("Not yet available for volumetric data." if volumetric else "")
        if volumetric and _METHOD_KEYS[self.method_combo.currentText()] != "graft":
            self.method_combo.setCurrentText("GraFT")
        self.auto_seed_btn.setEnabled(not volumetric)
        self._update_modality_warning()
        self._update_test_button_enabled()

    def _update_test_button_enabled(self) -> None:
        """Disables run_test_btn when the active movie has fewer than
        _TEST_N_FRAMES frames, since the test would then be the full run.
        Time is axis 0 for a volumetric (T, L, W, D) movie and axis -1 for a
        2D (H, W, T) one."""
        movie = self.state.active_data()
        if movie is None:
            self.run_test_btn.setEnabled(False)
            return
        n_frames = movie.shape[0] if self.state.volumetric else movie.shape[-1]
        self.run_test_btn.setEnabled(n_frames >= _TEST_N_FRAMES)

    def on_data_loaded(self) -> None:
        movie = self.state.active_data()
        self._candidates = []
        self._clear_preview()
        self._last_batch_run = None  # a new or changed movie clears the "already run" record
        self.review_panel.set_candidates(self._candidates)
        self._update_test_button_enabled()
        if movie is None:
            self._corr_image = None
            self.status_label.setText("No data loaded.")
            return
        self.status_label.setText(f"Ready. shape={movie.shape}")
        if self.state.volumetric:
            # local_correlation_projection expects an (H, W, T) movie, so
            # correlation-based click-to-add is inactive here
            # (self._corr_image stays None; see on_modality_changed). The
            # FOV background shows a depth-projected preview, for display
            # only, as in Motion Correction and Denoising.
            self._corr_image = None
            projected = depth_project(preview_slice_volumetric(movie))
            self.review_panel.set_base_image(projected.mean(axis=2))
            return
        # preview_slice limits a memmap movie to its first 5000 frames.
        # local_correlation_projection loads its whole input into memory,
        # which would otherwise read an arbitrarily large movie just to draw
        # the FOV correlation image.
        self.worker = run_worker(
            self.busy_bar, "Computing local correlation image...",
            local_correlation_projection, preview_slice(movie),
            on_success=self._on_corr_image_ready, on_failure=self._on_failed,
        )

    def _on_corr_image_ready(self, corr_image: np.ndarray) -> None:
        self._corr_image = corr_image
        self.review_panel.set_base_image(corr_image)
        self.busy_bar.stop("")

    def _on_pixel_clicked(self, row: int, col: int) -> None:
        movie = self.state.active_data()
        if movie is None or self._corr_image is None:
            return
        height, width = movie.shape[:2]
        if not (0 <= row < height and 0 <= col < width):
            return
        self._grow_preview(movie, (row, col))

    def _on_auto_seed_clicked(self) -> None:
        movie = self.state.active_data()
        if movie is None or self._corr_image is None:
            QMessageBox.warning(self, "No data", "Load data on the Load tab first.")
            return
        seeds = find_seed_candidates(self._corr_image, n_seeds=self.n_auto_seeds_spin.value())
        if not seeds:
            QMessageBox.information(
                self, "Auto-select seeds", "No seed candidates found above the correlation threshold."
            )
            return
        self._grow_from_seeds(movie, seeds)

    def _corr_kwargs(self) -> dict:
        thresh = self.corr_thresh_spin.value()
        return dict(
            max_dist=self.max_dist_spin.value(),
            growth_method=self.growth_method_combo.currentText(),
            seed_block_radius=self.seed_block_radius_spin.value(),
            local_corr_image=self._corr_image,
            thresh=thresh if thresh > 0 else None,
        )

    def _grow_preview(self, movie: np.ndarray, seed: tuple[int, int]) -> None:
        """Single click: grows a candidate but does not add it to the
        collection. Only _on_add_roi_clicked adds it, as in roiapp, where a
        click grows a preview and "Select ROI" adds it."""
        kwargs = self._corr_kwargs()
        self._pending_corr_params = _corr_shared_params(kwargs)
        self.worker = run_worker(
            self.busy_bar, "Growing ROI preview...",
            _grow_seeds, movie, [seed], kwargs,
            on_success=self._on_preview_grown, on_failure=self._on_failed,
        )

    def _on_preview_grown(self, results: list[dict]) -> None:
        r = results[0]
        self._preview_roi = ROI(
            id=-1, mask=r["mask"], trace=r["trace"], source_method="correlation", status="preview",
            seed_loc=r["seed_loc"], params={**self._pending_corr_params, "threshold": r["thresh"]},
        )
        self.review_panel.set_preview_roi(self._preview_roi)
        grew = bool(r["mask"].any())
        self.add_roi_btn.setEnabled(grew)
        self.busy_bar.stop("")
        self.status_label.setText(
            "Preview ready as 'ROI -1' -- click 'Add ROI' to keep it, or click elsewhere to replace it." if grew else
            f"No ROI grew from {r['seed_loc']} at threshold {r['thresh']:.2f} -- click elsewhere or lower the threshold."
        )

    def _on_add_roi_clicked(self) -> None:
        if self._preview_roi is None:
            return
        self._preview_roi.id = self._next_id
        self._preview_roi.status = "pending"
        self._next_id += 1
        roi, self._preview_roi = self._preview_roi, None
        self.add_roi_btn.setEnabled(False)
        self.review_panel.set_preview_roi(None)
        self._add_candidates([roi])

    def _clear_preview(self) -> None:
        self._preview_roi = None
        self.add_roi_btn.setEnabled(False)
        self.review_panel.set_preview_roi(None)

    def _grow_from_seeds(self, movie: np.ndarray, seeds: list[tuple[int, int]]) -> None:
        """Batch path (Auto-select seeds): every seed's ROI is added
        directly to the collection, to be reviewed in the table afterward
        rather than one at a time."""
        kwargs = self._corr_kwargs()
        self._pending_corr_params = _corr_shared_params(kwargs)
        self.worker = run_worker(
            self.busy_bar, f"Growing {len(seeds)} ROI(s) from seed(s)...",
            _grow_seeds, movie, seeds, kwargs,
            on_success=self._on_seeds_grown, on_failure=self._on_failed,
        )

    def _on_seeds_grown(self, results: list[dict]) -> None:
        rois = self._make_rois(
            [r["mask"] for r in results], [r["trace"] for r in results], "correlation",
            seed_locs=[r["seed_loc"] for r in results], thresholds=[r["thresh"] for r in results],
            params=self._pending_corr_params,
        )
        self._add_candidates(rois)

    def _run_batch_method(
        self, message: str, fn, on_success, worker_movie=None, extra_fingerprint=None, **kwargs
    ) -> None:
        """Launches a batch extraction algorithm in the background. Shared
        by every batch method, since they differ only in the function,
        message, kwargs and result handler. If the same function and
        parameters already ran on this movie, asks for confirmation first,
        since rerunning would reproduce the same candidates.

        ``worker_movie``, if given, is what is passed to ``fn`` (e.g. a
        5000-frame preview_slice of a memmap movie). The "already ran"
        fingerprint still uses the active movie (``id(movie)``), so a memmap
        and an in-RAM load of the same path count as different datasets.
        ``extra_fingerprint`` adds a value to the fingerprint without
        passing it to ``fn``. run_test_btn passes its n_frames_limit here,
        so a test run and a full run with the same parameters are not
        treated as the same run (worker_movie is not part of the
        fingerprint)."""
        movie = self.state.active_data()
        if movie is None:
            QMessageBox.warning(self, "No data", "Load data on the Load tab first.")
            return

        fingerprint = (id(movie), fn, tuple(sorted(kwargs.items())), extra_fingerprint)
        if fingerprint == self._last_batch_run:
            already_done = "This method was already run with these exact parameters on this data."
            if not confirm_recompute(self, already_done):
                return

        def _on_success(result) -> None:
            self._last_batch_run = fingerprint
            on_success(result)

        self.worker = run_worker(
            self.busy_bar, message, fn, worker_movie if worker_movie is not None else movie,
            on_success=_on_success, on_failure=self._on_failed, **kwargs,
        )

    def _capped_worker_movie(
        self, movie: np.ndarray | None, n_frames_limit: int | None, memmap_preview_fn=None, time_axis: int = -1,
    ) -> tuple[np.ndarray | None, str]:
        """Returns the (worker_movie, message suffix) pair that each
        _on_run_*_clicked needs, using two rules shared by every batch
        method. If ``n_frames_limit`` is set (run_test_btn), the movie is
        sliced to that many frames whether or not it is a memmap. Otherwise,
        if the movie is a memmap, ``memmap_preview_fn`` (preview_slice or
        preview_slice_volumetric) is applied so a huge recording is not read
        fully into RAM. Pass None for a method that is already safe on a
        memmap (Real-SEUDO fits one frame at a time). A None worker_movie
        means "use the active movie". ``time_axis`` is 0 for a volumetric
        (T, L, W, D) movie and -1 for a 2D (H, W, T) one."""
        if movie is None:
            return None, ""
        if n_frames_limit is not None:
            worker_movie = movie[:n_frames_limit] if time_axis == 0 else movie[:, :, :n_frames_limit]
            return worker_movie, f" (first {n_frames_limit} frames)"
        if memmap_preview_fn is not None and is_memmap(movie):
            return memmap_preview_fn(movie), ""
        return None, ""

    def _on_run_pca_ica_clicked(self, n_frames_limit: int | None = None) -> None:
        movie = self.state.active_data()
        self._pending_batch_params = dict(
            n_pca_components=self.n_pca_components_spin.value(), n_ica_components=self.n_ica_components_spin.value(),
        )
        # PCA-ICA decomposes the whole (pixels, T) movie at once and has no
        # patch-based mode, so a memmap movie is capped to the same
        # 5000-frame preview used elsewhere in the app instead of being
        # loaded whole.
        worker_movie, suffix = self._capped_worker_movie(movie, n_frames_limit, preview_slice)
        message = f"Running PCA-ICA{suffix}..."
        self._run_batch_method(
            message, pca_ica_source_extraction, self._on_pca_ica_finished,
            worker_movie=worker_movie, extra_fingerprint=n_frames_limit, **self._pending_batch_params,
        )

    def _on_pca_ica_finished(self, result: PCAICAResult) -> None:
        rois = self._make_rois(result.masks, result.traces, "pca_ica", params=self._pending_batch_params)
        self._add_candidates(rois)

    def _refuse_if_memmap_without_patch(self, memmap_input: bool, patch_check: QCheckBox, method_name: str) -> bool:
        """Returns True, after showing a warning, if ``memmap_input`` is true
        and ``patch_check`` is not checked, since whole-FOV mode would read
        the memmap movie fully into RAM. Shared by the batch methods with a
        patch-based mode (CNMF, CNMF-E, GraFT)."""
        if not (memmap_input and not patch_check.isChecked()):
            return False
        QMessageBox.warning(
            self, "Patch-based extraction required",
            f"This movie is memory-mapped -- whole-FOV {method_name} would need to read the entire "
            f"movie into RAM. Check 'Use patch-based extraction' to run {method_name} on it, or turn "
            "off memory mapping on the Load tab.",
        )
        return True

    def _on_run_cnmf_clicked(self, n_frames_limit: int | None = None) -> None:
        movie = self.state.active_data()
        memmap_input = movie is not None and is_memmap(movie)
        # The patch-mode requirement for a memmap movie exists to avoid
        # loading the whole movie. A test run (run_test_btn) only loads its
        # capped slice, so the check is skipped for it.
        if n_frames_limit is None and self._refuse_if_memmap_without_patch(memmap_input, self.cnmf_patch_check, "CNMF"):
            return
        # Both CNMF modes run on the 5000-frame preview of a memmap movie.
        # Patch-based CNMF's memory is already bounded by the patch size,
        # but for movies large enough to need a memmap it is much faster to
        # fit on a representative sample. _commit() re-extracts every
        # accepted ROI's trace from the full movie, so committed traces
        # cover every frame.
        worker_movie, suffix = self._capped_worker_movie(movie, n_frames_limit, preview_slice)

        if self.cnmf_patch_check.isChecked():
            patch = self.cnmf_patch_size_spin.value()
            self._pending_batch_params = dict(
                patch_size=(patch, patch), overlap=self.cnmf_patch_overlap_spin.value(),
                n_components_per_patch=self.cnmf_components_per_patch_spin.value(),
                merge_thresh=self.cnmf_merge_thresh_spin.value(),
                search_radius=self.cnmf_search_radius_spin.value(),
            )
            self._run_batch_method(
                f"Running patch-based CNMF{suffix} (this can take a while)...", patch_cnmf_source_extraction,
                self._on_cnmf_finished, worker_movie=worker_movie, extra_fingerprint=n_frames_limit,
                **self._pending_batch_params,
            )
            return

        self._pending_batch_params = dict(
            n_components=self.cnmf_n_components_spin.value(), search_radius=self.cnmf_search_radius_spin.value(),
            merge_thresh=self.cnmf_merge_thresh_spin.value(),
        )
        self._run_batch_method(
            f"Running CNMF{suffix} (this can take a while)...", cnmf_source_extraction, self._on_cnmf_finished,
            worker_movie=worker_movie, extra_fingerprint=n_frames_limit, **self._pending_batch_params,
        )

    def _on_cnmf_finished(self, result: CNMFResult) -> None:
        rois = self._make_rois(
            result.masks, result.traces, "cnmf", spike_traces=result.spike_traces, params=self._pending_batch_params
        )
        self._add_candidates(rois)

    def _on_run_cnmf_e_clicked(self, n_frames_limit: int | None = None) -> None:
        movie = self.state.active_data()
        memmap_input = movie is not None and is_memmap(movie)
        if n_frames_limit is None and self._refuse_if_memmap_without_patch(memmap_input, self.cnmf_e_patch_check, "CNMF-E"):
            return
        # As in _on_run_cnmf_clicked, a memmap movie is capped to the
        # 5000-frame preview, and _commit() re-extracts every accepted ROI's
        # trace from the full movie.
        worker_movie, suffix = self._capped_worker_movie(movie, n_frames_limit, preview_slice)

        # search_radius, min_corr, min_pnr and ring_* are used by both modes.
        # Whole-FOV mode takes them directly, and patch mode forwards them as
        # **cnmf_e_kwargs to cnmf_e_source_extraction for each patch. Only
        # n_components (whole-FOV) and n_components_per_patch differ.
        ring_params = dict(
            search_radius=self.cnmf_e_search_radius_spin.value(), min_corr=self.cnmf_e_min_corr_spin.value(),
            min_pnr=self.cnmf_e_min_pnr_spin.value(), ring_inner_radius=self.cnmf_e_ring_inner_radius_spin.value(),
            ring_outer_radius=self.cnmf_e_ring_outer_radius_spin.value(),
            ring_downsample=self.cnmf_e_ring_downsample_spin.value(),
            ring_max_fit_frames=self.cnmf_e_ring_max_fit_frames_spin.value(),
        )

        if self.cnmf_e_patch_check.isChecked():
            patch = self.cnmf_e_patch_size_spin.value()
            self._pending_batch_params = dict(
                patch_size=(patch, patch), overlap=self.cnmf_e_patch_overlap_spin.value(),
                n_components_per_patch=self.cnmf_e_components_per_patch_spin.value(),
                merge_thresh=self.cnmf_e_merge_thresh_spin.value(), **ring_params,
            )
            self._run_batch_method(
                f"Running patch-based CNMF-E{suffix} (this can take a while)...", patch_cnmf_e_source_extraction,
                self._on_cnmf_e_finished, worker_movie=worker_movie, extra_fingerprint=n_frames_limit,
                **self._pending_batch_params,
            )
            return

        self._pending_batch_params = dict(
            n_components=self.cnmf_e_n_components_spin.value(), merge_thresh=self.cnmf_e_merge_thresh_spin.value(),
            **ring_params,
        )
        self._run_batch_method(
            f"Running CNMF-E{suffix} (this can take a while)...", cnmf_e_source_extraction, self._on_cnmf_e_finished,
            worker_movie=worker_movie, extra_fingerprint=n_frames_limit, **self._pending_batch_params,
        )

    def _on_cnmf_e_finished(self, result: CNMFResult) -> None:
        rois = self._make_rois(
            result.masks, result.traces, "cnmf_e", spike_traces=result.spike_traces, params=self._pending_batch_params
        )
        self._add_candidates(rois)

    def _graft_shared_params(self) -> dict:
        """lambda, lamForb, lamCorr, lamCont and learn_eps: params keys that
        graft_source_extraction and patch_graft_source_extraction both
        accept (forwarded into the ``params`` of graft.graft or
        graft.patch_graft), so one dict works for either mode. "lambda" is a
        Python keyword, so this is a dict literal rather than
        dict(lambda=...)."""
        return {
            "lambda": self.graft_lambda_spin.value(),
            "lamForb": self.graft_lam_forb_spin.value(),
            "lamCorr": self.graft_lam_corr_spin.value(),
            "lamCont": self.graft_lam_cont_spin.value(),
            "learn_eps": self.graft_learn_eps_spin.value(),
        }

    def _on_run_graft_clicked(self, n_frames_limit: int | None = None) -> None:
        if self.state.volumetric:
            self._on_run_graft_clicked_volumetric(n_frames_limit=n_frames_limit)
            return
        movie = self.state.active_data()
        memmap_input = movie is not None and is_memmap(movie)
        if n_frames_limit is None and self._refuse_if_memmap_without_patch(memmap_input, self.graft_patch_check, "GraFT"):
            return
        # As in _on_run_cnmf_clicked, a memmap movie is capped to the
        # 5000-frame preview in either mode. Patch-based GraFT is already
        # safe on a memmap, but fitting the whole recording would be slow.
        # _commit() re-extracts traces from the full movie.
        worker_movie, suffix = self._capped_worker_movie(movie, n_frames_limit, preview_slice)

        if self.graft_patch_check.isChecked():
            patch = self.graft_patch_size_spin.value()
            overlap = self.graft_patch_overlap_spin.value()
            self._pending_batch_params = dict(
                patch_size=(patch, patch), overlap=(overlap, overlap),
                n_dict_per_patch=self.graft_n_dict_per_patch_spin.value(), **self._graft_shared_params(),
            )
            self._run_batch_method(
                f"Running patch-based GraFT{suffix} (this can take a while)...", patch_graft_source_extraction,
                self._on_graft_finished, worker_movie=worker_movie, extra_fingerprint=n_frames_limit,
                **self._pending_batch_params,
            )
            return

        self._pending_batch_params = dict(n_dict=self.graft_n_dict_spin.value(), **self._graft_shared_params())
        self._run_batch_method(
            f"Running GraFT{suffix} (this can take a while)...", graft_source_extraction, self._on_graft_finished,
            worker_movie=worker_movie, extra_fingerprint=n_frames_limit, **self._pending_batch_params,
        )

    def _on_run_graft_clicked_volumetric(self, n_frames_limit: int | None = None) -> None:
        # The mask must restrict the volume: it must exist, not be empty,
        # and not be all True (a Clear Mask, or an automatic threshold that
        # kept everything, does not reduce the voxel count). Same check as
        # orbit.roi_extraction_graft_3d._require_mask, done here so the
        # worker never starts.
        mask = self.state.mask
        if mask is None or not mask.any() or mask.all():
            QMessageBox.warning(
                self, "Mask required",
                "GraFT on volumetric data requires a real, restricting mask -- run Mask tab "
                "(Auto-threshold) first; an empty or all-kept (Clear Mask) mask isn't enough.",
            )
            return
        movie = self.state.active_data()
        memmap_input = movie is not None and is_memmap(movie)
        if n_frames_limit is None and self._refuse_if_memmap_without_patch(memmap_input, self.graft_patch_check, "GraFT"):
            return
        # Time is axis 0 for a volumetric (T, L, W, D) movie, unlike the 2D
        # (H, W, T) path above.
        worker_movie, suffix = self._capped_worker_movie(movie, n_frames_limit, preview_slice_volumetric, time_axis=0)

        # The mask is bound into the function with functools.partial rather
        # than passed as a kwarg. _run_batch_method's "already ran"
        # fingerprint compares sorted kwargs, and comparing two boolean
        # arrays there would raise ("truth value of an array is
        # ambiguous"). self._pending_batch_params (recorded with each ROI)
        # then holds only JSON-serializable scalars and tuples, as in the 2D
        # path.
        if self.graft_patch_check.isChecked():
            patch = self.graft_patch_size_spin.value()
            overlap = self.graft_patch_overlap_spin.value()
            self._pending_batch_params = dict(
                patch_size=(patch, patch, patch), overlap=overlap,
                n_dict_per_patch=self.graft_n_dict_per_patch_spin.value(), **self._graft_shared_params(),
            )
            fn = functools.partial(patch_graft_source_extraction_3d, mask=self.state.mask)
            self._run_batch_method(
                f"Running patch-based GraFT{suffix} (this can take a while)...", fn,
                self._on_graft_finished, worker_movie=worker_movie, extra_fingerprint=n_frames_limit,
                **self._pending_batch_params,
            )
            return

        self._pending_batch_params = dict(n_dict=self.graft_n_dict_spin.value(), **self._graft_shared_params())
        fn = functools.partial(graft_source_extraction_3d, mask=self.state.mask)
        self._run_batch_method(
            f"Running GraFT{suffix} (this can take a while)...", fn, self._on_graft_finished,
            worker_movie=worker_movie, extra_fingerprint=n_frames_limit, **self._pending_batch_params,
        )

    def _on_graft_finished(self, result: GraFTResult | GraFTResult3D) -> None:
        rois = self._make_rois(result.masks, result.traces, "graft", params=self._pending_batch_params)
        self._add_candidates(rois)

    def _on_run_real_seudo_clicked(self, n_frames_limit: int | None = None) -> None:
        # No memmap or patch handling: real_seudo_source_extraction fits one
        # frame at a time, so it is already safe on a memmap. worker_movie is
        # only needed for run_test_btn's capped run.
        movie = self.state.active_data()
        self._pending_batch_params = dict(
            sigma2=self.real_seudo_sigma2_spin.value(), lambda_blob=self.real_seudo_lambda_blob_spin.value(),
            blob_radius=self.real_seudo_blob_radius_spin.value(), pad_space=self.real_seudo_pad_space_spin.value(),
            lookahead_frames=self.real_seudo_lookahead_frames_spin.value(),
            cutoff_multiplier=self.real_seudo_cutoff_multiplier_spin.value(),
            min_roi_size=self.real_seudo_min_roi_size_spin.value(),
            min_avg_px=self.real_seudo_min_avg_px_spin.value(),
            mask_blur_rad=self.real_seudo_mask_blur_rad_spin.value(),
            consecutive_frames_required=self.real_seudo_consecutive_frames_spin.value(),
            max_track_gap=self.real_seudo_max_track_gap_spin.value(),
            eq8_merge_threshold=self.real_seudo_eq8_merge_thresh_spin.value(),
            eq9_merge_threshold=self.real_seudo_eq9_merge_thresh_spin.value(),
        )
        # memmap_preview_fn=None: no preview cap for a full run (see above).
        worker_movie, suffix = self._capped_worker_movie(movie, n_frames_limit, memmap_preview_fn=None)
        # "(this can take a while)" only for a full run. A capped test run
        # is meant to be quick.
        message = "Running Real-SEUDO (this can take a while)..." if n_frames_limit is None else f"Running Real-SEUDO{suffix}..."
        self._run_batch_method(
            message, real_seudo_source_extraction, self._on_real_seudo_finished,
            worker_movie=worker_movie, extra_fingerprint=n_frames_limit, **self._pending_batch_params,
        )

    def _on_real_seudo_finished(self, result: RealSeudoResult) -> None:
        rois = self._make_rois(result.masks, result.traces, "real_seudo", params=self._pending_batch_params)
        self._add_candidates(rois)

    def _on_run_test_clicked(self) -> None:
        """run_test_btn: runs the selected method with its current
        parameters on the movie's first _TEST_N_FRAMES frames. Each
        _on_run_*_clicked already builds a frame-capped worker_movie from
        its n_frames_limit parameter, so this only dispatches to the right
        one. _on_run_graft_clicked branches to its volumetric version
        itself, so "graft" needs no special case here."""
        method = _METHOD_KEYS[self.method_combo.currentText()]
        handler = {
            "pca_ica": self._on_run_pca_ica_clicked,
            "cnmf": self._on_run_cnmf_clicked,
            "cnmf_e": self._on_run_cnmf_e_clicked,
            "graft": self._on_run_graft_clicked,
            "real_seudo": self._on_run_real_seudo_clicked,
        }[method]
        handler(n_frames_limit=_TEST_N_FRAMES)

    def _make_rois(
        self, masks: list[np.ndarray], traces: list[np.ndarray], source_method: str,
        seed_locs: list[tuple[int, int] | None] | None = None,
        spike_traces: list[np.ndarray | None] | None = None,
        thresholds: list[float | None] | None = None,
        params: dict | None = None,
    ) -> list[ROI]:
        """One ROI per (mask, trace) pair, with ids from self._next_id.
        Shared by every method that produces a batch (correlation seeds and
        the batch methods). ``spike_traces`` comes only from CNMF and CNMF-E
        (their deconvolved output); other methods leave ROI.spike_trace as
        None. ``params`` holds the method's parameters, shared by the whole
        batch. ``thresholds`` is correlation-only: each ROI's resolved
        threshold, added to its params dict (see session_io.py for how
        these are saved)."""
        seed_locs = seed_locs or [None] * len(masks)
        spike_traces = spike_traces or [None] * len(masks)
        thresholds = thresholds or [None] * len(masks)
        rois = []
        for mask, trace, seed_loc, spike_trace, threshold in zip(masks, traces, seed_locs, spike_traces, thresholds):
            roi_params = dict(params) if params else {}
            if threshold is not None:
                roi_params["threshold"] = threshold
            rois.append(
                ROI(
                    id=self._next_id, mask=mask, trace=trace, source_method=source_method,
                    seed_loc=seed_loc, spike_trace=spike_trace, params=roi_params or None,
                )
            )
            self._next_id += 1
        return rois

    def _add_candidates(self, new_rois: list[ROI]) -> None:
        self._candidates.extend(new_rois)
        self._produced_since_commit.update(roi.source_method for roi in new_rois)
        self._refresh_candidates_display()

    def _on_roi_deleted(self, _roi_id: int) -> None:
        # Deleting an ROI frees its pixels for every other ROI's ring too.
        self._sync_candidates()

    def _sync_candidates(self, status_message: str | None = None) -> None:
        """Recomputes neuropil traces for the whole set (any add or delete
        can change every other ROI's ring) and refreshes the review panel.
        Shared by every path that changes self._candidates.
        compute_neuropil_traces uses 2D dilation (orbit.neuropil), so it is
        skipped for volumetric ROIs, whose neuropil_trace stays None.
        ROIReviewPanel needs no such check, since it draws its display-only
        ring from a depth-projected 2D mask (see _project_mask_2d in
        roi_review_panel.py)."""
        movie = self.state.active_data()
        if movie is not None and not self.state.volumetric:
            compute_neuropil_traces(movie, self._candidates)
        self.review_panel.set_candidates(self._candidates)
        if status_message is not None:
            self.status_label.setText(status_message)

    def _refresh_candidates_display(self) -> None:
        self._sync_candidates(f"{len(self._candidates)} ROI(s) in the collection -- review and accept before committing.")
        self.busy_bar.stop("")

    def _on_failed(self, message: str) -> None:
        self.busy_bar.stop("Failed.")
        self.status_label.setText(f"Failed: {message}")
        QMessageBox.critical(self, "Source Extraction failed", message)

    def _commit(self) -> None:
        accepted = [roi for roi in self._candidates if roi.status == "accepted"]
        if not accepted:
            QMessageBox.information(self, "Nothing to commit", "Accept at least one candidate ROI first.")
            return

        movie = self.state.active_data()
        if movie is not None and is_memmap(movie):
            self.commit_btn.setEnabled(False)
            reextract_fn = _reextract_traces_3d if self.state.volumetric else _reextract_traces
            self.worker = run_worker(
                self.busy_bar, "Re-extracting ROI traces from the full movie before committing...",
                reextract_fn, accepted, movie,
                on_success=self._on_traces_reextracted, on_failure=self._on_failed,
            )
            return
        self._finish_commit(accepted)

    def _on_traces_reextracted(self, accepted: list[ROI]) -> None:
        self.commit_btn.setEnabled(True)
        self.busy_bar.stop("")
        self._finish_commit(accepted)

    def _finish_commit(self, accepted: list[ROI]) -> None:
        methods = {roi.source_method for roi in accepted}
        if len(methods) == 1:
            method = methods.pop()
            label = _PIPELINE_LABELS[method]
            n_produced = self._produced_since_commit.pop(method, 0)
            n_remaining = sum(r.source_method == method and r.status != "accepted" for r in self._candidates)
            self.state.commit_rois(
                accepted, label,
                params=accepted[0].params,  # the run's shared params dict (see _make_rois)
                metrics={
                    "rois_committed": len(accepted),
                    "rois_deleted": max(0, n_produced - len(accepted) - n_remaining),
                },
            )
        else:
            label = "Source Extraction"  # mixed methods: no single run's params or counts apply
            self.state.commit_rois(accepted, label)

        self._candidates = [roi for roi in self._candidates if roi.status != "accepted"]
        self._sync_candidates(f"Committed {len(accepted)} ROI(s) as pipeline step '{label}'.")
        self.data_changed.emit()

    def _on_clear_all_clicked(self) -> None:
        """Removes every pending candidate and every committed ROI
        (state.rois), so Source Extraction can be redone without reloading
        the movie. Asks for confirmation first, since removing committed
        ROIs cannot be undone."""
        n_pending = len(self._candidates)
        n_committed = len(self.state.rois)
        if n_pending == 0 and n_committed == 0:
            return

        reply = QMessageBox.question(
            self, "Clear all traces",
            f"This clears {n_pending} pending candidate(s) and undoes {n_committed} already-committed ROI(s). "
            "This cannot be undone. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self._candidates = []
        self._clear_preview()
        self._next_id = 0
        self._produced_since_commit.clear()
        self.state.clear_rois()
        self.review_panel.set_candidates(self._candidates)
        self.status_label.setText("Cleared all candidate and committed ROIs.")
        self.data_changed.emit()
