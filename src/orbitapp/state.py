"""Shared application state, passed between tabs (mirrors pyGraFT's
graftapp/state.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ROI:
    """One region of interest found by a Source Extraction method. Every
    method produces this type, so later stages (review, export) handle all
    ROIs the same way."""

    id: int
    mask: np.ndarray  # (H, W) bool
    trace: np.ndarray  # (T,) float, mean fluorescence inside the mask
    source_method: str  # "correlation" | "pca_ica" | "cnmf" | "cnmf_e" | "graft" | "real_seudo"
    status: str = "pending"  # "pending" | "accepted" | "rejected"
    spike_trace: np.ndarray | None = None  # deconvolved spikes (CNMF and CNMF-E only)
    seed_loc: tuple[int, int] | None = None  # pixel clicked (correlation method only)
    neuropil_trace: np.ndarray | None = None  # mean over a dilated ring around the ROI, other ROIs excluded
    params: dict | None = None  # the method's own parameters used to produce this ROI (see session_io.py)


@dataclass
class PipelineStep:
    """One committed pipeline stage, recorded in order; session_io.py builds
    its "pipeline" file from these. ``params`` are the algorithm keyword
    arguments used (JSON-serializable plain types only). ``metrics`` are the
    summary quality-control numbers the stage computed (empty for stages
    without any, e.g. Load)."""

    stage: str  # e.g. "motion_correction", "denoising", "normalization", "source_extraction"
    label: str  # human-readable, matches AppState.pipeline's breadcrumb strings
    params: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)


@dataclass
class AppState:
    data_path: str | None = None
    original_data: np.ndarray | None = None  # (H, W, T), as loaded
    preprocessed_data: np.ndarray | None = None  # after the latest *committed* stage
    mask: np.ndarray | None = None  # (H, W) bool, or (L, W, D) for volumetric; set when the Mask tab commits
    pipeline: list[str] = field(default_factory=list)  # committed stage names, e.g. ["Load", "Patch Warp"]
    rois: list[ROI] = field(default_factory=list)  # committed ROIs; accumulates across commits/methods
    steps: list[PipelineStep] = field(default_factory=list)  # parallel to pipeline, with params/metrics attached

    # Load tab's data-modality toggles. They describe the kind of dataset,
    # not one file, so load() does not reset them. For now they only label
    # the header's pipeline diagram (see modality_modifiers) and do not
    # change processing.
    dendrites: bool = False
    axons: bool = False
    widefield: bool = False
    volumetric: bool = False
    somatic_1p: bool = False
    somatic_2p: bool = False

    def modality_modifiers(self) -> list[str]:
        """Names of the Load tab's data-modality toggles that are on, in a
        fixed order, for labeling the header's pipeline diagram (e.g.
        "Current pipeline (widefield):")."""
        names = ("dendrites", "axons", "widefield", "volumetric", "somatic_1p", "somatic_2p")
        return [name for name in names if getattr(self, name)]

    def active_data(self) -> np.ndarray | None:
        """The data later stages should use: the latest committed result if
        there is one, else the loaded movie. A stage tab's uncommitted result
        (see orbitapp.widgets.CommitControls) is not included; only commit()
        changes what this returns."""
        return self.preprocessed_data if self.preprocessed_data is not None else self.original_data

    def load(self, path: str, movie: np.ndarray) -> None:
        """Register newly loaded data and reset the pipeline, committed data,
        mask and ROIs, since they belong to the previous file."""
        self.data_path = path
        self.original_data = movie
        self.preprocessed_data = None
        self.mask = None
        self.pipeline = ["Load"]
        self.rois = []
        self.steps = [PipelineStep(stage="load", label="Load", params={"data_path": path})]

    def commit(self, data: np.ndarray, step_name: str, stage: str = "", params: dict | None = None,
               metrics: dict | None = None) -> None:
        """Make ``data`` the active dataset and record ``step_name`` in the
        pipeline. Called when the user clicks Commit; this is the only way
        active_data() should change after loading."""
        self.preprocessed_data = data
        self.pipeline.append(step_name)
        self.steps.append(PipelineStep(stage=stage, label=step_name, params=params or {}, metrics=metrics or {}))

    def commit_rois(
        self, new_rois: list[ROI], step_name: str, params: dict | None = None, metrics: dict | None = None,
    ) -> None:
        """Add newly accepted ROIs to the committed set and record
        ``step_name`` in the pipeline. Unlike commit(), which replaces the
        active movie, ROIs accumulate across rounds and methods. ``params``
        are a batch method's parameters; correlation-based ROIs store their
        own seed_loc and params on each ROI instead. ``metrics`` are this
        commit's summary numbers (e.g. how many of the run's candidates were
        committed or deleted); see SourceExtractionTab._finish_commit."""
        self.rois.extend(new_rois)
        self.pipeline.append(step_name)
        self.steps.append(
            PipelineStep(stage="source_extraction", label=step_name, params=params or {}, metrics=metrics or {})
        )

    def clear_rois(self) -> None:
        """Remove every committed ROI, so Source Extraction can be redone
        without reloading the movie. The source-extraction steps are removed
        from the pipeline too, since they would otherwise list ROIs that no
        longer exist. (Other stages' steps stay as a record of what ran.)
        self.pipeline is always the labels of self.steps in order, so it is
        rebuilt from the filtered steps."""
        self.rois = []
        self.steps = [step for step in self.steps if step.stage != "source_extraction"]
        self.pipeline = [step.label for step in self.steps]
