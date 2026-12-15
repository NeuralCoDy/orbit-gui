"""Shared skeleton for a pipeline-stage tab (Motion Correction, Denoising,
Normalization, ...). Apply runs the stage's algorithm in a background worker
and previews the result as a candidate. Commit makes the candidate the active
dataset and records the step in the pipeline breadcrumb. Nothing overwrites
the active dataset until Commit is clicked.

Subclasses provide the algorithm-specific pieces:
- class attributes `_stage_name`, `_result_key` and `_stage_key`;
- `_build_controls_row` and `_build_metrics` to lay out their own widgets;
- `_current_fingerprint` to snapshot their parameter widgets as a named dict,
  and `restore_params` to set the widgets back from such a dict;
- `_start_worker` to launch the Apply run and `_render_result` to show a
  finished candidate;
- optionally `_extract_metrics`, the headline QC (quality-control) numbers
  recorded with a commit (see session_io.py).

Clicking Apply again with the same input data and parameters as the last
successful run would reproduce the same candidate. This case is caught and
confirmed through a Yes/No dialog rather than blocked, in case the algorithm
is non-deterministic or the user wants to force a rerun.

When the active movie is memmap-backed (disk-backed, see
orbitapp.io.is_memmap), Apply and Commit are two different jobs. Apply
previews only the first 5000 frames, in RAM, with the unmodified algorithm
(see orbitapp.io.preview_slice). Commit reruns the stage over the whole movie
in time chunks and writes straight to a new FITS-backed memmap (see
orbitapp.fits_io), so the full result never has to fit in RAM. Stages that
produce a movie (Motion Correction, Denoising, Normalization) implement
`_chunked_commit`. For any other stage the default raises, so Commit on a
memmap input fails with a dialog instead of silently doing the wrong thing.
For in-RAM input, Commit just promotes the candidate Apply already computed.

A volumetric movie (state.volumetric) runs a separate, dimension-specific
algorithm (e.g. rigid_motion_correct_3d instead of the 2D rigid path), so
on_data_loaded, _apply and _commit each dispatch to a `*_volumetric`
counterpart. Subclasses that support volumetric data set
`_supports_volumetric = True` and implement `_start_worker_volumetric` and
`_result_key_3d` (the counterparts of `_start_worker` and `_result_key`), and
optionally `_chunked_commit_volumetric` for a memmap-backed volumetric Commit.

`_supports_volumetric` defaults to False and must be opted into because every
tab gets on_data_loaded() whenever any tab commits (see the data_changed
wiring in app.py), whether or not it has a volumetric implementation.
Dispatching unconditionally would run the StagePanel-specific preview code of
_on_volumetric_data_loaded on a tab whose self.panel is not a StagePanel
(e.g. Detrending's trace plot), which raises an AttributeError on
self.panel.before_view.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QVBoxLayout, QWidget

from ..io import is_memmap, preview_slice
from ..state import AppState
from ..volumetric_io import preview_slice_volumetric
from ..widgets import BusyBar, CommitControls, StagePanel, confirm_recompute
from ..workers import FunctionWorker, run_worker


class StageTab(QWidget):
    data_changed = Signal()  # emitted only on Commit, not on Apply

    _stage_name = "Stage"  # used in the failure dialog title
    _result_key = "result"  # key into the worker's result dict for the candidate array
    _result_key_3d = "result_3d"  # same, for the volumetric worker's result dict (see class docstring)
    _stage_key = "stage"  # lowercase identifier recorded in AppState.steps / session_io.py
    _chunk_frames = 500  # frames per time chunk in a memmap input's chunked Commit
    _supports_volumetric = False  # True in subclasses that implement the *_volumetric methods
    # Voxel budget for a volumetric Apply preview. Registration converts
    # the preview to float32 (4x the bytes of uint8) and holds gigabyte-scale
    # FFT buffers per volume, so a preview capped only by timepoint count can
    # exhaust memory. About 2e9 voxels keeps the working set to tens of GB.
    # Commit still runs the full movie, chunked.
    _volumetric_preview_max_voxels = 2_000_000_000

    def __init__(
        self,
        state: AppState,
        apply_label: str,
        before_title: str = "Raw (mean projection)",
        after_title: str = "Candidate (mean projection)",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.state = state
        self.worker: FunctionWorker | None = None
        self._input_movie: np.ndarray | None = None
        self._pending_result: dict | None = None
        self._pending_step_label: str | None = None
        self._pending_params: dict = {}
        self._pending_fingerprint: tuple | None = None
        self._last_run: tuple | None = None  # (id(movie), sorted _current_fingerprint() items) of the last successful Apply

        layout = QVBoxLayout(self)

        self.commit_controls = CommitControls(apply_label=apply_label)
        self.commit_controls.set_apply_enabled(False)
        self.commit_controls.apply_clicked.connect(self._apply)
        self.commit_controls.commit_clicked.connect(self._commit)

        layout.addLayout(self._build_controls_row())

        self.busy_bar = BusyBar()
        layout.addWidget(self.busy_bar)

        self.status_label = QLabel("No data loaded.")
        layout.addWidget(self.status_label)

        self.panel = self._build_panel(before_title, after_title)
        layout.addWidget(self.panel)

        self._build_metrics()

    def _build_panel(self, before_title: str, after_title: str) -> QWidget:
        """The stage's main content widget, stored as self.panel. Defaults
        to the shared before/after-image StagePanel. Override it for a stage
        whose main figure is not a pair of images (e.g. a single trace plot).
        In that case also override _show_before_preview (and
        _show_before_preview_volumetric for a volumetric stage), since their
        defaults assume a StagePanel."""
        return StagePanel(before_title=before_title, after_title=after_title)

    def _show_before_preview(self, movie: np.ndarray) -> None:
        """Fills self.panel with a preview of the newly loaded movie, before
        any Apply has run. Called from on_data_loaded. The default assumes
        self.panel is a StagePanel (see _build_panel)."""
        # preview_slice limits a memmap movie to its first 5000 frames.
        # Otherwise this mean projection would read the whole movie from
        # disk just to fill the "Raw" thumbnail.
        self.panel.before_view.setImage(preview_slice(movie).mean(axis=2))
        self.panel.set_before_movie(movie)

    def _build_controls_row(self) -> QHBoxLayout:
        """Returns the row above the busy bar: algorithm choice,
        Parameters button, self.commit_controls, etc."""
        raise NotImplementedError

    def _build_metrics(self) -> None:
        """Adds self.metrics_label and any other QC widgets to self.panel."""
        raise NotImplementedError

    def _on_data_reset(self) -> None:
        """Hook for subclass state that also needs clearing on reload
        (e.g. QC location markers). Does nothing by default."""

    def on_data_loaded(self) -> None:
        if self.state.volumetric and self._supports_volumetric:
            self._on_volumetric_data_loaded()
            return
        movie = self.state.active_data()
        self.commit_controls.set_apply_enabled(movie is not None)
        self.commit_controls.set_commit_enabled(False)
        self._pending_result = None
        self._pending_step_label = None
        self._last_run = None  # a new/changed movie invalidates any prior "already run" state
        self._clear_stale_candidate()
        self._on_data_reset()
        if hasattr(self.panel, "set_volumetric"):
            self.panel.set_volumetric(False)
        if movie is not None:
            self._show_before_preview(movie)
            self.status_label.setText(f"Ready. shape={movie.shape}")

    def _on_volumetric_data_loaded(self) -> None:
        """Volumetric counterpart of on_data_loaded."""
        movie = self.state.active_data()
        self.commit_controls.set_apply_enabled(movie is not None)
        self.commit_controls.set_commit_enabled(False)
        self._pending_result = None
        self._pending_step_label = None
        self._last_run = None
        self._clear_stale_candidate()
        self._on_data_reset()
        if hasattr(self.panel, "set_volumetric"):
            self.panel.set_volumetric(True)
        if movie is not None:
            self._show_before_preview_volumetric(movie)
            self.status_label.setText(f"Ready. shape={movie.shape} (volumetric)")

    def _clear_stale_candidate(self) -> None:
        """Drops this tab's references to its last Apply candidate:
        ``self._input_movie`` and the panel's candidate movies (the "after"
        movie plus any extra slot registered through add_extra_movie_button,
        e.g. Denoising's residual; see StagePanel.clear_candidate_movies).

        These are kept alive so their Play Movie buttons still work right
        after Apply or Commit. They are released once the pipeline has moved
        past this tab, which is when another tab's commit calls this tab's
        on_data_loaded (data_changed is wired only to the other tabs).
        _finish_commit already clears ``_input_movie`` on a successful
        commit. This method also covers a candidate that was applied but
        never committed. Without it, each tab that has run Apply keeps two
        full-size movie arrays alive for the rest of the session. On a
        5-stage pipeline over the default dataset (about 1 GB) this held
        about 9.4 GB of stale arrays.

        self.panel may not hold movies at all (e.g. Detrending's trace-plot
        panel, see _build_panel), so the panel call is guarded."""
        self._input_movie = None
        if hasattr(self.panel, "clear_candidate_movies"):
            self.panel.clear_candidate_movies()

    def _show_before_preview_volumetric(self, movie: np.ndarray) -> None:
        """Volumetric counterpart of _show_before_preview. Shows the
        (T, L, W, D) volume's time-mean in the StagePanel's 3D VolumeView
        (see StagePanel.set_volumetric). The default assumes self.panel is a
        StagePanel. Override it together with _build_panel and
        _show_before_preview for a stage whose main figure is not a pair of
        images (e.g. DetrendingTab, whose volumetric preview is a 1D
        per-volume trace)."""
        self.panel.set_before_volume(preview_slice_volumetric(movie))

    def _current_fingerprint(self) -> dict:
        """Named snapshot (a dict) of every parameter-widget value that
        affects the algorithm's output. It is used both as a fingerprint
        (hashable once its items are sorted) to detect an unchanged rerun,
        and as the parameters recorded with a commit in session_io.py's
        pipeline file. restore_params is the inverse."""
        raise NotImplementedError

    def restore_params(self, params: dict) -> None:
        """Sets this stage's parameter widgets from a saved
        _current_fingerprint() dict when a session is loaded. Subclasses
        should tolerate missing or extra keys, since a saved session may
        predate a newer parameter."""
        raise NotImplementedError

    def _extract_metrics(self, result: dict) -> dict:
        """Headline scalar QC numbers recorded with a commit (see
        session_io.py), e.g. a residual energy fraction or a before/after
        correlation. Empty by default. Only small, JSON-serializable numbers
        belong here, not full arrays."""
        return {}

    def _start_worker(self, movie: np.ndarray) -> None:
        """Sets self._pending_step_label and launches self.worker via
        run_worker, with self._on_finished/self._on_failed as callbacks."""
        raise NotImplementedError

    def _start_worker_volumetric(self, movie: np.ndarray) -> None:
        """Volumetric counterpart of _start_worker. ``movie`` is a
        (T, L, W, D) preview, not (H, W, T). Only subclasses with
        `_supports_volumetric = True` need it, and only those dispatch here,
        so this default is never reached."""
        raise NotImplementedError

    def _apply(self) -> None:
        if self.state.volumetric and self._supports_volumetric:
            self._apply_volumetric()
            return
        movie = self.state.active_data()
        if movie is None:
            QMessageBox.warning(self, "No data", "Load data on the Load tab first.")
            return

        params = self._current_fingerprint()
        fingerprint = (id(movie), tuple(sorted(params.items())))
        if fingerprint == self._last_run:
            message = f"{self._stage_name} was already run with these exact parameters on this data."
            if not confirm_recompute(self, message):
                return

        self._pending_fingerprint = fingerprint
        self._pending_params = params
        # self._input_movie stays the full movie (possibly a memmap longer
        # than 5000 frames), since Commit needs it for the chunked full-movie
        # pass. Only the worker's input is capped.
        self._input_movie = movie
        self.commit_controls.set_apply_enabled(False)
        self.commit_controls.set_commit_enabled(False)
        self._start_worker(preview_slice(movie))

    def _apply_volumetric(self) -> None:
        """Volumetric counterpart of _apply. Same fingerprint check, but
        uses preview_slice_volumetric (with a voxel budget) and
        _start_worker_volumetric."""
        movie = self.state.active_data()
        if movie is None:
            QMessageBox.warning(self, "No data", "Load data on the Load tab first.")
            return

        params = self._current_fingerprint()
        fingerprint = (id(movie), tuple(sorted(params.items())))
        if fingerprint == self._last_run:
            message = f"{self._stage_name} was already run with these exact parameters on this data."
            if not confirm_recompute(self, message):
                return

        self._pending_fingerprint = fingerprint
        self._pending_params = params
        self._input_movie = movie
        self.commit_controls.set_apply_enabled(False)
        self.commit_controls.set_commit_enabled(False)
        preview = preview_slice_volumetric(movie, max_voxels=self._volumetric_preview_max_voxels)
        if preview.shape[0] < movie.shape[0]:
            self.status_label.setText(
                f"Preview: first {preview.shape[0]} of {movie.shape[0]} timepoints "
                "(Commit runs the whole movie, chunked)."
            )
        self._start_worker_volumetric(preview)

    def _render_result(self, result: dict) -> None:
        """Updates the panel images/movies and self.metrics_label (plus
        any other QC widgets) for a finished candidate."""
        raise NotImplementedError

    def _on_finished(self, result: dict) -> None:
        self._last_run = self._pending_fingerprint
        self._pending_result = result
        self._render_result(result)

        self.busy_bar.stop("")
        self.status_label.setText(
            f"Candidate ready (shape={result[self._result_key].shape}). "
            "Click 'Commit to Active Dataset' to keep it, or Apply again to discard and retry."
        )
        self.commit_controls.set_apply_enabled(True)
        self.commit_controls.set_commit_enabled(True)

    def _on_failed(self, message: str) -> None:
        self.busy_bar.stop("Failed.")
        self.status_label.setText(f"Failed: {message}")
        QMessageBox.critical(self, f"{self._stage_name} failed", message)
        self.commit_controls.set_apply_enabled(True)

    def _chunked_commit(self, source: np.ndarray, output_path: Path) -> np.ndarray:
        """Runs this stage over the whole ``source`` memmap (possibly far
        longer than the 5000-frame Apply preview) in time chunks of
        `self._chunk_frames` frames. Writes each chunk into a new FITS-backed
        memmap at ``output_path`` (see orbitapp.fits_io.create_fits_memmap)
        and returns it. Only stages that produce a movie (Motion Correction,
        Denoising, Normalization) override this. For the others, Commit on a
        memmap input fails with a dialog (_on_chunked_commit_failed) instead
        of loading the whole movie into RAM."""
        raise NotImplementedError(f"{self._stage_name} doesn't support committing a memory-mapped movie.")

    def _chunked_commit_volumetric(self, source: np.ndarray, output_path: Path) -> np.ndarray:
        """Volumetric counterpart of _chunked_commit. ``source`` is
        (T, L, W, D). See _run_chunked_commit for the dispatch between the
        two."""
        raise NotImplementedError(f"{self._stage_name} doesn't support committing a memory-mapped volumetric movie.")

    def _run_chunked_commit(self, source: np.ndarray, output_path: Path) -> np.ndarray:
        """The worker function that _start_chunked_commit launches. Picks
        _chunked_commit or _chunked_commit_volumetric so that subclass
        overrides do not repeat that check."""
        if self.state.volumetric and self._supports_volumetric:
            return self._chunked_commit_volumetric(source, output_path)
        return self._chunked_commit(source, output_path)

    def _commit(self) -> None:
        if self._pending_result is None:
            return
        if is_memmap(self._input_movie):
            self._start_chunked_commit()
            return
        if self.state.volumetric and self._supports_volumetric:
            # The worker's result dict contains both a depth-projected 2D
            # array (under _result_key, for the shared display code in
            # _on_finished and _render_result) and the full 4D array (under
            # _result_key_3d). Only Commit needs the 4D one.
            self._finish_commit(self._pending_result[self._result_key_3d])
            return
        self._finish_commit(self._pending_result[self._result_key])

    def _finish_commit(self, data: np.ndarray) -> None:
        metrics = self._extract_metrics(self._pending_result)
        self.state.commit(
            data, self._pending_step_label, stage=self._stage_key, params=self._pending_params, metrics=metrics,
        )
        # _input_movie is only needed as the source for _start_chunked_commit,
        # and nothing reads it after a successful commit. Drop it now rather
        # than waiting for a later tab's commit to call _clear_stale_candidate
        # (see that method's docstring).
        self._input_movie = None
        self.status_label.setText(f"Committed as pipeline step '{self._pending_step_label}'.")
        self.commit_controls.set_commit_enabled(False)
        self.data_changed.emit()

    def _start_chunked_commit(self) -> None:
        self.commit_controls.set_apply_enabled(False)
        self.commit_controls.set_commit_enabled(False)
        fd, path = tempfile.mkstemp(suffix=".fits", prefix=f"orbit_{self._stage_key}_")
        os.close(fd)
        self.worker = run_worker(
            self.busy_bar, f"Committing {self._stage_name} across the full movie (this can take a while)...",
            self._run_chunked_commit, self._input_movie, Path(path),
            on_success=self._on_chunked_commit_finished, on_failure=self._on_chunked_commit_failed,
        )

    def _on_chunked_commit_finished(self, output: np.ndarray) -> None:
        self.busy_bar.stop("")
        self.commit_controls.set_apply_enabled(True)
        self._finish_commit(output)

    def _on_chunked_commit_failed(self, message: str) -> None:
        self.busy_bar.stop("Commit failed.")
        self.status_label.setText(f"Commit failed: {message}")
        QMessageBox.critical(self, f"{self._stage_name} commit failed", message)
        self.commit_controls.set_apply_enabled(True)
        self.commit_controls.set_commit_enabled(True)  # candidate is kept, so the user can retry or Apply again
