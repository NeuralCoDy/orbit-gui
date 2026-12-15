"""Save tab: writes two kinds of HDF5 file (see orbitapp.session_io for the
schema). "Save Pipeline" writes only the reproducibility recipe: the ordered
steps and their parameters, the seed and threshold of each correlation-based
ROI, and ROI Validation's last-used auto-classify and Run-SEUDO parameters.
"Full Save" also writes an output file with the derived results: ROI masks,
traces, spike traces and neuropil traces, each stage's QC metrics, and ROI
Validation's classifications and transient times. Movies are never saved.
"Load Session" reopens the original movie from its recorded path instead.

This tab only collects the data to write and reads the files back. MainWindow
rebuilds AppState and refreshes the other tabs from a loaded session (see its
_on_session_loaded), as it does for every other cross-tab refresh.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFileDialog, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from .. import session_io
from ..state import AppState
from .roi_validation_tab import ROIValidationTab

_FILE_FILTER = "HDF5 files (*.h5 *.hdf5)"


def _derive_paths(base_path: str) -> tuple[Path, Path]:
    """The paired (pipeline, output) paths a Full Save writes, derived from
    one user-chosen path. An existing _pipeline or _output suffix is
    stripped first so that re-saving to an earlier name does not stack
    suffixes."""
    p = Path(base_path)
    stem = p.stem
    for suffix in ("_pipeline", "_output"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    suffix = p.suffix or ".h5"
    return p.with_name(f"{stem}_pipeline{suffix}"), p.with_name(f"{stem}_output{suffix}")


def _sibling_path(path: str, from_tag: str, to_tag: str) -> Path | None:
    p = Path(path)
    if from_tag not in p.stem:
        return None
    return p.with_name(p.stem.replace(from_tag, to_tag) + p.suffix)


def _load_with_sibling(path: str) -> tuple[dict | None, dict | None]:
    """Loads the chosen file as a pipeline or output file (whichever it is),
    then also loads its sibling if one exists under the _pipeline/_output
    naming convention. Picking either file of a Full Save pair restores
    both."""
    pipeline_data = output_data = None
    try:
        pipeline_data = session_io.load_pipeline(path)
    except KeyError:
        pass

    if pipeline_data is not None:
        sibling = _sibling_path(path, "_pipeline", "_output")
        if sibling is not None and sibling.exists():
            output_data = session_io.load_output(str(sibling))
    else:
        try:
            output_data = session_io.load_output(path)
        except KeyError:
            pass
        sibling = _sibling_path(path, "_output", "_pipeline")
        if sibling is not None and sibling.exists():
            pipeline_data = session_io.load_pipeline(str(sibling))

    return pipeline_data, output_data


class SaveTab(QWidget):
    session_loaded = Signal(dict)  # {"pipeline": dict|None, "output": dict|None}

    def __init__(self, state: AppState, roi_validation_tab: ROIValidationTab, parent=None) -> None:
        super().__init__(parent)
        self.state = state
        self.roi_validation_tab = roi_validation_tab

        layout = QVBoxLayout(self)

        self.save_pipeline_btn = QPushButton("Save Pipeline...")
        self.save_pipeline_btn.setToolTip(
            "Saves the reproducibility recipe only: ordered steps and their parameters, "
            "correlation-based ROIs' seed location/threshold in the order added, and ROI "
            "Validation's last-used parameters. No movie or ROI mask/trace data."
        )
        self.save_pipeline_btn.clicked.connect(self._on_save_pipeline_clicked)
        layout.addWidget(self.save_pipeline_btn)

        self.full_save_btn = QPushButton("Full Save (Pipeline + Output)...")
        self.full_save_btn.setToolTip(
            "Saves the pipeline recipe AND the actual results: ROI masks/traces/spike traces/"
            "neuropil traces, each committed stage's QC metrics, and ROI Validation's actual "
            "classification and transient times. Two files, written together."
        )
        self.full_save_btn.clicked.connect(self._on_full_save_clicked)
        layout.addWidget(self.full_save_btn)

        self.load_btn = QPushButton("Load Session...")
        self.load_btn.clicked.connect(self._on_load_session_clicked)
        layout.addWidget(self.load_btn)

        self.status_label = QLabel(
            "Movies are never saved -- a session re-associates with the original file by its "
            "recorded path when loaded."
        )
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        layout.addStretch(1)

    def _on_save_pipeline_clicked(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Pipeline", "", _FILE_FILTER)
        if not path:
            return
        session_io.save_pipeline(self.state, self.roi_validation_tab.export_pipeline_params(), path)
        self.status_label.setText(f"Saved pipeline to {path}")

    def _on_full_save_clicked(self) -> None:
        base_path, _ = QFileDialog.getSaveFileName(self, "Full Save (Pipeline + Output)", "", _FILE_FILTER)
        if not base_path:
            return
        pipeline_path, output_path = _derive_paths(base_path)
        session_io.save_pipeline(self.state, self.roi_validation_tab.export_pipeline_params(), pipeline_path)
        session_io.save_output(self.state, self.roi_validation_tab.export_results(), output_path)
        self.status_label.setText(f"Saved pipeline to {pipeline_path} and output to {output_path}")

    def _on_load_session_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load Session", "", _FILE_FILTER)
        if not path:
            return
        try:
            pipeline_data, output_data = _load_with_sibling(path)
        except OSError as exc:
            QMessageBox.critical(self, "Load failed", str(exc))
            return
        if pipeline_data is None and output_data is None:
            QMessageBox.critical(self, "Load failed", "That file doesn't look like a saved pipeline or output session.")
            return

        self.session_loaded.emit({"pipeline": pipeline_data, "output": output_data})

        parts = []
        if pipeline_data is not None:
            parts.append("pipeline")
        if output_data is not None:
            parts.append("output")
        self.status_label.setText(f"Loaded {' + '.join(parts)} from {path}")
