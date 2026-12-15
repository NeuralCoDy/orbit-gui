"""Load tab: browse to a movie file or folder. A sidebar holds the load
controls, a busy indicator and a summary of the loaded movie. A large
embedded MovieSliderWidget (bundled with the roiapp distribution) shows the
movie once loaded, or a 3D VolumeView for volumetric data. Data projections
are in their own tab (projections_tab.py).

Loading runs in a background FunctionWorker because some formats (a folder
of many TIFFs, stacks that cannot be memory-mapped) take well over the
2 seconds after which the app shows a busy indicator, and the GUI must stay
responsive.
"""

from __future__ import annotations

import numpy as np
from movieslider.gui.movie_slider_widget import MovieSliderWidget
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .. import io as orbitapp_io
from ..format import format_movie_summary
from ..state import AppState
from ..volumetric_io import load_volumetric_tiff_folder
from ..widgets import BusyBar, VolumetricLoadDialog, VolumeView, confirm_recompute, show_movie_popout
from ..workers import FunctionWorker, run_worker

# (AppState field name, checkbox label). Field names must be valid Python
# identifiers (AppState.modality_modifiers reads them with getattr), so each
# toggle has an explicit label (e.g. "1P-Somatic" for somatic_1p).
_MODALITY_TOGGLES = (
    ("dendrites", "Dendrites"),
    ("axons", "Axons"),
    ("widefield", "Widefield"),
    ("volumetric", "Volumetric"),
    ("somatic_1p", "1P-Somatic"),
    ("somatic_2p", "2P-Somatic"),
)


class LoadTab(QWidget):
    data_loaded = Signal()
    modality_changed = Signal()

    def __init__(self, state: AppState, parent=None) -> None:
        super().__init__(parent)
        self.state = state
        self.worker: FunctionWorker | None = None
        self._pending_path: str | None = None
        self._movie_player: MovieSliderWidget | None = None

        sidebar = QWidget()
        sidebar_layout = QVBoxLayout(sidebar)
        self._browse_buttons: list[QPushButton] = []
        for label, slot in (
            ("Browse File...", self._browse_file),
            ("Browse Folder (TIFF sequence)...", self._browse_folder),
            ("Load Default Dataset", self._load_default_dataset),
        ):
            btn = QPushButton(label)
            btn.clicked.connect(slot)
            sidebar_layout.addWidget(btn)
            self._browse_buttons.append(btn)

        self.mmap_check = QCheckBox("Memory mapping (for very large files)")
        self.mmap_check.setToolTip(
            "Keeps the movie disk-backed (numpy.memmap) instead of reading it fully into RAM -- "
            "for files too large to comfortably fit in memory. Only single-file .tif/.tiff and "
            ".npy support this; other formats fall back to a normal full load with a warning. "
            "The viewer only shows the first 5000 frames when this is on."
        )
        sidebar_layout.addWidget(self.mmap_check)

        # Data-modality toggles: describe the kind of dataset being analyzed.
        # They label the header's "Current pipeline:" caption and the report
        # (see AppState.modality_modifiers). The somatic, dendrite, axon and
        # widefield toggles also drive Source Extraction's method-mismatch
        # warning. Volumetric switches folder loading to the volumetric path
        # and the stage tabs to their volumetric algorithms.
        self._modality_checks: dict[str, QCheckBox] = {}
        for name, label in _MODALITY_TOGGLES:
            check = QCheckBox(label)
            check.toggled.connect(self._on_modality_toggled)
            sidebar_layout.addWidget(check)
            self._modality_checks[name] = check

        self.view_movie_btn = QPushButton("View Movie")
        self.view_movie_btn.setEnabled(False)
        self.view_movie_btn.clicked.connect(self._on_view_movie_clicked)
        sidebar_layout.addWidget(self.view_movie_btn)

        self.busy_bar = BusyBar()
        sidebar_layout.addWidget(self.busy_bar)

        self.info_label = QLabel("No data loaded.")
        self.info_label.setWordWrap(True)
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        sidebar_layout.addWidget(self.info_label)
        sidebar_layout.addStretch()

        self.movie_view = MovieSliderWidget()
        self.volume_view = VolumeView()  # shown instead of movie_view for volumetric data
        self._view_stack = QStackedWidget()
        self._view_stack.addWidget(self.movie_view)
        self._view_stack.addWidget(self.volume_view)

        splitter = QSplitter()
        splitter.addWidget(sidebar)
        splitter.addWidget(self._view_stack)
        splitter.setSizes([260, 840])

        layout = QHBoxLayout(self)
        layout.addWidget(splitter)

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select movie file", "", "Movies (*.tif *.tiff *.npy *.h5 *.hdf5 *.mat);;All files (*)"
        )
        if path:
            self._load(path)

    def _browse_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select folder of TIFF frames")
        if not path:
            return
        if self.state.volumetric:
            self._load_volumetric_folder(path)
        else:
            self._load(path)

    def _load(self, path: str) -> None:
        self._begin_load(path, f"Loading {path}...", orbitapp_io.load_movie, path)

    def _load_default_dataset(self) -> None:
        path = str(orbitapp_io.DEFAULT_DATASET_PATH)
        self._begin_load(path, "Loading default dataset (downloading if needed)...", orbitapp_io.load_default_dataset)

    def _begin_load(self, path: str, message: str, fn, *args) -> None:
        """Shared by every "load a movie" action. If this exact path is
        already the active dataset, asks for confirmation first, since
        loading it again would only reproduce the loaded data."""
        if self.state.data_path == path and not confirm_recompute(self, f"'{path}' is already loaded."):
            return
        self._pending_path = path
        self._start_load(message, fn, *args, mmap=self.mmap_check.isChecked())

    def _start_load(self, message: str, fn, *args, **kwargs) -> None:
        for btn in self._browse_buttons:
            btn.setEnabled(False)
        self.worker = run_worker(
            self.busy_bar, message, fn, *args, on_success=self._on_loaded, on_failure=self._on_failed, **kwargs
        )

    def _on_loaded(self, movie: np.ndarray) -> None:
        path = self._pending_path
        self.state.load(path, movie)
        self.info_label.setText(format_movie_summary(path, movie))

        # show_movie() computes a full pixel histogram for its contrast
        # controls, which takes seconds on a large movie. It must run here on
        # the GUI thread (Qt widgets are not safe to touch from other
        # threads), so the busy bar says what is happening instead of the
        # GUI freezing silently. preview_slice caps a memmap movie to its
        # first 5000 frames, so show_movie's full-array scans do not read the
        # whole movie from disk.
        self.busy_bar.set_message(f"Rendering movie viewer for {path}...")
        QApplication.processEvents()
        self._view_stack.setCurrentWidget(self.movie_view)
        self.movie_view.show_movie(orbitapp_io.preview_slice(movie))

        self.busy_bar.stop(f"Loaded {path}.")
        for btn in self._browse_buttons:
            btn.setEnabled(True)
        self.view_movie_btn.setEnabled(True)

        self.data_loaded.emit()

    def _on_view_movie_clicked(self) -> None:
        movie = self.state.active_data()
        if movie is None:
            return
        self._movie_player = show_movie_popout(
            self._movie_player, orbitapp_io.preview_slice(movie), "Movie Player - Loaded Movie"
        )

    def _on_modality_toggled(self, _checked: bool) -> None:
        for name, check in self._modality_checks.items():
            setattr(self.state, name, check.isChecked())
        self.modality_changed.emit()

    def _load_volumetric_folder(self, path: str) -> None:
        """Load path for a volumetric TIFF folder, separate from
        _load/_begin_load/_on_loaded. Those assume an (H, W, T) movie
        throughout, and format_movie_summary, preview_slice and
        MovieSliderWidget.show_movie would fail or misbehave on a
        (T, L, W, D) array. Only used when self.state.volumetric is on (see
        _browse_folder)."""
        dialog = VolumetricLoadDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        mode, depth = dialog.mode(), dialog.depth()

        if self.state.data_path == path and not confirm_recompute(self, f"'{path}' is already loaded."):
            return
        self._pending_path = path
        for btn in self._browse_buttons:
            btn.setEnabled(False)
        self.worker = run_worker(
            self.busy_bar, f"Loading volumetric data from {path}...",
            load_volumetric_tiff_folder, path, mode, depth,
            on_success=self._on_volumetric_loaded, on_failure=self._on_failed, on_progress=True,
        )

    def _on_volumetric_loaded(self, movie: np.ndarray) -> None:
        path = self._pending_path
        self.state.load(path, movie)
        n_frames, length, width, depth = movie.shape
        self.info_label.setText(
            f"Loaded volumetric: {path}\n"
            f"Volume size {length} x {width} x {depth} for {n_frames} time-steps\n"
            "Showing the time-mean volume in 3D -- drag to rotate."
        )
        self.busy_bar.set_message("Rendering 3D volume view...")
        QApplication.processEvents()
        self._view_stack.setCurrentWidget(self.volume_view)
        self.volume_view.set_volume(movie)

        self.busy_bar.stop(f"Loaded {path}.")
        for btn in self._browse_buttons:
            btn.setEnabled(True)
        self.view_movie_btn.setEnabled(False)  # the 2D movie popout cannot show a volume
        self.data_loaded.emit()

    def _on_failed(self, message: str) -> None:
        self.busy_bar.stop("Load failed.")
        for btn in self._browse_buttons:
            btn.setEnabled(True)
        QMessageBox.critical(self, "Load failed", message)
