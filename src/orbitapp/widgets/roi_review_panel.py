"""Shared ROI (region of interest) review panel for Source Extraction. It follows
roiapp's workflow of clicking to preview a new ROI and then reviewing the collection.

The field-of-view (FOV) view on the left has two roles. Clicking it grows a preview of a
new ROI, which is not yet added to the collection. Selecting an existing ROI (in the
"Current ROIs" view in the middle or in the table on the right) makes the FOV view
highlight only that ROI's mask and the ring of pixels used for its neuropil trace, so its
shape is easy to inspect however many ROIs there are.

The table lists the collection plus the current preview (shown as "ROI -1" until it is
added), with per-row and bulk accept, reject and delete. Below it are two plots for the
selected row that share the frame axis: Trace minus Neuropil on top, and the raw Trace,
Neuropil and Spikes below. Selecting the preview row plots it like any added ROI. Every
extraction method feeds this same panel. See SourceExtractionTab's module docstring for
how each method's results reach the collection.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from orbit.neuropil import neuropil_ring_mask

from ..state import ROI
from ..theme import add_legend
from .image_coords import scene_pos_to_pixel
from .roi_overlay import render_roi_overlay

_COLUMNS = ("ID", "Method", "Status", "Area (px)")
# Fixed colors for the FOV view's highlight, the same whichever ROI is selected: green
# for the unadded preview ("ROI -1", matching roiapp's in-progress mask color) and cyan
# for an added candidate.
_PREVIEW_RGBA = (0, 255, 0, 160)
_SELECTED_ROI_RGBA = (0, 255, 255, 220)
_NEUROPIL_RGBA = (255, 140, 0, 170)  # orange for both


def _project_mask_2d(mask: np.ndarray) -> np.ndarray:
    """2D projection of a boolean mask: True where any voxel along the trailing axes is
    True (e.g. collapsing the depth axis of a volumetric ROI's (L, W, D) mask). A 2D mask
    is returned unchanged. Used only to build display images. The ROI keeps its full
    (possibly 3D) mask."""
    return mask if mask.ndim == 2 else mask.any(axis=tuple(range(2, mask.ndim)))


def _for_display(roi: ROI) -> ROI:
    """Temporary copy of ``roi`` with a 2D mask, built fresh on every render. self._rois
    itself must not be replaced, because it is the same list (and objects) that
    SourceExtractionTab._candidates holds, and accept/reject/delete rely on that."""
    return roi if roi.mask.ndim == 2 else replace(roi, mask=_project_mask_2d(roi.mask))


class ROIReviewPanel(QWidget):
    roi_status_changed = Signal(int, str)  # roi_id, new_status
    roi_selected = Signal(int)  # roi_id
    roi_deleted = Signal(int)  # roi_id
    pixel_clicked = Signal(int, int)  # row, col of any click on the FOV (left) view

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._rois: list[ROI] = []
        self._preview_roi: ROI | None = None
        self._selected_roi_id: int | None = None

        layout = QHBoxLayout(self)

        images_row = QHBoxLayout()

        fov_col = QVBoxLayout()
        fov_col.addWidget(QLabel("Field of view -- click to seed a new ROI, or select one to inspect it here"))
        self.fov_view = pg.ImageView()
        self._highlight_item = pg.ImageItem()
        self.fov_view.getView().addItem(self._highlight_item)
        self.fov_view.getView().scene().sigMouseClicked.connect(self._on_fov_clicked)
        fov_col.addWidget(self.fov_view)
        images_row.addLayout(fov_col)

        collection_col = QVBoxLayout()
        collection_col.addWidget(QLabel("Current ROIs (click one to select it)"))
        self.collection_view = pg.ImageView()
        self._overlay_item = pg.ImageItem()
        self.collection_view.getView().addItem(self._overlay_item)
        self.collection_view.getView().scene().sigMouseClicked.connect(self._on_collection_clicked)
        collection_col.addWidget(self.collection_view)
        images_row.addLayout(collection_col)

        layout.addLayout(images_row, stretch=3)

        table_col = QVBoxLayout()
        self.table = QTableWidget(0, len(_COLUMNS))
        self.table.setHorizontalHeaderLabels(_COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        table_col.addWidget(self.table)

        bulk_row = QHBoxLayout()
        accept_remainder_btn = QPushButton("Accept Remainder")
        accept_remainder_btn.setToolTip("Accepts every still-pending candidate -- already accepted/rejected ones are left as they are.")
        accept_remainder_btn.clicked.connect(lambda: self._set_pending_status("accepted"))
        reject_remainder_btn = QPushButton("Reject Remainder")
        reject_remainder_btn.setToolTip("Rejects every still-pending candidate -- already accepted/rejected ones are left as they are.")
        reject_remainder_btn.clicked.connect(lambda: self._set_pending_status("rejected"))
        delete_rejected_btn = QPushButton("Delete All Rejected")
        delete_rejected_btn.clicked.connect(self._delete_all_rejected)
        bulk_row.addWidget(accept_remainder_btn)
        bulk_row.addWidget(reject_remainder_btn)
        bulk_row.addWidget(delete_rejected_btn)
        table_col.addLayout(bulk_row)

        per_row = QHBoxLayout()
        self.accept_btn = QPushButton("Accept Selected")
        self.accept_btn.clicked.connect(lambda: self._set_selected_status("accepted"))
        self.reject_btn = QPushButton("Reject Selected")
        self.reject_btn.clicked.connect(lambda: self._set_selected_status("rejected"))
        self.delete_btn = QPushButton("Delete Selected")
        self.delete_btn.clicked.connect(self._delete_selected)
        per_row.addWidget(self.accept_btn)
        per_row.addWidget(self.reject_btn)
        per_row.addWidget(self.delete_btn)
        table_col.addLayout(per_row)

        self.diff_plot = pg.PlotWidget()
        self.diff_plot.setTitle("Trace - Neuropil")
        self.diff_plot.setLabel("left", "intensity")
        table_col.addWidget(self.diff_plot, stretch=1)

        self.trace_plot = pg.PlotWidget()
        add_legend(self.trace_plot)
        self.trace_plot.setLabel("bottom", "frame")
        self.trace_plot.setLabel("left", "intensity")
        table_col.addWidget(self.trace_plot, stretch=1)

        # Link the two plots' x-axes (frame) so panning or zooming one moves the other, and
        # the difference trace stays aligned with the raw trace and neuropil.
        self.diff_plot.setXLink(self.trace_plot)

        layout.addLayout(table_col, stretch=1)

    def set_base_image(self, image: np.ndarray) -> None:
        self.fov_view.setImage(image)
        self.collection_view.setImage(image)

    def set_preview_roi(self, roi: ROI | None) -> None:
        """Sets the not-yet-added preview, listed in the table as "ROI -1" and highlighted in
        the FOV view right away. set_candidates instead sets the added collection shown in
        the Current ROIs overlay."""
        self._preview_roi = roi
        self._refresh_table()
        if roi is not None:
            # A new preview reuses the already-selected last row. Clear the selection first,
            # or selectionChanged never fires and the plots keep the previous preview's trace.
            self.table.clearSelection()
            self.table.selectRow(len(self._rois))  # preview is always the last row
        self._refresh_selected_view(roi)

    def set_candidates(self, rois: list[ROI]) -> None:
        self._rois = rois
        self._refresh_table()
        self._refresh_overlay()
        self._refresh_selected_view(self._resolve_selected())

    def _all_rows(self) -> list[ROI]:
        return self._rois + ([self._preview_roi] if self._preview_roi is not None else [])

    def _resolve_selected(self) -> ROI | None:
        """The highlighted ROI, looked up again by id. Used after the collection changes
        (add, delete, recompute) so a still-selected ROI's neuropil ring is redrawn and a
        deleted ROI's highlight is cleared."""
        if self._selected_roi_id is None:
            return None
        return next((roi for roi in self._all_rows() if roi.id == self._selected_roi_id), None)

    def _refresh_table(self) -> None:
        rows = self._all_rows()
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for row, roi in enumerate(rows):
            self.table.setItem(row, 0, QTableWidgetItem(str(roi.id)))
            self.table.setItem(row, 1, QTableWidgetItem(roi.source_method))
            self.table.setItem(row, 2, QTableWidgetItem(roi.status))
            self.table.setItem(row, 3, QTableWidgetItem(str(int(roi.mask.sum()))))
        self.table.blockSignals(False)

    def _refresh_overlay(self) -> None:
        if not self._rois:
            self._overlay_item.clear()
            return
        display_rois = [_for_display(roi) for roi in self._rois]
        overlay = render_roi_overlay(display_rois, display_rois[0].mask.shape)
        if overlay is None:
            self._overlay_item.clear()
        else:
            self._overlay_item.setImage(overlay)

    def _selected_roi_overlay(self, roi: ROI) -> np.ndarray:
        """RGBA image for the FOV view's highlight: ``roi``'s mask drawn over the ring of
        pixels used for its neuropil trace. As in orbit.neuropil.compute_neuropil_traces,
        the ring excludes every other ROI's pixels."""
        others = [_project_mask_2d(r.mask) for r in self._rois if r.id != roi.id]
        exclusion = np.logical_or.reduce(others) if others else None
        display_roi = _for_display(roi)
        ring = neuropil_ring_mask(display_roi.mask, exclusion_mask=exclusion)

        rgba = np.zeros((*display_roi.mask.shape, 4), dtype=np.uint8)
        rgba[ring] = _NEUROPIL_RGBA
        rgba[display_roi.mask] = _PREVIEW_RGBA if display_roi.status == "preview" else _SELECTED_ROI_RGBA
        return rgba

    def _refresh_selected_view(self, roi: ROI | None) -> None:
        self._selected_roi_id = roi.id if roi is not None else None
        if roi is None or not roi.mask.any():
            self._highlight_item.clear()
            return
        self._highlight_item.setImage(self._selected_roi_overlay(roi))

    def _click_pixel(self, view: pg.ImageView, event) -> tuple[int, int]:
        return scene_pos_to_pixel(view.getImageItem(), view.getView(), event.scenePos())

    def _on_fov_clicked(self, event) -> None:
        row, col = self._click_pixel(self.fov_view, event)
        self.pixel_clicked.emit(row, col)

    def _on_collection_clicked(self, event) -> None:
        row, col = self._click_pixel(self.collection_view, event)
        idx = self._find_roi_at_pixel(row, col)
        if idx is not None:
            self.table.selectRow(idx)

    def _find_roi_at_pixel(self, row: int, col: int) -> int | None:
        for i, roi in enumerate(self._rois):
            mask = _project_mask_2d(roi.mask)
            h, w = mask.shape
            if 0 <= row < h and 0 <= col < w and mask[row, col]:
                return i
        return None

    def _selected_ids(self) -> list[int]:
        """IDs of the selected added candidates. The preview row is excluded because
        Accept/Reject/Delete do not apply to an ROI that is not yet added."""
        rows = {index.row() for index in self.table.selectedIndexes()}
        return [self._rois[row].id for row in rows if row < len(self._rois)]

    def _find(self, roi_id: int) -> ROI | None:
        return next((roi for roi in self._rois if roi.id == roi_id), None)

    def _set_status(self, roi_id: int, status: str) -> None:
        """Sets one ROI's status and emits roi_status_changed, without refreshing the table
        or overlay. Callers refresh once after setting all statuses (see _apply_status).
        _refresh_overlay recomposites every ROI's mask, so refreshing per ROI would take
        time quadratic in the number of ROIs."""
        roi = self._find(roi_id)
        if roi is None:
            return
        roi.status = status
        self.roi_status_changed.emit(roi_id, status)

    def _apply_status(self, roi_ids: list[int], status: str) -> None:
        for roi_id in roi_ids:
            self._set_status(roi_id, status)
        self._refresh_table()
        self._refresh_overlay()

    def _set_selected_status(self, status: str) -> None:
        self._apply_status(self._selected_ids(), status)

    def _set_pending_status(self, status: str) -> None:
        """Accept/Reject Remainder: changes only "pending" candidates. Already accepted or
        rejected ROIs keep their status, so hand-reviewed ROIs are not undone."""
        self._apply_status([roi.id for roi in self._rois if roi.status == "pending"], status)

    def _delete_ids(self, ids: list[int]) -> None:
        """Removes the given ROI ids from the collection (Delete Selected and Delete All
        Rejected). Edits self._rois in place. It is the same list object as
        SourceExtractionTab._candidates, so both stay in sync without calling
        set_candidates."""
        if not ids:
            return
        self._rois[:] = [roi for roi in self._rois if roi.id not in ids]
        for roi_id in ids:
            self.roi_deleted.emit(roi_id)
        self._refresh_table()
        self._refresh_overlay()
        self.trace_plot.clear()
        self.diff_plot.clear()
        self._refresh_selected_view(self._resolve_selected())

    def _delete_selected(self) -> None:
        """Removes the selected ROIs from the collection. Reject, by contrast, only sets the
        status and keeps them for reconsideration."""
        self._delete_ids(self._selected_ids())

    def _delete_all_rejected(self) -> None:
        self._delete_ids([roi.id for roi in self._rois if roi.status == "rejected"])

    def _on_selection_changed(self) -> None:
        """Uses the raw row index (not _selected_ids, which excludes the preview row) so
        selecting "ROI -1" also plots its trace."""
        selected_rows = {index.row() for index in self.table.selectedIndexes()}
        if not selected_rows:
            return
        row = next(iter(selected_rows))
        all_rows = self._all_rows()
        if row >= len(all_rows):
            return
        roi = all_rows[row]
        self.roi_selected.emit(roi.id)
        self.trace_plot.clear()
        self.trace_plot.plot(roi.trace, pen="c", name="Trace")
        self.diff_plot.clear()
        if roi.neuropil_trace is not None:
            self.trace_plot.plot(roi.neuropil_trace, pen="y", name="Neuropil")
            diff = roi.trace - roi.neuropil_trace
            self.diff_plot.plot(diff, pen="g")
            # setXLink keeps the plots aligned on later pan/zoom, but its first auto-range
            # can lag one redraw behind. Set the range here so the diff plot is right at once.
            self.diff_plot.setXRange(0, len(diff) - 1, padding=0)
        if roi.spike_trace is not None:
            self.trace_plot.plot(roi.spike_trace, pen="m", name="Spikes")
        self._refresh_selected_view(roi)
