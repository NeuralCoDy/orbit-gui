"""Shared base for a ranked-candidates results dialog (MethodComparisonDialog,
ParameterSweepDialog): a QTableWidget of a rank_candidates-shaped result
list (orbit.motion_selection or orbit.denoising_selection), letting the
user inspect and pick one row to hand back to the caller. Never applies
or commits anything itself -- same "candidate until the user acts on
it" principle as every StageTab. Subclasses differ in their window
title, header text, the one extra column (which method, or which
parameter combination), and which domain's own metric columns to show
-- everything about the table itself (layout, selection behavior, the
Use/Close buttons) is identical between them, so it lives here once.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)


class RankedCandidatesDialog(QDialog):
    def __init__(
        self, ranked: list[dict], title: str, header_text: str, extra_column: str,
        render_extra: Callable[[dict], str], metric_columns: tuple[str, ...],
        render_metrics: Callable[[dict], tuple[str, ...]], use_label: str, parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.selected_candidate: dict | None = None  # the full ranked row; ["params"] is its params dict
        self._ranked = ranked

        outer = QVBoxLayout(self)
        outer.addWidget(QLabel(header_text))

        columns = ("Rank", extra_column, *metric_columns)
        self.table = QTableWidget(len(ranked), len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for row, candidate in enumerate(ranked):
            values = (str(candidate["rank"]), render_extra(candidate), *render_metrics(candidate))
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(value))
        self.table.resizeColumnsToContents()
        self.table.selectRow(0)  # rank_candidates already sorted best-first
        outer.addWidget(self.table)

        buttons_row = QHBoxLayout()
        use_btn = QPushButton(use_label)
        use_btn.clicked.connect(self._use_selected)
        buttons_row.addWidget(use_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        buttons_row.addWidget(close_btn)
        outer.addLayout(buttons_row)

    def _use_selected(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            return
        self.selected_candidate = self._ranked[row]
        self.accept()
