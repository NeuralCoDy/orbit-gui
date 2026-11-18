"""Results table for the motion-correction method-comparison stage
(MotionCorrectionTab's "Compare Methods" button) -- shows each method's
orbit.motion_selection.rank_candidates ranking so the user can pick a
winner, then hands its params dict back to the caller (which feeds it
straight to MotionCorrectionTab.restore_params) rather than applying
anything itself. Never auto-runs Apply/Commit -- same "candidate until
the user acts on it" principle as every StageTab.
"""

from __future__ import annotations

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

_COLUMNS = ("Rank", "Method", "Score", "mMD", "mCM gain", "SVD tightness", "ECC (info)")


class MethodComparisonDialog(QDialog):
    def __init__(self, ranked: list[dict], method_labels: dict[str, str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare Motion Correction Methods")
        self.selected_params: dict | None = None
        self._ranked = ranked

        outer = QVBoxLayout(self)
        outer.addWidget(QLabel(
            "Each method run once with its own default parameters on the current preview.\n"
            "Score combines mMD, mCM gain, and SVD spectrum tightening (equal weight, each\n"
            "normalized across these candidates); ECC is shown for information only."
        ))

        self.table = QTableWidget(len(ranked), len(_COLUMNS))
        self.table.setHorizontalHeaderLabels(_COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for row, candidate in enumerate(ranked):
            components = candidate["score_components"]
            values = (
                str(candidate["rank"]),
                method_labels.get(candidate["method_key"], candidate["method_key"]),
                f"{candidate['score']:.3f}",
                f"{candidate['mmd']:.3f}",
                f"{components['mcm_gain']:.3f}",
                f"{components['svd_tightness_ratio']:.3f}",
                f"{candidate['ecc']:.3f}",
            )
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(value))
        self.table.resizeColumnsToContents()
        self.table.selectRow(0)  # rank_candidates already sorted best-first
        outer.addWidget(self.table)

        buttons_row = QHBoxLayout()
        use_btn = QPushButton("Use This Method")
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
        self.selected_params = self._ranked[row]["params"]
        self.accept()
