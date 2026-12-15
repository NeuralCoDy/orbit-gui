"""Shared "this was already done, redo it anyway?" confirmation. Used wherever a tab
detects that it is about to repeat identical work (e.g. StageTab._apply,
LoadTab._begin_load and SourceExtractionTab).
"""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox, QWidget


def confirm_recompute(parent: QWidget, message: str) -> bool:
    """Yes/No dialog that defaults to No. The caller's check exists to skip repeated work,
    so redoing it should take a deliberate click. Returns True if the user chose Yes."""
    return (
        QMessageBox.question(
            parent, "Already done", f"{message} Recompute anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        == QMessageBox.StandardButton.Yes
    )
