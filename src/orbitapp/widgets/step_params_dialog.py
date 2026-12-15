"""Read-only popup showing the recorded parameters of one committed pipeline step. Opened
by clicking that step's box in the header's pipeline diagram (see header_bar.py's
_StepBox and _PipelineDiagram).

This is separate from ParametersDialog (parameters_dialog.py), which holds editable
widgets for settings a stage tab has not run yet. This dialog only displays the values a
step was committed with.
"""

from __future__ import annotations

from PySide6.QtWidgets import QDialog, QFormLayout, QLabel, QPushButton, QVBoxLayout


def _format_value(value: object) -> str:
    """Plain-text rendering of one parameter value. Unlike report.py's _format_value, it does
    not escape LaTeX. Floats are shown with 4 significant digits instead of the full repr."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        return "(" + ", ".join(_format_value(v) for v in value) + ")"
    if isinstance(value, dict):
        return "; ".join(f"{k}={_format_value(v)}" for k, v in value.items())
    return str(value)


class StepParamsDialog(QDialog):
    def __init__(self, step_label: str, params: dict, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{step_label} parameters")
        self.setMinimumWidth(280)

        layout = QVBoxLayout(self)

        form = QFormLayout()
        if params:
            for key, value in params.items():
                form.addRow(f"{key}:", QLabel(_format_value(value)))
        else:
            no_params_label = QLabel("No parameters recorded for this step.")
            no_params_label.setWordWrap(True)
            form.addRow(no_params_label)
        layout.addLayout(form)

        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.accept)
        layout.addWidget(self.close_btn)
