"""Global GUI options, opened from the header bar's gear button. These are display
preferences that apply to the whole app, so they live here and not in a stage's
Parameters dialog. Current options are text size and text/line color. Add new
app-wide settings to this dialog instead of giving each its own button.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout

from ..theme import ACCENT_COLORS

_MIN_PERCENT = 100  # slider's low end: the default text size
_MAX_PERCENT = 200  # slider's high end: twice the default text size

_COLORS_BY_KEY = {key: hex_color for key, _label, hex_color in ACCENT_COLORS}


class OptionsDialog(QDialog):
    font_scale_changed = Signal(float)  # e.g. 1.35 for 135% of the base size
    accent_color_changed = Signal(str)  # a hex color from theme.ACCENT_COLORS

    def __init__(self, parent=None, current_scale: float = 1.0, current_color: str | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Options")
        self.setMinimumWidth(360)  # the default width left the slider too short to use

        layout = QVBoxLayout(self)

        font_row = QHBoxLayout()
        font_row.addWidget(QLabel("Text size:"))
        self.font_size_slider = QSlider(Qt.Orientation.Horizontal)
        self.font_size_slider.setRange(_MIN_PERCENT, _MAX_PERCENT)
        self.font_size_slider.setValue(round(current_scale * 100))
        self.font_size_slider.setMinimumWidth(220)
        self.font_size_slider.valueChanged.connect(self._on_slider_changed)
        font_row.addWidget(self.font_size_slider)
        self.font_size_value_label = QLabel(f"{self.font_size_slider.value()}%")
        font_row.addWidget(self.font_size_value_label)
        layout.addLayout(font_row)

        layout.addWidget(QLabel("Text/line color:"))
        # One checkbox per color, drawn in its own color (not the current accent) so each
        # option is recognizable at a glance. Checking one unchecks the others (see
        # _on_color_toggled). The user asked for checkboxes, not radio buttons.
        self._color_checks: dict[str, QCheckBox] = {}
        for key, label, hex_color in ACCENT_COLORS:
            check = QCheckBox(label)
            check.setStyleSheet(f"QCheckBox {{ color: {hex_color}; font-weight: bold; }}")
            check.setChecked(hex_color == current_color)
            check.toggled.connect(lambda checked, key=key: self._on_color_toggled(key, checked))
            layout.addWidget(check)
            self._color_checks[key] = check
        if not any(check.isChecked() for check in self._color_checks.values()):
            # current_color matched no entry (or was not given). Default to the first (T-GECO1 blue).
            first_key = ACCENT_COLORS[0][0]
            self._color_checks[first_key].setChecked(True)

        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.accept)
        layout.addWidget(self.close_btn)

    def _on_slider_changed(self, value: int) -> None:
        self.font_size_value_label.setText(f"{value}%")
        self.font_scale_changed.emit(value / 100.0)

    def _on_color_toggled(self, key: str, checked: bool) -> None:
        if not checked:
            # Checkboxes have no built-in single-select, so enforce "exactly one checked" by
            # hand. If this was the last checked box, check it again.
            if not any(check.isChecked() for check in self._color_checks.values()):
                self._color_checks[key].blockSignals(True)
                self._color_checks[key].setChecked(True)
                self._color_checks[key].blockSignals(False)
            return

        for other_key, check in self._color_checks.items():
            if other_key != key:
                check.blockSignals(True)
                check.setChecked(False)
                check.blockSignals(False)
        self.accent_color_changed.emit(_COLORS_BY_KEY[key])
