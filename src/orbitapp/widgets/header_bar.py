"""Header strip shown above the tabs, visible whichever tab is open (unlike pyGraFT's
per-tab status labels). It shows what is loaded and the committed processing pipeline as
a block diagram with one box per step joined by arrows, e.g.
"[Load] -> [Patch Warp] -> [Normalize]". The diagram's caption is "Current pipeline:", or
e.g. "Current pipeline (widefield):" when any of the Load tab's data-modality toggles are
on (see set_pipeline's ``modifiers``).

Layout has two columns. The left column holds all text (Generate Report button,
data-loaded status, title, pipeline caption and diagram) in two rows. The right column
holds the options (gear) button and the orbit logo side by side, both vertically centered.
The logo is as tall as the text column and the gear is half that. Both are resized on
every resize event (see _refresh_logo_pixmap) so they follow the text column's height.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .. import theme
from ..assets import LOGO_PATH, load_logo
from ..theme import set_accent_color, set_font_size_scale
from .options_dialog import OptionsDialog
from .step_params_dialog import StepParamsDialog


def _box_style() -> str:
    """Stylesheet for a pipeline box. A function rather than a module-level constant so it
    reads the current theme.ACCENT. ``from ..theme import ACCENT`` would bind the value at
    import time and miss later theme.set_accent_color() calls. Uses the same accent border
    and background as theme.py's other bordered widgets. It names the colors directly
    instead of using palette(...) roles, because the dark theme is a Qt stylesheet (QSS)
    and not a QPalette change, so palette(...) would give the unthemed system colors."""
    return (
        f"QLabel {{ border: 1px solid {theme.ACCENT}; border-radius: 4px; "
        f"padding: 2px 10px; background-color: {theme.BACKGROUND}; }}"
    )


class _StepBox(QLabel):
    """One pipeline-diagram box: a QLabel that can be clicked to show that step's recorded
    parameters (see _PipelineDiagram._show_params) from any tab."""

    clicked = Signal()

    def __init__(self, text: str, parent=None) -> None:
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class _PipelineDiagram(QWidget):
    """A horizontal row of boxes, one per committed pipeline step, joined by arrows. Every
    set_steps() call rebuilds the row from the full step list."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._row = QHBoxLayout(self)
        self._row.setContentsMargins(0, 0, 0, 0)
        self._boxes: list[QLabel] = []
        self._params_list: list[dict] = []

    def set_steps(self, steps: list[str], params_list: list[dict] | None = None) -> None:
        """``params_list``, if given, holds one params dict per entry of ``steps`` (same
        order). Clicking a box shows its dict in a StepParamsDialog. A missing or short list
        gives the remaining boxes an empty dict instead of raising an error. HeaderBar
        refreshes the diagram after a font or color change by passing back step_labels() and
        its saved _pipeline_params."""
        while self._row.count():
            item = self._row.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._boxes = []
        self._params_list = list(params_list) if params_list is not None else []

        for i, step in enumerate(steps):
            if i > 0:
                self._row.addWidget(self._make_arrow())
            box = _StepBox(step)
            box.setStyleSheet(_box_style())
            params = self._params_list[i] if i < len(self._params_list) else {}
            box.clicked.connect(lambda step=step, params=params: self._show_params(step, params))
            self._row.addWidget(box)
            self._boxes.append(box)
        self._row.addStretch()

    def _show_params(self, step_label: str, params: dict) -> None:
        StepParamsDialog(step_label, params, self).exec()

    @staticmethod
    def _make_arrow() -> QLabel:
        """Arrow in a larger, bold font so it stands out from the boxes on either side."""
        arrow = QLabel("→")
        font = arrow.font()
        font.setPointSize(font.pointSize() + 6)
        font.setBold(True)
        arrow.setFont(font)
        return arrow

    def step_labels(self) -> list[str]:
        """Text of each box, in order, so callers and tests need not inspect the layout."""
        return [box.text() for box in self._boxes]


class HeaderBar(QWidget):
    generate_report_clicked = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._font_scale = 1.0  # 1.0 is the app's base text size (see _on_font_scale_changed)
        self._accent_color = theme.ACCENT  # see _on_accent_color_changed
        self._pipeline_params: list[dict] = []  # last params_list given to set_pipeline(), reused on font/color refreshes

        # Two columns: all text on the left, gear and logo on the right. The outer layout
        # has no vertical margin (the text column has its own) so the logo can fill the
        # header's full height (see _refresh_logo_pixmap).
        outer = QHBoxLayout(self)
        outer.setContentsMargins(8, 0, 8, 0)
        outer.setSpacing(8)

        self._text_col = QVBoxLayout()
        text_col = self._text_col
        text_col.setContentsMargins(0, 4, 0, 4)
        text_col.setSpacing(2)
        outer.addLayout(text_col, 1)

        top_row = QHBoxLayout()

        # Report button above the data-loaded status, so "Generate Report..." sits in the
        # header's top-left corner.
        left_col = QVBoxLayout()
        left_col.setContentsMargins(0, 0, 0, 0)
        left_col.setSpacing(0)

        self.report_btn = QPushButton("Generate Report...")
        self.report_btn.setToolTip(
            "Writes a LaTeX report of the committed pipeline (steps, equations, parameters, "
            "validation metrics) and compiles it to PDF."
        )
        self.report_btn.clicked.connect(self.generate_report_clicked)
        left_col.addWidget(self.report_btn, 0, Qt.AlignmentFlag.AlignLeft)

        self.data_label = QLabel("No data loaded.")
        left_col.addWidget(self.data_label, 0, Qt.AlignmentFlag.AlignLeft)

        top_row.addLayout(left_col)
        top_row.addStretch()

        self.title_label = QLabel("ORBIT GUI")
        self._style_title_label()
        top_row.addWidget(self.title_label, 0, Qt.AlignmentFlag.AlignVCenter)
        text_col.addLayout(top_row)

        pipeline_row = QHBoxLayout()
        self.pipeline_caption_label = QLabel("Current pipeline:")
        pipeline_row.addWidget(self.pipeline_caption_label, 0, Qt.AlignmentFlag.AlignVCenter)
        self.pipeline_diagram = _PipelineDiagram()
        pipeline_row.addWidget(self.pipeline_diagram, 0, Qt.AlignmentFlag.AlignVCenter)
        pipeline_row.addStretch()
        text_col.addLayout(pipeline_row)

        # Gear button (half the logo's height), then the logo (the full row height). Both
        # are vertically centered and sized in _refresh_logo_pixmap.
        side_row = QHBoxLayout()
        side_row.setContentsMargins(0, 0, 0, 0)

        self.options_btn = QPushButton("⚙")  # gear icon
        self.options_btn.setToolTip("Options...")
        self.options_btn.clicked.connect(self._on_options_clicked)
        side_row.addWidget(self.options_btn, 0, Qt.AlignmentFlag.AlignVCenter)

        self.logo_label = QLabel()
        side_row.addWidget(self.logo_label, 0, Qt.AlignmentFlag.AlignVCenter)

        outer.addLayout(side_row)
        self._refresh_logo_pixmap()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_logo_pixmap()

    def _refresh_logo_pixmap(self) -> None:
        """Renders the logo at the text column's preferred height (keeping its aspect ratio,
        see assets.load_logo) and sets the gear button to half that height. Called on every
        resize.

        Uses ``self._text_col.sizeHint()`` and not ``self.height()``. The header's height
        depends partly on the logo, so sizing the logo from ``self.height()`` forms a
        feedback loop: each resize asks for a logo as tall as the previous, larger header,
        and the logo and header keep growing. The text column's sizeHint does not depend on
        the logo, so it stays stable."""
        if not LOGO_PATH.exists():
            return
        logo_height = max(self._text_col.sizeHint().height(), 1)
        self.logo_label.setPixmap(load_logo(logo_height))
        gear_size = max(logo_height // 2, 1)
        self.options_btn.setFixedSize(gear_size, gear_size)

    def _style_title_label(self) -> None:
        """Sets the title font to the app's current default font, bold and 2 points larger.
        Called at construction and whenever the text-size slider changes. The explicit
        setFont() call stops the label from following later QApplication.setFont() changes,
        so it has to be redone by hand."""
        app = QApplication.instance()
        base_font = app.font() if app is not None else self.title_label.font()
        title_font = QFont(base_font)
        title_font.setBold(True)
        title_font.setPointSize(title_font.pointSize() + 2)
        self.title_label.setFont(title_font)

    def _on_options_clicked(self) -> None:
        dialog = OptionsDialog(self, current_scale=self._font_scale, current_color=self._accent_color)
        dialog.font_scale_changed.connect(self._on_font_scale_changed)
        dialog.accent_color_changed.connect(self._on_accent_color_changed)
        dialog.exec()

    def _on_font_scale_changed(self, scale: float) -> None:
        self._font_scale = scale
        app = QApplication.instance()
        if app is None:
            return
        set_font_size_scale(app, scale)
        # The app-wide font change does not reach widgets with their own explicit font
        # (the title and the pipeline-diagram arrows), so refresh those by hand.
        self._style_title_label()
        self.pipeline_diagram.set_steps(self.pipeline_diagram.step_labels(), self._pipeline_params)
        # The text column changed height. Resize the logo and gear now instead of waiting for
        # the next resizeEvent.
        self._refresh_logo_pixmap()

    def _on_accent_color_changed(self, color: str) -> None:
        self._accent_color = color
        app = QApplication.instance()
        if app is None:
            return
        set_accent_color(app, color)
        # Each pipeline box copies _box_style() into its own stylesheet when built, so
        # rebuild the boxes to pick up the new color.
        self.pipeline_diagram.set_steps(self.pipeline_diagram.step_labels(), self._pipeline_params)

    def set_data_info(self, summary: str | None) -> None:
        self.data_label.setText(summary or "No data loaded.")

    def set_report_busy(self, busy: bool) -> None:
        """Disables and relabels the report button while a report is being generated. The
        header has no BusyBar, so the button serves as the busy indicator."""
        self.report_btn.setEnabled(not busy)
        self.report_btn.setText("Generating..." if busy else "Generate Report...")

    def set_pipeline(
        self, steps: list[str], modifiers: list[str] | None = None, params_list: list[dict] | None = None
    ) -> None:
        """``modifiers`` are the Load tab's active data-modality toggles (see
        AppState.modality_modifiers), shown in parentheses in the caption, e.g.
        "Current pipeline (widefield):". They only change the label. ``params_list``, if
        given, holds one params dict per entry of ``steps`` (same order, e.g.
        ``[step.params for step in state.steps]``). Clicking a step's box shows its dict.
        The list is saved in _pipeline_params so later font or color refreshes can reuse it."""
        suffix = f" ({', '.join(modifiers)})" if modifiers else ""
        self.pipeline_caption_label.setText(f"Current pipeline{suffix}:")
        self._pipeline_params = list(params_list) if params_list is not None else []
        self.pipeline_diagram.set_steps(steps, self._pipeline_params)
