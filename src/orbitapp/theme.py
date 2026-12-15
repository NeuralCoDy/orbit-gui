"""Dark theme: black background with text and UI borders in the accent color
(light blue by default). Applied with QApplication.setStyleSheet and with
pyqtgraph's config options. pyqtgraph draws its own canvas and ignores Qt
stylesheets, so its colors must be set separately, before any pyqtgraph
widget is built.
"""

from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QWidget

BACKGROUND = "#000000"
PANEL_BACKGROUND = "#0d0d0d"
ACCENT = "#61afef"  # current accent color, changed at runtime by set_accent_color; default "T-GECO1 blue"
WARNING = "#e5a94e"  # amber, for inline warnings (e.g. a method poorly suited to the data modality)


def _muted_color(color: str) -> str:
    """Same hue as ``color`` with HSV saturation times 0.8 and value times
    0.47, for grayed-out disabled UI (see DISABLED). Deriving it from ACCENT
    keeps the disabled color in the same hue as the chosen accent. The
    factors reproduce the theme's original hand-picked pair (ACCENT
    "#61afef" gives #3b5870, close to the original "#3a5a70")."""
    qcolor = QColor(color)
    hue, saturation, value, alpha = qcolor.getHsvF()
    muted = QColor.fromHsvF(hue, max(0.0, min(1.0, saturation * 0.8)), max(0.0, min(1.0, value * 0.47)), alpha)
    return muted.name()


DISABLED = _muted_color(ACCENT)  # changed at runtime by set_accent_color

# (key, display label, hex). The Options panel's color picker
# (widgets/options_dialog.py) shows one checkbox with a color swatch per
# entry, in this order. "T-GECO1 blue" is the default ACCENT above.
ACCENT_COLORS = (
    ("t_geco1_blue", "T-GECO1 blue", "#61afef"),
    ("gfp_green", "GFP green", "#3ddc71"),
    ("rcamp_red", "RCaMP red", "#ff5c5c"),
    ("iglu_snfr_yellow", "iGluSnFR yellow", "#d9e75c"),
)


def _build_stylesheet() -> str:
    """The app stylesheet for the current ACCENT and DISABLED. Built on each
    call (by apply_dark_theme and set_accent_color) because ACCENT can
    change."""
    return f"""
QWidget {{
    background-color: {BACKGROUND};
    color: {ACCENT};
    selection-background-color: {ACCENT};
    selection-color: {BACKGROUND};
}}
QMainWindow, QTabWidget::pane {{
    background-color: {BACKGROUND};
    border: 1px solid {ACCENT};
}}
QStatusBar {{
    background-color: {PANEL_BACKGROUND};
    color: {ACCENT};
    border-top: 1px solid {ACCENT};
}}
QStatusBar::item {{
    border: none;
}}
QTabBar::tab {{
    background-color: {PANEL_BACKGROUND};
    color: {ACCENT};
    padding: 6px 12px;
    border: 1px solid {ACCENT};
}}
QTabBar::tab:selected {{
    background-color: {ACCENT};
    color: {BACKGROUND};
}}
QPushButton {{
    background-color: {PANEL_BACKGROUND};
    color: {ACCENT};
    border: 1px solid {ACCENT};
    padding: 4px 10px;
}}
QPushButton:hover:!disabled {{
    background-color: {ACCENT};
    color: {BACKGROUND};
}}
QPushButton:disabled {{
    color: {DISABLED};
    border-color: {DISABLED};
}}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {{
    background-color: {PANEL_BACKGROUND};
    color: {ACCENT};
    border: 1px solid {ACCENT};
}}
QLabel {{
    color: {ACCENT};
    background-color: transparent;
}}
QSplitter::handle {{
    background-color: {ACCENT};
}}
QScrollBar {{
    background-color: {PANEL_BACKGROUND};
}}
QMenu, QComboBox QAbstractItemView {{
    background-color: {PANEL_BACKGROUND};
    color: {ACCENT};
    selection-background-color: {ACCENT};
    selection-color: {BACKGROUND};
}}
QSlider::groove:horizontal {{
    height: 6px;
    background-color: {PANEL_BACKGROUND};
    border: 1px solid {ACCENT};
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background-color: {ACCENT};
    border: 1px solid {ACCENT};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    width: 14px;
    margin: -6px 0;
    background-color: {ACCENT};
    border: 1px solid {ACCENT};
    border-radius: 7px;
}}
QCheckBox {{
    spacing: 6px;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {ACCENT};
    border-radius: 2px;
    background-color: {PANEL_BACKGROUND};
}}
QCheckBox::indicator:checked {{
    background-color: {ACCENT};
}}
QCheckBox::indicator:disabled {{
    border-color: {DISABLED};
}}
"""


_base_font_point_size: int | None = None  # set once in apply_dark_theme; see set_font_size_scale


def add_legend(plot: pg.PlotWidget, **kwargs) -> pg.LegendItem:
    """plot.addLegend() with this theme's colors. pyqtgraph's default legend
    (a near-black, low-contrast box) is hard to see on the black background.
    Plots with more than one named line should call this instead of
    addLegend() (e.g. motion_correction_tab.py, detrending_tab.py,
    roi_review_panel.py). ACCENT is read at call time, so a legend added
    after set_accent_color uses the current color."""
    return plot.addLegend(
        labelTextColor=ACCENT, brush=pg.mkBrush(PANEL_BACKGROUND), pen=pg.mkPen(ACCENT), **kwargs
    )


def apply_dark_theme(app: QApplication) -> None:
    """Apply the dark theme app-wide. Call once, before any widgets
    (especially pyqtgraph ones) are built."""
    global _base_font_point_size
    _base_font_point_size = app.font().pointSize()
    if _base_font_point_size <= 0:
        _base_font_point_size = 10  # the platform reports a pixel size, not a point size, so use a default
    app.setStyleSheet(_build_stylesheet())
    pg.setConfigOption("background", BACKGROUND)
    pg.setConfigOption("foreground", ACCENT)


def _reachable_widgets(app: QApplication, widget_type: type) -> list:
    """Every widget of ``widget_type`` in a current top-level window or its
    children. app.allWidgets() instead returns every QWidget not yet
    garbage-collected, including ones with no window (e.g. a test's
    throwaway pg.PlotWidget()). In a long test run it returned tens of
    thousands of stale widgets, and walking them took seconds to minutes
    per call. topLevelWidgets() plus findChildren() only visits widgets
    that are actually in a window."""
    seen: set[int] = set()
    result = []
    for top in app.topLevelWidgets():
        candidates = list(top.findChildren(widget_type))
        if isinstance(top, widget_type):
            candidates.append(top)
        for widget in candidates:
            if id(widget) not in seen:
                seen.add(id(widget))
                result.append(widget)
    return result


def set_font_size_scale(app: QApplication, scale: float) -> None:
    """Set the app-wide font point size to ``scale`` times the base size
    recorded in apply_dark_theme. The scale is always relative to that base,
    not to the previous call, so moving the Options panel's text-size slider
    back and forth returns to the same sizes.

    QApplication.setFont() only sets the default font for new widgets. With
    the app's stylesheet active, existing widgets did not pick up the change
    (an existing QLabel kept its size while a new one used the new size), so
    the font is also set on every widget in a window.

    A few header elements (the title and pipeline-diagram arrows) use
    larger fonts of their own. HeaderBar._on_font_scale_changed calls this
    function and then updates those from the new base."""
    base = _base_font_point_size if _base_font_point_size is not None else 10
    font = app.font()
    font.setPointSize(max(1, round(base * scale)))
    app.setFont(font)
    for widget in _reachable_widgets(app, QWidget):
        widget.setFont(font)


def _restyle_axis(axis: pg.AxisItem, color: str) -> None:
    """Recolor both the axis line and ticks and the tick labels. AxisItem
    draws the labels with a separate text pen, so setPen alone leaves them
    in the color they had when the axis was built."""
    axis.setPen(color)
    axis.setTextPen(color)


def _restyle_label(label: pg.LabelItem, color: str) -> None:
    """Redraw a pyqtgraph LabelItem (a plot title or a legend entry) in
    ``color``. LabelItem writes its color into an HTML string when
    setText() is called. LegendItem.setLabelTextColor only updates the
    stored option (via LabelItem.setAttr) without redrawing, so calling
    setText() again with the new color is needed."""
    label.setText(label.text, color=color)


def set_accent_color(app: QApplication, color: str) -> None:
    """Change ACCENT (the app-wide text, border, plot-axis and legend color)
    and apply it to the open GUI. DISABLED (the grayed-out color of disabled
    buttons and checkboxes) is derived again from the new ACCENT.

    Two kinds of update are needed:
    - Qt stylesheet styling (buttons, tabs, checkboxes, labels, borders) is
      reapplied to existing widgets by calling app.setStyleSheet() again.
    - pyqtgraph ignores the stylesheet, and pg.setConfigOption("foreground")
      only affects objects created afterward. Existing plots' axes, titles
      and legends are therefore recolored directly, found with
      _reachable_widgets. Each pg.ImageView's histogram widget has its own
      AxisItem (the intensity-scale ticks), which is not inside a
      PlotWidget and is handled separately."""
    global ACCENT, DISABLED
    ACCENT = color
    DISABLED = _muted_color(color)
    app.setStyleSheet(_build_stylesheet())
    pg.setConfigOption("foreground", ACCENT)

    for widget in _reachable_widgets(app, pg.PlotWidget):
        plot_item = widget.getPlotItem()
        for axis_name in ("left", "bottom", "right", "top"):
            _restyle_axis(plot_item.getAxis(axis_name), ACCENT)
        if plot_item.titleLabel.text:
            _restyle_label(plot_item.titleLabel, ACCENT)
        legend = plot_item.legend
        if legend is not None:
            legend.setLabelTextColor(ACCENT)  # default for entries added later
            legend.setPen(pg.mkPen(ACCENT))
            legend.setBrush(pg.mkBrush(PANEL_BACKGROUND))
            for _sample, label in legend.items:
                _restyle_label(label, ACCENT)

    for widget in _reachable_widgets(app, pg.ImageView):
        _restyle_axis(widget.getHistogramWidget().item.axis, ACCENT)
