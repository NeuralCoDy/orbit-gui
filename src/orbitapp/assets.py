"""Logo loading for the splash screen and the header, so both resolve the
packaged img/ directory the same way.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter, QPixmap

# Packaged next to this module (src/orbitapp/img/). A path outside src/ is
# missing from a regular `pip install orbit-gui` (it exists only in an
# editable checkout), so the logo would not appear.
LOGO_PATH = Path(__file__).resolve().parent / "img" / "orbitlogoclean.png"


def load_logo(height_px: int) -> QPixmap:
    """The logo (transparent background, as in the source PNG) scaled to
    ``height_px`` tall. Used as-is in the header, which sits on the dark
    theme's black background. The splash screen uses load_logo_on_black."""
    return QPixmap(str(LOGO_PATH)).scaledToHeight(height_px, Qt.TransformationMode.SmoothTransformation)


def load_logo_on_black(height_px: int) -> QPixmap:
    """The logo drawn on an opaque black background of the same size, for
    the splash screen. Otherwise the splash widget's background would show
    through the logo's transparent areas."""
    logo = load_logo(height_px)
    canvas = QPixmap(logo.size())
    canvas.fill(Qt.GlobalColor.black)
    painter = QPainter(canvas)
    painter.drawPixmap(0, 0, logo)
    painter.end()
    return canvas
