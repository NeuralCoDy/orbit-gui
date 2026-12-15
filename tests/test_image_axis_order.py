"""Regression check for pyqtgraph's default image axis order ('col-major'): array axis 0
maps to the image item's local x-coordinate and axis 1 to y. orbit-gui never calls
pg.setConfigOptions(imageAxisOrder=...) itself, but other widgets can change the setting
(see orbitapp.widgets.image_coords, which handles both orders). Getting the mapping
backwards would misalign every click on an image.
"""

import numpy as np
import pyqtgraph as pg
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402


def test_default_image_axis_order_maps_array_axis0_to_x():
    QApplication.instance() or QApplication([])
    # Set explicitly because any earlier test that constructs a MovieSliderWidget (LoadTab,
    # MainWindow, ...) changes this global pyqtgraph setting for the rest of the process
    # (see orbitapp.widgets.image_coords's docstring). Without this line, the result
    # would depend on test order. "col-major" is pyqtgraph's default, so this still tests
    # the default behavior.
    pg.setConfigOptions(imageAxisOrder="col-major")
    image_item = pg.ImageItem()
    image_item.setImage(np.zeros((40, 60)))

    rect = image_item.boundingRect()

    assert rect.width() == 40  # array axis 0 (rows) -> local x
    assert rect.height() == 60  # array axis 1 (cols) -> local y
