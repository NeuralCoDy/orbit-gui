"""Conversion between a scene position and an array index for clicks on an image.

pyqtgraph's imageAxisOrder setting is global, and third-party widgets can change it as a
side effect of being constructed anywhere earlier in the process. For example, creating
movieslider's MovieSliderWidget (used by LoadTab, StagePanel and ImageSlideshow) switches
it from the default 'col-major' to 'row-major' for the whole application. Plain image
display is unaffected, because setImage and rendering both follow the current setting
consistently. Code that converts a click's scene position into an array (row, col), or
places a marker at a given array index, must instead ask the specific ImageItem which axis
order it was constructed with.
"""

from __future__ import annotations

import pyqtgraph as pg


def scene_pos_to_pixel(image_item: pg.ImageItem, view_box: pg.ViewBox, scene_pos) -> tuple[int, int]:
    """(row, col) array indices for a scene position (e.g. from a
    sigMouseClicked event's event.scenePos())."""
    view_pos = view_box.mapSceneToView(scene_pos)
    if image_item.axisOrder == "row-major":
        return int(round(view_pos.y())), int(round(view_pos.x()))
    return int(round(view_pos.x())), int(round(view_pos.y()))


def pixel_to_data_pos(image_item: pg.ImageItem, row: float, col: float) -> tuple[float, float]:
    """(x, y) view coordinates for array index (row, col). This is the inverse of
    scene_pos_to_pixel's axis assignment, used to place a marker on that exact pixel."""
    if image_item.axisOrder == "row-major":
        return col, row
    return row, col


def pixels_to_data_pos(image_item: pg.ImageItem, rows: list[float], cols: list[float]) -> tuple[list[float], list[float]]:
    """pixel_to_data_pos for several points at once. Returns (xs, ys) ready for
    ScatterPlotItem.setData(xs, ys)."""
    if image_item.axisOrder == "row-major":
        return list(cols), list(rows)
    return list(rows), list(cols)
