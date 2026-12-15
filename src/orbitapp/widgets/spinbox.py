"""Shared QSpinBox/QDoubleSpinBox construction, so stage tabs do not repeat the same
range/step/value setup for every numeric field.
"""

from __future__ import annotations

from PySide6.QtWidgets import QAbstractSpinBox, QDoubleSpinBox, QSpinBox


def make_spinbox(
    minimum: float, maximum: float, value: float, step: float | None = None, decimal: bool = False,
    decimals: int | None = None,
) -> QAbstractSpinBox:
    """A QSpinBox (or QDoubleSpinBox if ``decimal``) with the given range, optional step
    and initial value. ``decimals`` (only used with ``decimal=True``) overrides Qt's default
    of 2 decimal places, which is needed for small values such as a convergence tolerance
    near 1e-4."""
    box = QDoubleSpinBox() if decimal else QSpinBox()
    box.setRange(minimum, maximum)
    if step is not None:
        box.setSingleStep(step)
    if decimals is not None:
        box.setDecimals(decimals)
    box.setValue(value)
    return box
