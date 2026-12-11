import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from orbitapp.widgets.method_comparison_dialog import (  # noqa: E402
    MOTION_METRIC_COLUMNS,
    MethodComparisonDialog,
    motion_metric_values,
)
from orbitapp.widgets.parameter_sweep_dialog import ParameterSweepDialog  # noqa: E402
from orbitapp.widgets.ranked_candidates_dialog import RankedCandidatesDialog  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def qapp():
    return QApplication.instance() or QApplication([])


_MOTION_CANDIDATE = dict(
    rank=1, score=0.8, mmd=1.0, ecc=0.5, method_key="rigid", params={"max_shift": 15.0},
    score_components={"mcm_gain": 0.2, "svd_tightness_ratio": 1.5},
)


def test_ranked_candidates_dialog_uses_the_given_metric_columns_and_renderer():
    columns = ("Good",)
    dialog = RankedCandidatesDialog(
        [{"rank": 1, "good": 1.0}], title="t", header_text="h", extra_column="Extra",
        render_extra=lambda c: "x", metric_columns=columns, render_metrics=lambda c: (f"{c['good']:.1f}",),
        use_label="Use", parent=None,
    )
    assert dialog.table.columnCount() == len(("Rank", "Extra", *columns))
    assert dialog.table.item(0, 2).text() == "1.0"


def test_method_comparison_dialog_renders_motion_metric_columns():
    dialog = MethodComparisonDialog([_MOTION_CANDIDATE], {"rigid": "Rigid"})
    assert dialog.table.columnCount() == len(("Rank", "Method", *MOTION_METRIC_COLUMNS))
    assert dialog.table.item(0, 1).text() == "Rigid"


def test_parameter_sweep_dialog_defaults_to_motion_metrics():
    # Regression check: motion_correction_tab.py's own call site doesn't
    # pass metric_columns/render_metrics -- the default must still match
    # what MethodComparisonDialog shows.
    dialog = ParameterSweepDialog([_MOTION_CANDIDATE], "Rigid")
    assert dialog.table.columnCount() == len(("Rank", "Parameters", *MOTION_METRIC_COLUMNS))
    assert dialog.table.item(0, 2).text() == f"{motion_metric_values(_MOTION_CANDIDATE)[0]}"


def test_parameter_sweep_dialog_accepts_a_different_domains_metric_columns():
    candidate = dict(
        rank=1, score=0.7, residual_energy_fraction=0.1, params={"spatial_sigma": 2.0},
        score_components={"corr_gain": 0.1, "ljung_box_pass_rate": 0.95},
    )
    columns = ("Score", "Corr gain")
    dialog = ParameterSweepDialog(
        [candidate], "Gaussian",
        metric_columns=columns, render_metrics=lambda c: (f"{c['score']:.2f}", f"{c['score_components']['corr_gain']:.2f}"),
        score_description="custom description",
    )
    assert dialog.table.columnCount() == len(("Rank", "Parameters", *columns))
    assert dialog.table.item(0, 3).text() == "0.10"
