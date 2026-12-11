"""Results table for a parameter-sweep stage (orbit.parameter_sweep.sweep_method) --
shows every distinct candidate the sweep ran (grid stage plus coordinate
stage), ranked by whichever domain's rank_candidates the sweep was given,
so the user can pick a winner. Hands its params dict (in the underlying
function's own kwarg names, not yet translated to the tab's widget-facing
ones -- each tab does its own translation, e.g.
motion_correction_tab._sweep_params_to_widget_params) back to the caller
rather than applying anything itself. The table/selection/button
mechanics live in RankedCandidatesDialog, shared with
MethodComparisonDialog.

``metric_columns``/``render_metrics``/``score_description`` default to
motion correction's own metrics (this dialog's original use); a
different domain -- e.g. DenoisingTab's own sweep -- passes its own
(see orbitapp.widgets.method_comparison_dialog.MOTION_METRIC_COLUMNS/
motion_metric_values for the shape expected).
"""

from __future__ import annotations

from typing import Callable

from .method_comparison_dialog import MOTION_METRIC_COLUMNS, motion_metric_values
from .ranked_candidates_dialog import RankedCandidatesDialog

_MOTION_SCORE_DESCRIPTION = (
    "Score combines mMD, mCM gain, and SVD spectrum tightening (equal weight, each\n"
    "normalized across these candidates); ECC is shown for information only."
)


def _format_params(params: dict) -> str:
    return ", ".join(f"{key}={value}" for key, value in sorted(params.items()))


class ParameterSweepDialog(RankedCandidatesDialog):
    def __init__(
        self, ranked: list[dict], method_label: str, parent=None,
        metric_columns: tuple[str, ...] = MOTION_METRIC_COLUMNS,
        render_metrics: Callable[[dict], tuple[str, ...]] = motion_metric_values,
        score_description: str = _MOTION_SCORE_DESCRIPTION,
    ) -> None:
        super().__init__(
            ranked,
            title=f"Parameter Sweep -- {method_label}",
            header_text=(
                f"Every distinct parameter combination tried while sweeping {method_label} -- a small\n"
                "warm-start grid over its 2 highest-impact parameters, then a one-at-a-time search over\n"
                f"the rest. {score_description}"
            ),
            extra_column="Parameters",
            render_extra=lambda c: _format_params(c["params"]),
            metric_columns=metric_columns,
            render_metrics=render_metrics,
            use_label="Use These Params",
            parent=parent,
        )
