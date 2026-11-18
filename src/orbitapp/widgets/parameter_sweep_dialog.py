"""Results table for the motion-correction parameter-sweep stage
(MotionCorrectionTab's "Sweep Parameters..." button) -- shows every
distinct candidate orbit.motion_sweep.sweep_method ran (grid stage plus
coordinate stage), ranked by orbit.motion_selection.rank_candidates, so
the user can pick a winner. Hands its params dict (in motion_correct's
own algorithm-kwarg names, not yet translated to this tab's widget-facing
ones -- see motion_correction_tab._sweep_params_to_widget_params) back
to the caller rather than applying anything itself. The table/selection/
button mechanics live in RankedCandidatesDialog, shared with
MethodComparisonDialog.
"""

from __future__ import annotations

from .ranked_candidates_dialog import RankedCandidatesDialog


def _format_params(params: dict) -> str:
    return ", ".join(f"{key}={value}" for key, value in sorted(params.items()))


class ParameterSweepDialog(RankedCandidatesDialog):
    def __init__(self, ranked: list[dict], method_label: str, parent=None) -> None:
        super().__init__(
            ranked,
            title=f"Parameter Sweep -- {method_label}",
            header_text=(
                f"Every distinct parameter combination tried while sweeping {method_label} -- a small\n"
                "warm-start grid over its 2 highest-impact parameters, then a one-at-a-time search over\n"
                "the rest. Score combines mMD, mCM gain, and SVD spectrum tightening (equal weight, each\n"
                "normalized across these candidates); ECC is shown for information only."
            ),
            extra_column="Parameters",
            render_extra=lambda c: _format_params(c["params"]),
            use_label="Use These Params",
            parent=parent,
        )
