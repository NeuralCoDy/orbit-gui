"""Results table for the motion-correction method-comparison stage
(MotionCorrectionTab's "Compare Methods" button) -- shows each method's
orbit.motion_selection.rank_candidates ranking so the user can pick a
winner, then hands its params dict back to the caller (which feeds it
straight to MotionCorrectionTab.restore_params) rather than applying
anything itself. The table/selection/button mechanics live in
RankedCandidatesDialog, shared with ParameterSweepDialog.
"""

from __future__ import annotations

from .ranked_candidates_dialog import RankedCandidatesDialog


class MethodComparisonDialog(RankedCandidatesDialog):
    def __init__(self, ranked: list[dict], method_labels: dict[str, str], parent=None) -> None:
        super().__init__(
            ranked,
            title="Compare Motion Correction Methods",
            header_text=(
                "Each method run once with its own default parameters on the current preview.\n"
                "Score combines mMD, mCM gain, and SVD spectrum tightening (equal weight, each\n"
                "normalized across these candidates); ECC is shown for information only."
            ),
            extra_column="Method",
            render_extra=lambda c: method_labels.get(c["method_key"], c["method_key"]),
            use_label="Use This Method",
            parent=parent,
        )
