"""The "SEUDO residual" auto-classification criterion, ported from the
`seudo` package's seudo_residual.py. Each transient's spatial shape (one
image) is fit two ways in the cell's SEUDO window, using the same setup and
solve as estimate.py (so it agrees with "Run SEUDO"):

    coef_lsq   plain least squares against the known profiles in the window
    coef_seudo the nonnegative weighted-L1 sparse fit, which can move
               amplitude from this cell's profile into the "blob" basis
               for unmodeled sources

    fraction = (coef_lsq - coef_seudo) / coef_lsq

coef_seudo is the fit_x returned by estimate._solve_one_frame_cell, which
is set to zero when the least-squares fit has the lower cost. A transient
that least squares explains better than the sparse fit therefore gets
fraction 1. auto_classify.py labels fractions at or above its threshold
as true.
"""

from __future__ import annotations

import numpy as np

from .blob import make_seudo_blob
from .estimate import _setup_cell_window, _solve_one_frame_cell

SEUDO_RESIDUAL_DEFAULTS = dict(
    sigma2=0.0020, lambda_blob=10.0, blob_radius=3.0, lambda_prof=0.0, p=1e-5,
    min_pix_for_inclusion=1, solver_tol=0.01, solver_max_iter=1000,
)


def compute_seudo_residual_fractions(se, cell_id: int, ti: dict, **seudo_kwargs) -> np.ndarray:
    """(coef_lsq - coef_seudo) / coef_lsq for each of cell_id's transients
    in ti (a transient_info entry). NaN where coef_lsq is exactly 0."""
    params = dict(SEUDO_RESIDUAL_DEFAULTS)
    params.update(seudo_kwargs)

    n_trans = ti["times"].shape[0]
    if n_trans == 0 or ti["shapes"] is None:
        return np.array([])

    y0, y1, x0, x1 = ti["window"]
    one_blob = make_seudo_blob(params["blob_radius"])
    setup = _setup_cell_window(
        se.profiles, cell_id, y0, y1, x0, x1, params["min_pix_for_inclusion"], params["lambda_prof"],
        params["lambda_blob"], params["sigma2"], params["p"], one_blob,
    )
    idx = setup["cell_index_within"]

    fractions = np.full(n_trans, np.nan)
    l0 = 1.0  # same operator for every transient, so pass L along (see _solve_one_frame_cell)
    for tt in range(n_trans):
        this_frame = ti["shapes"][:, :, tt].reshape(-1)
        tc_lsq_frame, _fit_fancy, fit_x, _lsq_cost, _bob_cost, l0 = _solve_one_frame_cell(
            this_frame, setup["rois"], setup["rois_scaled"], setup["lambdas"], setup["norm_factors"], setup["k1"],
            setup["k2"], setup["n_y"], setup["n_x"], setup["blob_conv"], setup["operators"], params["solver_tol"],
            params["solver_max_iter"], None, l0,
        )
        coef_lsq = tc_lsq_frame[idx]
        coef_seudo = fit_x[idx]
        fractions[tt] = np.nan if coef_lsq == 0 else (coef_lsq - coef_seudo) / coef_lsq

    return fractions
