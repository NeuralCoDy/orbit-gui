"""GraFT (Graph-Filtered Temporal dictionary learning, Charles et al.)
source extraction, using the ``graft`` algorithm module of the
``pygraft-gui`` PyPI package (not its GUI, ``graftapp``, which orbit-gui
does not use). ``graft`` is a dependency, not a port. See the pyGraFT
repository for the algorithm.

Both entry points convert ``graft``'s outputs to this app's form.
``graft.graft`` and ``graft.patch_graft`` return continuous-valued spatial
dictionary atoms (not boolean masks) and a model temporal dictionary (not
the measured signal). ``_finalize`` thresholds and cleans the atoms with
``orbit._masks.threshold_footprint`` (the same cleanup CNMF's footprints
get) and replaces the temporal dictionary with the mean of the movie over
each mask, the trace every other extraction method gives.
"""

from __future__ import annotations

from dataclasses import dataclass

import graft
import numpy as np

from ._concurrency import limited_native_threads
from ._masks import masked_mean_trace, threshold_footprint

# The corr_kern that graftapp's GUI uses (graftapp/workers.py). graft.graft's
# default (None) is meant mainly for programmatic and test use, not real data.
_DEFAULT_CORR_KERN = {"corrType": "embedding", "reduce_dim": True, "w_time": 0}

# patch_graft's default is min(n_patches, cpu_count, 8) ThreadPoolExecutor
# workers, and each one also runs an OpenMP-parallel native solve. On an
# 80-core machine with enough patches running, that oversubscription caused a
# segfault every time (patch_graft's docstring notes it as a speed problem on
# a similar machine). A small fixed cap (crash-free on the same case) is
# safer than trying to compute a safe number for an unknown machine.
_MAX_PATCH_WORKERS = 4

# GraFT's native solver uses every core it can find by default. One
# whole-FOV call drove an 80-core machine to about 54 cores of CPU use, for
# only about 30% more speed than a 16-thread cap (see
# _concurrency.limited_native_threads for how the cap is applied and the crash
# it avoids). 16 was the fastest cap measured. 8 was consistently slower
# (about 4.3 s versus 3.2 s on a real 150x150x150 test, repeated runs), and
# 16 is well below the thread counts that crashed. Peak memory varied too
# much between runs at every cap to be used in the choice. (pygraft-gui >=
# 0.3.0 roughly halved that peak by dropping the per-iteration S/W history
# that this app discards anyway, see test_memory_usage.py.)
_WHOLE_FOV_MAX_THREADS = 16

# patch_graft_source_extraction runs _MAX_PATCH_WORKERS (4) patch solves at
# once. Without a cap, each worker's solver again uses every core (measured
# at about 36 cores of CPU use). 8 threads per worker (32 in total, well
# below the counts that crashed) was faster than 4 (10.5 s versus 15.0 s on
# a real 200x200x150 test), with about the same peak memory (about 1050 MB
# at 4, 8 or 16 threads per worker). Unlike the whole-FOV memory numbers
# above, these were consistent across runs, though measured at only one
# movie size.
_PATCH_MAX_THREADS_PER_WORKER = 8


@dataclass
class GraFTResult:
    masks: list[np.ndarray]  # each (H, W) bool, thresholded from graft's continuous spatial dictionary atoms
    traces: list[np.ndarray]  # each (T,) float, the mean of the movie over the mask (as for every other
    # extraction method). Not graft's learned temporal dictionary column, which is part of a model, not the
    # measured signal.


def _finalize(movie: np.ndarray, spatial: np.ndarray) -> GraFTResult:
    """Builds masks and traces from ``spatial`` (H, W, N), the ``S`` or
    ``Sm`` output of graft or patch_graft. Drops any dictionary atom that
    is empty after thresholding, since not every learned atom is a
    spatially localized cell."""
    masks: list[np.ndarray] = []
    for i in range(spatial.shape[-1]):
        mask = threshold_footprint(spatial[:, :, i]) > 0
        if mask.any():
            masks.append(mask)
    traces = [masked_mean_trace(movie, mask) for mask in masks]
    return GraFTResult(masks=masks, traces=traces)


def graft_source_extraction(
    movie: np.ndarray, n_dict: int = 20, rng: np.random.Generator | None = None, **graft_params,
) -> GraFTResult:
    """Whole-FOV GraFT. ``rng`` is passed to ``graft.graft`` as its own
    argument (it controls dictionary initialization and is not part of the
    ``params`` dict). ``graft_params`` are merged into the ``params`` dict
    that ``graft.graft`` takes (e.g. ``max_learn``, ``lambda``). See
    ``graft.core._GRAFT_DEFAULTS`` for the full set. Only ``n_dict`` (the
    number of components) is a named parameter here, since every other
    extraction method also exposes its component count. The native
    solver's thread count is capped (see the ``_WHOLE_FOV_MAX_THREADS``
    comment)."""
    with limited_native_threads(_WHOLE_FOV_MAX_THREADS):
        _dict_temporal, spatial, _extras = graft.graft(
            movie, corr_kern=_DEFAULT_CORR_KERN, params={"n_dict": n_dict, **graft_params}, rng=rng,
        )
    return _finalize(movie, spatial)


def patch_graft_source_extraction(
    movie: np.ndarray,
    patch_size: tuple[int, int] = (50, 50),
    overlap: tuple[int, int] = (10, 10),
    n_dict_per_patch: int = 10,
    rng: np.random.Generator | None = None,
    max_workers: int | None = _MAX_PATCH_WORKERS,
    **graft_params,
) -> GraFTResult:
    """Patch-based GraFT. Splits the FOV into overlapping patches, runs
    GraFT on each patch, and merges duplicate components found in the
    overlaps. ``graft.patch_graft`` does all of this, including the merge
    (``patch_cnmf_source_extraction`` instead merges with a separate call
    to ``merge_overlapping_components``). See ``graft_source_extraction``
    for ``rng`` and ``graft_params``. ``max_workers`` caps how many patch
    threads run at once. See the ``_MAX_PATCH_WORKERS`` comment for why
    the default is a small constant instead of ``patch_graft``'s own.

    Safe for memmap input (as ``graft.patch_graft``'s docstring states):
    each patch reads only its own slice of ``movie``, so memory for a
    ``numpy.memmap`` input is set by the patch size, not the whole movie.
    For this reason the UI requires patch-based GraFT for a memmap-backed
    movie, as it does patch-based CNMF.

    The native solver's thread count is capped per worker (see the
    ``_PATCH_MAX_THREADS_PER_WORKER`` comment). The cap is set once here
    because the patches run as threads in this process, and threadpoolctl's
    limits apply to the whole process, not per thread.
    """
    patches = graft.construct_patches(movie.shape[:2], patch_size, overlap)
    with limited_native_threads(_PATCH_MAX_THREADS_PER_WORKER):
        _dict_temporal, spatial, _extras = graft.patch_graft(
            movie, n_dict=n_dict_per_patch, patches=patches, corr_kern=_DEFAULT_CORR_KERN, params=graft_params,
            rng=rng, max_workers=max_workers,
        )
    return _finalize(movie, spatial)
