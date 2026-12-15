"""Shared helpers for choosing how many worker threads or processes to use.
Every module here that sizes a pool from the machine's core count should
use these instead of calling os.cpu_count() directly.
"""

from __future__ import annotations

import os

import threadpoolctl


def limited_native_threads(n: int) -> threadpoolctl.threadpool_limits:
    """Temporarily caps every native threading library already loaded in
    this process (OpenMP, OpenBLAS, MKL, ...) to ``n`` threads, and
    restores the old limits on exit. Use it around a call into a compiled
    extension that has no worker-count parameter (graft's OpenMP-parallel
    native solver). Returns threadpoolctl's context manager as is (use
    ``with limited_native_threads(n):``).

    This uses threadpoolctl instead of setting OMP_NUM_THREADS,
    OPENBLAS_NUM_THREADS, etc. in os.environ. A native library reads those
    variables only when it first starts its thread pool. By the time GraFT
    runs in a real session, NumPy, SciPy and graft have already started
    their pools, so changing the variables does nothing. Worse, changing
    OPENBLAS_NUM_THREADS while OpenBLAS's pool is running is unsafe: it
    caused a heap corruption crash ("corrupted size vs. prev_size") on a
    150x150x150 whole-FOV GraFT call. threadpoolctl instead finds each
    loaded library's runtime thread-count function and calls it. On that
    same case it ran without crashing over repeated runs and capped graft's
    bundled libgomp as well as NumPy's BLAS.

    cnmf.py's _single_threaded_blas_for_children handles a different case.
    It sets environment variables for worker processes that have not been
    started yet, which read them at startup before using BLAS. That is
    safe for the same reason that changing them inside an already-running
    process is not."""
    return threadpoolctl.threadpool_limits(limits=n)


def available_cpu_count() -> int:
    """Number of CPUs this process is allowed to use, which can be fewer
    than the machine's total.

    os.cpu_count() ignores CPU affinity (the set of cores a process is
    allowed to run on). It reports the full core count even when the
    process is pinned to a few cores with taskset or a cgroup cpuset, as
    in a container with a CPU limit or a shared cluster job. Sizing a pool
    from that too-high number oversubscribes the real cores. Too many
    workers already slows things down on an unrestricted 80-core machine
    (see patchwarp.py's _DEFAULT_MAX_WORKERS comment), and the effect is
    worse with fewer real cores.

    Uses os.process_cpu_count() (Python 3.13+) when available, then
    os.sched_getaffinity (Linux only). Elsewhere (macOS, Windows) it falls
    back to os.cpu_count(), which ignores affinity."""
    if hasattr(os, "process_cpu_count"):
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0)) or 1
    return os.cpu_count() or 1
