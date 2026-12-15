import os
import subprocess
import sys
from pathlib import Path

import pytest

import numpy as np
import threadpoolctl

from orbit._concurrency import available_cpu_count, limited_native_threads

_SRC = str(Path(__file__).resolve().parent.parent / "src")


def test_available_cpu_count_returns_a_positive_int():
    n = available_cpu_count()
    assert isinstance(n, int)
    assert n >= 1


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="sched_getaffinity is Linux-only")
def test_available_cpu_count_respects_cpu_affinity_restriction():
    # os.cpu_count() ignores CPU affinity. It reports the machine's full core count even
    # when the process is restricted to a few cores (e.g. under `taskset -c 0-3`).
    # available_cpu_count() must respect the restriction, because worker-count defaults
    # are capped with min() against it. Otherwise an affinity-restricted machine (a
    # container with a CPU limit, a shared cluster allocation, ...) would start more
    # workers than it has cores, which already measurably slowed an unrestricted 80-core
    # machine (see patchwarp.py's _DEFAULT_MAX_WORKERS comment). The test runs a real
    # `taskset`-restricted subprocess instead of mocking os.sched_getaffinity and
    # os.process_cpu_count, to confirm they see a real operating-system restriction.
    if subprocess.run(["taskset", "-c", "0-1", "true"], capture_output=True).returncode != 0:
        pytest.skip("taskset not available")
    result = subprocess.run(
        ["taskset", "-c", "0-1", sys.executable, "-c", "import sys; sys.path.insert(0, %r); "
         "from orbit._concurrency import available_cpu_count; print(available_cpu_count())" % _SRC],
        capture_output=True, text=True, check=True,
    )
    assert int(result.stdout.strip()) == 2


def test_available_cpu_count_falls_back_to_cpu_count_when_neither_newer_api_is_present(monkeypatch):
    # Python <3.13 without sched_getaffinity (non-Linux) must still return os.cpu_count()
    # instead of raising.
    monkeypatch.delattr("os.process_cpu_count", raising=False)
    monkeypatch.delattr("os.sched_getaffinity", raising=False)
    monkeypatch.setattr("orbit._concurrency.os.cpu_count", lambda: 7)
    assert available_cpu_count() == 7


def _blas_thread_counts() -> list[int]:
    """Thread count of every loaded native threading library, as reported by threadpoolctl.
    Used to confirm that limited_native_threads reaches libraries that are already loaded
    (e.g. NumPy's BLAS), not just an environment variable that no library reads anymore."""
    return [info["num_threads"] for info in threadpoolctl.threadpool_info()]


def test_limited_native_threads_caps_already_loaded_libraries():
    # Not an os.environ check. A native library reads its environment variables only when
    # it first initializes, so checking them proves nothing for a library that is already
    # initialized (like NumPy's BLAS here). Changing them after a library's thread pool is
    # running is also unsafe and has caused a real crash (see limited_native_threads'
    # docstring).
    _ = np.linalg.svd(np.random.default_rng(0).standard_normal((50, 50)))  # ensure BLAS is loaded
    with limited_native_threads(2):
        assert all(n == 2 for n in _blas_thread_counts())


def test_limited_native_threads_restores_previous_counts_on_exit():
    _ = np.linalg.svd(np.random.default_rng(0).standard_normal((50, 50)))
    before = _blas_thread_counts()
    with limited_native_threads(2):
        pass
    assert _blas_thread_counts() == before


def test_limited_native_threads_restores_even_if_the_body_raises():
    _ = np.linalg.svd(np.random.default_rng(0).standard_normal((50, 50)))
    before = _blas_thread_counts()
    with pytest.raises(ValueError):
        with limited_native_threads(2):
            assert all(n == 2 for n in _blas_thread_counts())
            raise ValueError("boom")
    assert _blas_thread_counts() == before
