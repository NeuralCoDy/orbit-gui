"""Peak-memory regression tests for the stages users run on the largest
movies: motion correction, source extraction (CNMF and GraFT), and a
multi-stage GUI pipeline.

Each case launches tests/_memory_worker.py in a fresh subprocess. The parent
polls the child's peak resident memory (RSS) from /proc/<pid>/status's VmHWM
field instead of trusting the child's own resource.getrusage().ru_maxrss.
A child spawned from a pytest process that has already grown large (both
fork()+exec() and posix_spawn() were tried) reports an inflated ru_maxrss
from its very first instruction. This is a known Linux behavior: the child's
RSS high-water mark starts at the parent's RSS at spawn time and is not reset
by exec(). A diagnostic script confirmed it. ru_maxrss stayed identical from
process start to the final result, for a workload that needs only ~100MB.
VmHWM read from outside the child does not have this problem.

At each poll, peak RSS is summed over the worker process and every live
descendant (see _live_descendant_pids). Patch-based CNMF and GraFT run their
patches in a ProcessPoolExecutor, and one process's VmHWM does not include
its concurrently running child processes.

Bounds are loose on purpose (about 1.5-2x what was measured when they were
written). Memory use varies by machine, BLAS backend and allocator, so the
goal is to catch a real regression, e.g. an extra full-(H, W, T) copy that
roughly doubles peak use.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("resource")
if not Path("/proc").is_dir():
    pytest.skip("these tests poll /proc/<pid>/status for VmHWM -- Linux only", allow_module_level=True)

_WORKER = Path(__file__).resolve().parent / "_memory_worker.py"


def _live_descendant_pids(pid: int) -> list[int]:
    """Every live process descended from ``pid`` (children, grandchildren,
    ...). Patch-based CNMF spawns its own worker subprocesses
    (ProcessPoolExecutor), whose memory does not appear in ``pid``'s VmHWM."""
    children_by_ppid: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        # PPid is the field right after the ")" closing the (comm) field,
        # which may itself contain spaces/parens.
        after_comm = stat.rsplit(")", 1)[1].split()
        ppid = int(after_comm[1])
        children_by_ppid.setdefault(ppid, []).append(int(entry.name))

    descendants: list[int] = []
    frontier = [pid]
    while frontier:
        next_frontier = []
        for parent in frontier:
            next_frontier.extend(children_by_ppid.get(parent, []))
        descendants.extend(next_frontier)
        frontier = next_frontier
    return descendants


def _vm_hwm_kb(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except FileNotFoundError:
        pass  # process exited between discovery and this read
    return 0


def _peak_rss_mb(
    stage: str, height: int, width: int, n_frames: int, dtype: str, timeout: float = 90.0,
    n_stages: int | None = None, depth: int | None = None,
) -> float:
    args = [sys.executable, str(_WORKER), stage, str(height), str(width), str(n_frames), dtype]
    trailing = n_stages if n_stages is not None else depth  # gui_pipeline: stage count; motion_rigid_3d: depth D
    if trailing is not None:
        args.append(str(trailing))
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Track the peak *sum* of VmHWM over the worker and its live descendants
    # at each poll. One process's VmHWM does not include concurrently running
    # worker processes (e.g. patch-based CNMF's ProcessPoolExecutor workers).
    # Summing only the processes alive at each poll approximates the
    # concurrent peak. Summing every descendant ever seen would overcount a
    # long sequence of small workers that never overlapped.
    peak_kb = 0
    deadline = time.monotonic() + timeout
    try:
        while proc.poll() is None:
            if time.monotonic() > deadline:
                proc.kill()
                raise subprocess.TimeoutExpired(str(_WORKER), timeout)
            pids = [proc.pid, *_live_descendant_pids(proc.pid)]
            total_kb = sum(_vm_hwm_kb(p) for p in pids)
            peak_kb = max(peak_kb, total_kb)
            time.sleep(0.02)
    finally:
        returncode = proc.wait()
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, proc.args)
    return peak_kb / 1e3


def test_rigid_motion_correction_peak_memory_is_bounded():
    # A raw uint16 movie forces one float32 working copy internally (~2x its
    # raw bytes). Peak should stay close to that one copy plus a fixed
    # baseline, with no extra full-movie temporaries.
    peak_mb = _peak_rss_mb("motion_rigid", 300, 300, 400, "uint16")
    assert peak_mb < 1000, f"rigid motion correction peak RSS {peak_mb:.0f}MB exceeds bound"


def test_rigid_3d_motion_correction_peak_memory_is_bounded():
    # Volumetric (T, L, W, D) rigid registration on a few large volumes (like
    # the real dataset's shape) in uint8. uint8 is the worst case because the
    # float32 copy is 4x the raw bytes, not 2x. Each volume (~144MB as
    # float32) is large enough that the per-call phase-correlation buffers
    # stand out above the fixed scipy/numpy import baseline. A smaller movie
    # mostly measures that baseline. Peak is set mainly by the one float32
    # working copy plus _phase_correlate_shift's whole-volume complex64
    # buffers. _phase_correlate_shift is a leaner reimplementation of
    # skimage's phase_cross_correlation (see test_phase_correlate.py) that
    # uses ~4x one volume where skimage uses ~10x. Raw movie here is ~346MB
    # (8 * 300 * 800 * 150 uint8); measured peak ~2.8GB (~3.8GB with
    # skimage's phase_cross_correlation on the same movie).
    peak_mb = _peak_rss_mb("motion_rigid_3d", 300, 800, 8, "uint8", timeout=120.0, depth=150)
    assert peak_mb < 3500, f"3D rigid motion correction peak RSS {peak_mb:.0f}MB exceeds bound"


def test_rigid_motion_correction_memmap_commit_scales_sublinearly_with_frame_count():
    # The chunked Commit path (memmap input, FITS-backed memmap output,
    # one chunk at a time) should NOT grow peak RSS in proportion to frame
    # count the way the in-RAM path does. 10x the frames should cost far
    # less than 10x the peak RSS. Some growth is expected. On Linux, RSS
    # (and so VmHWM) counts every memmap page already touched as resident,
    # although these are file-backed pages the OS can reclaim under memory
    # pressure. That growth is an artifact of how RSS counts memory-mapped
    # I/O, not a real in-RAM copy of the movie.
    small = _peak_rss_mb("motion_rigid_memmap", 150, 150, 300, "uint16")
    large = _peak_rss_mb("motion_rigid_memmap", 150, 150, 3000, "uint16", timeout=60.0)
    assert large < small * 5, (
        f"peak RSS grew {large / small:.1f}x for a 10x increase in frame count "
        f"({small:.0f}MB -> {large:.0f}MB) -- expected much less than proportional growth"
    )


def test_patch_motion_correction_peak_memory_is_bounded():
    # Looser bound than the other cases. This stage's ThreadPoolExecutor
    # workers (per-patch phase correlation) show more run-to-run peak-RSS
    # variance under system load, although the algorithm's memory use is
    # unchanged.
    peak_mb = _peak_rss_mb("motion_patch", 200, 200, 80, "uint16")
    assert peak_mb < 750, f"patch motion correction peak RSS {peak_mb:.0f}MB exceeds bound"


def test_patchwarp_motion_correct_peak_memory_is_bounded():
    # Guards against patchwarp_motion_correct keeping two extra full-movie
    # buffers alive through its thread-pool stage, on top of
    # rigid_motion_correct's output: a float32 copy of the whole movie made
    # up front (instead of one frame at a time) and a separate output array
    # (instead of writing back in place). A smaller movie cannot detect this
    # because the fixed cost of imports and thread-pool setup dominates. At
    # 200x200x80 the peaks with and without the extra buffers were only
    # ~26MB apart. At this movie size they were ~1005MB vs ~864MB, which a
    # bound can separate reliably.
    peak_mb = _peak_rss_mb("patchwarp", 300, 300, 300, "uint16", timeout=90.0)
    assert peak_mb < 950, f"patchwarp_motion_correct peak RSS {peak_mb:.0f}MB exceeds bound"


def test_cnmf_source_extraction_peak_memory_is_bounded():
    peak_mb = _peak_rss_mb("cnmf", 180, 180, 200, "float32")
    assert peak_mb < 700, f"CNMF peak RSS {peak_mb:.0f}MB exceeds bound"


def test_patch_cnmf_source_extraction_peak_memory_is_bounded():
    # The patch-based path exists so peak memory is set by patch size, not
    # by the whole field of view (FOV). This guards against a regression
    # such as building a full-FOV intermediate array. Patches run
    # concurrently in worker processes (cnmf.py's ProcessPoolExecutor, up to
    # 4 by default). The bound therefore includes each worker's fixed
    # overhead (numpy/scipy/sklearn imports) on top of its own patch data.
    # Measured ~1070MB when this bound was set.
    peak_mb = _peak_rss_mb("patch_cnmf", 250, 250, 150, "float32")
    assert peak_mb < 1700, f"patch-based CNMF peak RSS {peak_mb:.0f}MB exceeds bound"


def test_graft_source_extraction_peak_memory_is_bounded():
    # pygraft-gui >= 0.3.0 keeps no per-iteration (n_pix, n_dict) S/W
    # snapshot in extras (orbit discards extras anyway) and computes the
    # final reconstruction residual in chunks. Whole-FOV peak is ~680MB at
    # this size (it was ~900MB-2GB before) and does not grow with iteration
    # count. The bound is ~2x measured. That is loose enough for this
    # method's run-to-run variance and tight enough to catch the
    # per-iteration history coming back or an extra full-FOV copy.
    peak_mb = _peak_rss_mb("graft", 250, 250, 150, "float32", timeout=120.0)
    assert peak_mb < 1400, f"whole-FOV GraFT peak RSS {peak_mb:.0f}MB exceeds bound"


def test_patch_graft_source_extraction_peak_memory_is_bounded():
    # Same reasoning as patch-based CNMF above. GraFT's compiled solver has
    # a higher fixed cost per patch worker than CNMF's numpy path (4
    # concurrent patch solves, each with its own thread pool). At this
    # modest FOV the patch path is therefore slightly heavier than the
    # whole-FOV path above (~890MB measured). Its advantage is that memory
    # stays bounded as the FOV grows. The bound catches a patch that
    # accidentally spans the whole FOV and tolerates the per-worker fixed
    # cost.
    peak_mb = _peak_rss_mb("patch_graft", 250, 250, 150, "float32", timeout=60.0)
    assert peak_mb < 1700, f"patch-based GraFT peak RSS {peak_mb:.0f}MB exceeds bound"


def test_gui_pipeline_peak_memory_does_not_scale_with_pipeline_depth():
    # Regression test for StageTab/FunctionWorker keeping full-size movie
    # references alive forever after Apply was clicked once on a tab
    # (self._input_movie, the panel's "after" movie, FunctionWorker's
    # .args/.kwargs; see their docstrings). Each committed stage is expected
    # to cost a fixed baseline (widgets, one active movie, ...). That cost
    # must NOT multiply with pipeline depth. Compares a 1-stage and a
    # 5-stage pipeline (Motion Correction -> Mask -> Denoising ->
    # Normalization -> Detrending, see _memory_worker._run_gui_pipeline) on
    # the SAME movie size, like the memmap frame-count test above.
    #
    # Calibration at this movie size: for the 4 extra stages the delta was
    # ~443MB with the leak (~110MB/stage) and ~169MB without it
    # (~42MB/stage). 300MB separates the two and leaves room for normal
    # per-tab overhead (each stage's widgets, params dialog, ...).
    one_stage = _peak_rss_mb("gui_pipeline", 250, 250, 300, "float32", timeout=60.0, n_stages=1)
    five_stages = _peak_rss_mb("gui_pipeline", 250, 250, 300, "float32", timeout=60.0, n_stages=5)
    delta = five_stages - one_stage
    assert delta < 300, (
        f"peak RSS grew {delta:.0f}MB from 1 to 5 committed pipeline stages "
        f"({one_stage:.0f}MB -> {five_stages:.0f}MB) -- expected roughly flat, not growing with pipeline depth"
    )
