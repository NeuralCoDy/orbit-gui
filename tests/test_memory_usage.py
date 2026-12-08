"""Peak-memory regression tests for the two stages users run on the
largest movies: motion correction and source extraction (CNMF).

Each case launches tests/_memory_worker.py in a fresh subprocess and
polls its peak resident memory from the *parent* side, via
/proc/<pid>/status's VmHWM, rather than trusting the child's own
self-reported resource.getrusage(RUSAGE_SELF).ru_maxrss. That distinction
matters, and was tracked down empirically while writing these tests: a
subprocess spawned (fork()+exec() *or* posix_spawn(), both were tried)
from a pytest process that has already grown large (e.g. after a heavy
prior test builds up a lot of Qt/numpy state) reports an inflated
ru_maxrss that's already present at the child's very first instruction,
before any of its own imports or work -- a documented Linux quirk where
a freshly-spawned child's RSS high-water mark starts from whatever the
parent's RSS was at spawn time and isn't reset by exec(). Confirmed via
a diagnostic script printing ru_maxrss at multiple checkpoints: the
number was identical from process start through every import to the
final result, for a workload that should only need ~100MB by itself.
/proc/<pid>/status's VmHWM, read from outside the child while it runs,
does not have this problem (confirmed against the same repro: correctly
tiny for a trivial child regardless of how large the spawning parent was).

Peak RSS is summed across the worker process AND every live descendant
at each poll (see _live_descendant_pids) rather than just the worker
process's own VmHWM, since patch-based CNMF now runs its patches in a
ProcessPoolExecutor -- a single process's VmHWM wouldn't reflect
concurrently-running sibling worker processes at all.

Bounds are deliberately loose -- around 1.5-2x what was actually
measured when these were written -- since the point isn't to pin memory
usage exactly (that varies by machine/BLAS backend/allocator), it's to
catch a real regression, e.g. an accidentally-reintroduced extra
full-(H, W, T) copy roughly doubling peak use.

The GUI-pipeline test is the exception: it compares the memory a
pipeline still holds once it has finished (reported by the worker, via
tracemalloc), not peak RSS -- see its own comment.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

pytest.importorskip("resource")
if not Path("/proc").is_dir():
    pytest.skip("these tests poll /proc/<pid>/status for VmHWM -- Linux only", allow_module_level=True)

_WORKER = Path(__file__).resolve().parent / "_memory_worker.py"


def _live_descendant_pids(pid: int) -> list[int]:
    """Every currently-live process whose ancestry traces back to
    ``pid`` (children, grandchildren, ...) -- patch-based CNMF now
    spawns its own worker subprocesses (ProcessPoolExecutor), whose
    memory use wouldn't show up in ``pid``'s own VmHWM at all."""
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


def _worker_failure_message(args: list[str], returncode: int, stderr: str, n_lines: int = 30) -> str:
    """The command, exit status and last ``n_lines`` of stderr of a worker
    run that failed -- e.g. a missing _memory_worker.py ("can't open file",
    status 2) or a traceback from inside the stage itself."""
    tail = "\n".join(stderr.rstrip().splitlines()[-n_lines:]) or "(no stderr output)"
    return (
        f"memory worker exited with status {returncode}: {' '.join(args)}\n"
        f"--- worker stderr (last {n_lines} lines) ---\n{tail}"
    )


def _peak_rss_mb(
    stage: str, height: int, width: int, n_frames: int, dtype: str, timeout: float = 90.0,
    n_stages: int | None = None, depth: int | None = None,
) -> float:
    args = [sys.executable, str(_WORKER), stage, str(height), str(width), str(n_frames), dtype]
    trailing = n_stages if n_stages is not None else depth  # gui_pipeline: stage count; motion_rigid_3d: depth D
    if trailing is not None:
        args.append(str(trailing))
    # stderr goes to a file, not a pipe: the loop below polls without ever
    # reading, so a worker writing a lot to a pipe could fill it and block.
    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=stderr_file)
        # Tracks the peak *sum* of VmHWM across the worker process and every
        # live descendant at each poll -- a single process's own VmHWM
        # doesn't capture concurrently-running sibling worker processes
        # (e.g. patch-based CNMF's ProcessPoolExecutor workers), and summing
        # only what's alive at each snapshot (rather than summing every
        # descendant's VmHWM ever seen, even after some have already exited
        # and been replaced) approximates concurrent peak rather than
        # overcounting a long sequence of small, non-overlapping workers.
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
            stderr_file.seek(0)
            stderr = stderr_file.read().decode(errors="replace")
            pytest.fail(_worker_failure_message(args, returncode, stderr), pytrace=False)
    return peak_kb / 1e3


def _retained_mb(
    stage: str, height: int, width: int, n_frames: int, dtype: str, timeout: float = 120.0,
    n_stages: int | None = None,
) -> float:
    """The memory the worker still holds once ``stage`` has finished, in
    MB -- its ``retained_bytes=`` line, which only "gui_pipeline" prints."""
    args = [sys.executable, str(_WORKER), stage, str(height), str(width), str(n_frames), dtype]
    if n_stages is not None:
        args.append(str(n_stages))
    proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        pytest.fail(_worker_failure_message(args, proc.returncode, proc.stderr), pytrace=False)
    for line in proc.stdout.splitlines():
        if line.startswith("retained_bytes="):
            return int(line.split("=", 1)[1]) / 1e6
    pytest.fail(f"memory worker printed no retained_bytes= line: {' '.join(args)}", pytrace=False)


def test_rigid_motion_correction_peak_memory_is_bounded():
    # A raw uint16 movie forces one float32 working copy internally (~2x
    # its raw size); peak should stay close to that one copy plus a fixed
    # baseline, not blow up with extra full-movie temporaries.
    peak_mb = _peak_rss_mb("motion_rigid", 300, 300, 400, "uint16")
    assert peak_mb < 1000, f"rigid motion correction peak RSS {peak_mb:.0f}MB exceeds bound"


def test_rigid_3d_motion_correction_peak_memory_is_bounded():
    # Volumetric (T, L, W, D) rigid registration -- few big volumes (like
    # the real dataset's shape) and uint8 (its worst case: float32 is 4x,
    # not 2x). Sized so each volume (~144MB float32) is big enough that
    # the per-call phase-correlation transient shows up over the fixed
    # scipy/numpy import baseline -- a smaller movie mostly measures that
    # baseline instead. Peak is dominated by the one float32 working copy
    # plus _phase_correlate_shift's own whole-volume complex64 buffers
    # (see test_phase_correlate.py -- a leaner reimplementation of
    # skimage's phase_cross_correlation, ~4x one volume vs skimage's
    # ~10x). ~346MB raw here (8 * 300 * 800 * 150 uint8); measured ~2.8GB
    # (was ~3.8GB with skimage's phase_cross_correlation, same config).
    peak_mb = _peak_rss_mb("motion_rigid_3d", 300, 800, 8, "uint8", timeout=120.0, depth=150)
    assert peak_mb < 3500, f"3D rigid motion correction peak RSS {peak_mb:.0f}MB exceeds bound"


def test_rigid_motion_correction_memmap_commit_scales_sublinearly_with_frame_count():
    # The chunked Commit path (real memmap input, FITS-backed memmap
    # output, chunk-at-a-time processing) should NOT scale peak RSS
    # linearly with total frame count the way the in-RAM path does --
    # 10x the frames should cost nowhere near 10x the peak RSS. Some
    # growth is still expected: on Linux, ru_maxrss counts every
    # touched (already-written) memmap page as resident, even though
    # those are "clean" file-backed pages the OS can reclaim under real
    # memory pressure -- this isn't a hard ceiling the way an actual
    # full-movie in-RAM copy would be, just how RSS accounting works for
    # memory-mapped I/O.
    small = _peak_rss_mb("motion_rigid_memmap", 150, 150, 300, "uint16")
    large = _peak_rss_mb("motion_rigid_memmap", 150, 150, 3000, "uint16", timeout=60.0)
    assert large < small * 5, (
        f"peak RSS grew {large / small:.1f}x for a 10x increase in frame count "
        f"({small:.0f}MB -> {large:.0f}MB) -- expected much less than proportional growth"
    )


def test_patch_motion_correction_peak_memory_is_bounded():
    # Bound is looser than the other cases here -- this stage's ThreadPoolExecutor
    # workers (per-patch phase correlation) show more run-to-run peak-RSS
    # variance under system load than the other stages did, even though
    # the underlying algorithm's memory use didn't change.
    peak_mb = _peak_rss_mb("motion_patch", 200, 200, 80, "uint16")
    assert peak_mb < 750, f"patch motion correction peak RSS {peak_mb:.0f}MB exceeds bound"


def test_patchwarp_motion_correct_peak_memory_is_bounded():
    # patchwarp_motion_correct used to keep two extra full-movie-sized
    # buffers alive through its whole thread-pool stage on top of
    # rigid_motion_correct's own output (a float32 copy of the entire
    # movie, converted up front rather than one frame at a time, and a
    # separate output array rather than writing back in place). A
    # smaller test movie doesn't show this clearly (the fixed baseline
    # cost of imports/thread-pool setup dominates at small sizes,
    # confirmed by trying 200x200x80 first: pre- and post-fix peaks were
    # only ~26MB apart there, too close to bound reliably) -- this size
    # was chosen because the gap is large enough to actually catch a
    # regression: measured ~1005MB pre-fix vs ~864MB post-fix (~14%
    # less) on this exact movie.
    peak_mb = _peak_rss_mb("patchwarp", 300, 300, 300, "uint16", timeout=90.0)
    assert peak_mb < 950, f"patchwarp_motion_correct peak RSS {peak_mb:.0f}MB exceeds bound"


def test_cnmf_source_extraction_peak_memory_is_bounded():
    peak_mb = _peak_rss_mb("cnmf", 180, 180, 200, "float32")
    assert peak_mb < 700, f"CNMF peak RSS {peak_mb:.0f}MB exceeds bound"


def test_patch_cnmf_source_extraction_peak_memory_is_bounded():
    # The patch-based path exists specifically so peak memory stays
    # bounded by patch size rather than the whole field of view --
    # regressing that (e.g. accidentally materializing a full-FOV
    # intermediate) is exactly what this guards against. Patches now run
    # concurrently across worker processes (see cnmf.py's
    # ProcessPoolExecutor-based parallelism), so the bound accounts for
    # several workers' fixed per-process overhead (numpy/scipy/sklearn
    # imports, ~4 concurrent by default) on top of each one's own patch
    # data -- measured ~1070MB at the time this bound was set.
    peak_mb = _peak_rss_mb("patch_cnmf", 250, 250, 150, "float32")
    assert peak_mb < 1700, f"patch-based CNMF peak RSS {peak_mb:.0f}MB exceeds bound"


def test_graft_source_extraction_peak_memory_is_bounded():
    # pygraft-gui >= 0.3.0 no longer keeps a per-iteration (n_pix, n_dict)
    # S/W snapshot in extras (which orbit discards anyway) and chunks the
    # final reconstruction residual -- whole-FOV peak dropped from the
    # old ~900MB-2GB to ~680MB at this size, and no longer scales with
    # iteration count. Bound stays ~2x measured: loose enough for this
    # method's run-to-run variance, tight enough to catch the history
    # accumulation returning or a full-FOV extra copy.
    peak_mb = _peak_rss_mb("graft", 250, 250, 150, "float32", timeout=120.0)
    assert peak_mb < 1400, f"whole-FOV GraFT peak RSS {peak_mb:.0f}MB exceeds bound"


def test_patch_graft_source_extraction_peak_memory_is_bounded():
    # Same reasoning as patch-based CNMF above. GraFT's own compiled
    # solver has a higher fixed overhead per patch-worker than CNMF's
    # pure-Python/numpy path -- 4 concurrent whole-patch solves, each
    # with its own thread pool -- so at this (not-large) FOV it's
    # actually a bit heavier than the whole-FOV path above (~890MB
    # measured); its advantage is bounded memory as the FOV grows.
    # Bound catches a patch accidentally spanning the whole FOV without
    # being sensitive to that per-worker fixed cost.
    peak_mb = _peak_rss_mb("patch_graft", 250, 250, 150, "float32", timeout=60.0)
    assert peak_mb < 1700, f"patch-based GraFT peak RSS {peak_mb:.0f}MB exceeds bound"


def test_gui_pipeline_retained_memory_does_not_scale_with_pipeline_depth():
    # Regression test for StageTab/FunctionWorker holding full-size
    # movie references forever once Apply had been clicked on a tab even
    # once (self._input_movie, the panel's "after" movie, FunctionWorker's
    # own .args/.kwargs -- see their docstrings). A single committed
    # stage's own baseline (one active movie, ...) is expected to cost
    # something; what must NOT happen is that cost multiplying by pipeline
    # depth. Compares what a 1-stage and a 5-stage pipeline (Motion
    # Correction -> Mask -> Denoising -> Normalization -> Detrending, see
    # _memory_worker._run_gui_pipeline) still hold once their last commit
    # has settled, on the SAME movie size. Both runs build all five tabs,
    # so widget overhead cancels out.
    #
    # This used to compare the two runs' *peak* RSS, but those peaks come
    # from different stages: the 1-stage run peaks inside motion
    # correction, the 5-stage run inside denoising, which briefly holds
    # several movie-sized arrays. Registering motion correction in float32
    # (6ae363d) lowered the first peak and pushed the gap past the old
    # 300MB bound with no leak involved. Retained memory measures the
    # references themselves, and doesn't vary with machine, BLAS or
    # allocator.
    #
    # Measured at this size: 242MB retained after 1 stage, 470MB after 5,
    # a 1.5-movie gap -- the Denoising panel keeps its float64 residual for
    # playback, and the final movie is float64 where motion correction's
    # output is float32. Keeping every stage's input alive, as the old bug
    # did, gives a 4.5-movie gap. 2.5 movies separates the two.
    movie_mb = 250 * 250 * 300 * 8 / 1e6  # the worker loads the movie as float64
    one_stage = _retained_mb("gui_pipeline", 250, 250, 300, "float32", n_stages=1)
    five_stages = _retained_mb("gui_pipeline", 250, 250, 300, "float32", n_stages=5)
    delta = five_stages - one_stage
    assert delta < 2.5 * movie_mb, (
        f"retained memory grew {delta:.0f}MB ({delta / movie_mb:.1f} movies) from 1 to 5 committed pipeline "
        f"stages ({one_stage:.0f}MB -> {five_stages:.0f}MB) -- expected about 1.5 movies, not one per stage"
    )
