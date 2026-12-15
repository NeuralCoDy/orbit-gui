"""CPU and RAM usage indicators for MainWindow's status bar (see app.py). Each shows this
app's own usage next to the system-wide total, because neither number alone is enough:

- Patch-based CNMF and CNMF-E run in separate worker processes through
  ProcessPoolExecutor (see orbit.cnmf._run_patches_and_merge). Counting only the main GUI
  process would make the app look idle during exactly those runs. _AppUsageTracker
  therefore sums the main process and all its live descendant processes, so worker
  processes count as "this app" while they exist.
- The system-wide number tells whether the machine is about to run out of memory (OOM).
  This app may be within its limits while another program is not, or the reverse.
"""

from __future__ import annotations

import psutil
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QLabel, QStatusBar

_POLL_INTERVAL_MS = 2000


def _format_bytes(n: float) -> str:
    """Human-readable byte count, e.g. "58.2 GB", in 1024-based units like psutil."""
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


class _AppUsageTracker:
    """This app's own CPU percent and resident memory (RSS): the main process plus every
    live descendant process. ProcessPoolExecutor's workers are children of the main process
    while a patch-based run is in progress.

    Keeps one psutil.Process object per process ID (pid) across refreshes. The reason is
    that Process.cpu_percent() measures CPU time since the previous call on the same
    object, so a new object always returns 0.0 on its first call. Each newly seen child is
    therefore primed once in _sync_children, as __init__ primes the main process.

    ``main_process`` defaults to ``psutil.Process()`` (this process). Tests pass a fake
    process tree instead of monkeypatching psutil globally."""

    def __init__(self, main_process: psutil.Process | None = None) -> None:
        self._main = main_process if main_process is not None else psutil.Process()
        self._main.cpu_percent(interval=None)  # prime
        self._children: dict[int, psutil.Process] = {}

    def _sync_children(self) -> None:
        try:
            live = self._main.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            live = []
        live_pids = set()
        for child in live:
            live_pids.add(child.pid)
            if child.pid not in self._children:
                try:
                    child.cpu_percent(interval=None)  # prime a newly-seen child
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
                self._children[child.pid] = child
        for pid in list(self._children):
            if pid not in live_pids:
                del self._children[pid]  # child exited (e.g. its patch finished) since the last refresh

    def sample(self) -> tuple[float, int]:
        """Returns (cpu_percent, rss_bytes) summed over the main process and its live
        children. cpu_percent follows psutil's per-process convention of 100% per fully busy
        core, so several worker processes can push it past 100%. The system-wide figure is
        instead a percentage of all cores."""
        self._sync_children()
        cpu = self._main.cpu_percent(interval=None)
        rss = self._main.memory_info().rss
        for proc in list(self._children.values()):
            try:
                cpu += proc.cpu_percent(interval=None)
                rss += proc.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue  # exited after _sync_children ran. Harmless.
        return cpu, rss

    def rss(self) -> int:
        """RSS summed as in sample(), without calling cpu_percent(). Each cpu_percent() call
        starts a new measurement interval, so the RAM label must not call it, or the CPU label
        would measure only the short gap since the RAM label last refreshed."""
        self._sync_children()
        rss = self._main.memory_info().rss
        for proc in list(self._children.values()):
            try:
                rss += proc.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return rss


class CPULabel(QLabel):
    """"CPU: <this app>% (<system total>% total)". The module docstring explains the two
    numbers."""

    def __init__(self, tracker: _AppUsageTracker | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setToolTip("This app's own CPU usage (all its processes) vs. the whole system's")
        self._tracker = tracker if tracker is not None else _AppUsageTracker()
        psutil.cpu_percent(interval=None)  # first call always returns 0.0, so prime the system-wide baseline
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(_POLL_INTERVAL_MS)
        self._refresh()

    def _refresh(self) -> None:
        app_cpu, _app_rss = self._tracker.sample()
        system_cpu = psutil.cpu_percent(interval=None)
        self.setText(f"CPU: {app_cpu:.0f}% ({system_cpu:.0f}% total)")


class RAMLabel(QLabel):
    """"RAM: <this app> (<system used> total) / <system total>"."""

    def __init__(self, tracker: _AppUsageTracker | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setToolTip("This app's own RAM usage (all its processes) vs. the whole system's")
        self._tracker = tracker if tracker is not None else _AppUsageTracker()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(_POLL_INTERVAL_MS)
        self._refresh()

    def _refresh(self) -> None:
        app_rss = self._tracker.rss()
        vm = psutil.virtual_memory()
        self.setText(f"RAM: {_format_bytes(app_rss)} ({_format_bytes(vm.used)} total) / {_format_bytes(vm.total)}")


def add_resource_monitor(status_bar: QStatusBar) -> tuple[CPULabel, RAMLabel]:
    """Adds a CPU indicator at the far left of ``status_bar`` (addWidget) and a RAM
    indicator at the far right (addPermanentWidget). The two labels share one
    _AppUsageTracker. Returns both labels, mainly for tests. app.py need not keep a
    reference, because each label owns its poll timer (QTimer(self)) and the timer is
    deleted with the label."""
    tracker = _AppUsageTracker()
    cpu_label = CPULabel(tracker)
    ram_label = RAMLabel(tracker)
    status_bar.addWidget(cpu_label)
    status_bar.addPermanentWidget(ram_label)
    return cpu_label, ram_label
