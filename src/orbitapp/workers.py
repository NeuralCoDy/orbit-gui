"""Background execution of long-running orbit operations, ported from
pyGraFT's graftapp/workers.py. Qt widgets must not block the event loop, so
anything slow (loading, a projection, motion correction, ...) runs on a
QThread and reports back through signals.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal

from .widgets import BusyBar


class FunctionWorker(QThread):
    """Runs a callable off the GUI thread. self.fn, self.args and
    self.kwargs are cleared once fn returns or raises (see _drop_call_args),
    so they cannot be used afterward to see what the worker ran."""

    finished_ok = Signal(object)
    failed = Signal(str)
    warning = Signal(str)
    progress = Signal(int, int)  # (done, total); see run_worker's on_progress=True

    def __init__(self, fn: Callable, *args: Any, parent=None, **kwargs: Any) -> None:
        super().__init__(parent)
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    def run(self) -> None:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = self.fn(*self.args, **self.kwargs)
        except Exception as exc:  # noqa: BLE001
            self._drop_call_args()
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        # Drop the references to fn/args/kwargs. Callers keep the worker
        # referenced (self.worker = run_worker(...)) so it is not garbage-
        # collected mid-run, which also keeps a finished worker and its
        # arguments (usually a full movie array) alive. In a 5-stage run on
        # the default dataset, each stage tab's finished worker still held a
        # movie-sized array this way, the largest remaining memory use.
        self._drop_call_args()
        for w in caught:
            self.warning.emit(str(w.message))
        self.finished_ok.emit(result)

    def _drop_call_args(self) -> None:
        self.fn = None
        self.args = ()
        self.kwargs = {}


def run_worker(
    busy_bar: BusyBar, message: str, fn: Callable, *args: Any, on_success: Callable, on_failure: Callable,
    on_progress: bool = False, **kwargs: Any,
) -> FunctionWorker:
    """Start ``busy_bar``, run ``fn(*args, **kwargs)`` on a background
    FunctionWorker, and connect its success and failure signals to
    ``on_success`` and ``on_failure``. The caller must keep the returned
    worker referenced (e.g. ``self.worker = run_worker(...)``) so it is not
    garbage-collected mid-run.

    ``on_progress=True`` is for an ``fn`` that takes a ``progress_callback``
    keyword (a ``(done, total) -> None`` callback, e.g.
    load_volumetric_tiff_folder). It is passed ``worker.progress.emit``,
    which is safe to call from the background thread (Qt queues signals
    across threads) and is connected to ``busy_bar.set_progress``, so the
    bar shows actual progress.

    Each handler first calls ``worker.wait()``. The signals are emitted
    inside run() and queued to the GUI thread, so they can arrive before the
    thread has finished. If the handler then replaces the reference (e.g.
    self.worker = run_worker(...) again), Python can garbage-collect a
    QThread that Qt still considers running, which aborts the process.
    wait() returns almost at once, since emitting is the last thing run()
    does.
    """
    busy_bar.start(message)
    worker = FunctionWorker(fn, *args, **kwargs)
    if on_progress:
        worker.kwargs["progress_callback"] = worker.progress.emit
        worker.progress.connect(busy_bar.set_progress)

    def _joined(handler: Callable, arg: Any) -> None:
        worker.wait()
        handler(arg)

    worker.finished_ok.connect(lambda result: _joined(on_success, result))
    worker.failed.connect(lambda message: _joined(on_failure, message))
    worker.start()
    return worker
