"""orbitapp: a PySide6 GUI for the orbit assessment-forward imaging pipeline.

Launch via ``python3 -m orbitapp`` (or the ``orbitapp`` console script).
There is one tab per pipeline stage (see docs/nph.pdf Fig. 3 for the stage
order). Each tab calls functions from ``orbit`` and displays their results;
the analysis itself lives in ``orbit``.
"""

__version__ = "0.1.0"
