# orbit-gui

An assessment-forward GUI for the analysis of functional neural optical imaging data:
validation metrics are computed and surfaced at every pipeline stage (motion correction,
source identification, demixing, ...), not bolted on at the end.

## Layout

- `src/orbit/` -- pure-Python algorithm and validation-metric core, no Qt. Every stage
  and every metric is a standalone function (e.g. `orbit.projections.mean_projection`),
  independently unit-tested, and called by the GUI rather than implemented inside it.
- `src/orbitapp/` -- the PySide6 GUI shell. One tab per pipeline stage; tabs only call
  `orbit` functions and display results. Mirrors the architecture of the sibling
  [pyGraFT](https://github.com/adamshch/GraFT-analysis) project (`AppState` +
  per-stage tabs), and reuses the `MovieSliderWidget` bundled with the
  [roiapp](https://pypi.org/project/roiapp/) distribution for movie playback.

## Install

Works on Python 3.10-3.13; 3.13 is recommended. Prebuilt wheels cover Linux
x86_64 (glibc 2.28+), macOS 14+ and Windows. Python 3.14 doesn't install yet:
the pygraft-gui dependency caps PySide6 below 6.10, and PySide6 supports Python
3.14 only from 6.10.1.

```bash
conda create -n orbit python=3.13
conda activate orbit
pip install "orbit-gui[gui]"
```

or, for a development checkout:

```bash
pip install -e ".[test,gui]"
```

`orbit`'s native (C++) accelerator for the slower per-pixel/per-trace operations
(local correlation and mode projections, OASIS deconvolution, the per-pixel
Ljung-Box test) builds automatically whenever a C++ compiler is available (via
`setup.py`'s `ext_modules` -- see PyPI's published wheels, which ship it
prebuilt) -- falls back to pure numpy/Python if no compiler is found, so this
never blocks `pip install`. To rebuild it in place after editing the `.cpp`
source, without reinstalling:

```bash
src/orbit/_native/build_native.sh
```

Real-SEUDO's own per-cell FISTA solve has a separate optional accelerator (also
falls back to pure Python if skipped) -- needs FFTW3 in addition to a C++14
compiler and pybind11 (Debian/Ubuntu: `apt-get install libfftw3-dev`). It builds
automatically alongside the accelerator above wherever FFTW3 is found (including
in PyPI's published wheels, on the platforms where FFTW3 could be provisioned in
CI). To rebuild it in place after editing the `.cpp` source, without reinstalling:

```bash
src/orbit/seudo/_native/build_native.sh
```

## Run

```bash
python3 -m orbitapp
```

## Develop

```bash
pytest
```

## Status

- **Load**: a movie (TIFF/folder-of-TIFFs/NPY/H5/MAT), previewed via an embedded,
  scrubbable movie player.
- **Data Projections**: mean/median/mode/variance/Fano-factor/local-correlation
  projections, computed lazily and cached.
- **Motion Correction**: rigid, piecewise-rigid, or PatchWarp-style piecewise-affine
  registration, with quality metrics (mMD/mCM/ECC, singular-value-spectrum tightening,
  spatial PC maps) shown alongside the before/after images. Runs in the background;
  results are explicit candidates previewed in the tab until committed to the active
  dataset, which is then recorded in the header's pipeline breadcrumb.

Later phases add source identification and demixing/contamination assessment -- see
project memory for the full roadmap.

## Changelog

### Unreleased

- Tests: the sdist now includes `tests/_memory_worker.py`, the helper every memory
  test runs. Without it they all failed with exit status 2. A memory test whose
  worker crashes now shows the worker's stderr, not just its exit status.
- Denoising: the residual (for playback and for the Ljung-Box check) is computed
  without first copying the movie and the denoised movie to float64. Values are
  unchanged. Gaussian and median denoising now peak at about 3.3 movie-sized
  float64 arrays instead of 4; the wavelet methods' peak comes from the wavelet
  transform itself and is unchanged.
- Tests: the GUI-pipeline memory test now compares the memory a 1-stage and a
  5-stage pipeline still hold once they finish, not their peaks. The peaks come
  from different stages (motion correction and denoising), so the test failed
  without any leak once motion correction moved to float32.
- README: list the supported Python versions (3.10-3.13, 3.13 recommended) and
  why 3.14 doesn't install yet.
- Normalization: Apply works on one float64 copy of the movie instead of several.
  With per-pixel baselines (the default) it now peaks at about 3 times the size
  of a float32 movie instead of 8.25 times: about 19 GiB instead of about 49 GiB
  for a 6 GiB movie, which could get the app killed for running out of memory.
  The normalized values are unchanged. The tab's before/after mean and std are
  now summed in float64, so a float32 movie's "before" numbers can change in the
  8th significant digit.
- Normalization: whole-movie baselines ("per-pixel" unchecked) no longer copy the
  movie to float64 either. Apply with them used to peak at about 8.25 times the
  size of a float32 movie (9 times with robuststd); it now peaks at about 3 times
  (3.5 times with mode). The baselines are unchanged, except that a whole-movie
  mean is now summed straight from the movie and can differ in its last bits.
- Movie players: showing a movie no longer takes about 4.5 times its size in extra
  memory. Every player (the Load tab's, which shows each movie as soon as it
  loads, and every Play button) builds its contrast histogram from the means of
  every 30 frames, and roiapp 0.1.0's movieslider computed those from float64
  copies of the whole movie, two at a time plus NaN masks: about 27 GiB on top of
  a 6 GiB movie. orbit now swaps in a version that works a few frames at a time
  and returns the same values.
- Detrending: the field-of-view average trace no longer copies the whole movie to
  float64, nor, with a committed mask, its kept pixels a second time. The
  Detrending tab draws that trace whenever a movie loads and whenever any stage
  commits, so committing a mask on a 6 GiB movie could take the app past 35 GiB.
  The trace, and so the detrending itself, is unchanged.
- Mask: Apply fits the mask on the float64 mean image without a float64 copy of
  the whole movie, so it peaks at about 2 times the size of a float32 movie
  instead of 3. The masks are unchanged.

### 0.1.3

- Source Extraction: the trace plot now redraws when a click replaces the ROI
  preview. It used to keep showing the first preview's trace.
- Correlation auto-threshold: when no threshold in 0.6-0.9 grows a mask (low-SNR
  movies whose local correlation peaks below 0.6), the search falls back to
  0.05-0.59 instead of returning an empty ROI with an all-zero trace. If nothing
  grows at all, the status bar says so and Add ROI stays disabled.

### 0.1.2

- Fix rigid motion correction wrapping content around the frame edges: the Fourier
  sub-pixel shift is circular, so a shifted frame used to pull pixels from the
  opposite border. Frames are now edge-padded by the shift before shifting and
  cropped back, so uncovered borders are filled with the nearest edge values.

### 0.1.1

- Fix the splash screen and header logo not appearing after `pip install orbit-gui`
  -- the image lived outside `src/` and was never included in the published wheels
  or sdist, so it silently vanished on any real install (as opposed to a dev
  checkout, where the file happened to still be reachable).

### 0.1.0

- Initial PyPI release, with cross-platform wheel builds (Linux/macOS/Windows) for
  both optional native C++ extensions.

