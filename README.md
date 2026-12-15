# orbit-gui

A GUI for analyzing functional neural optical imaging data (e.g., two-photon calcium or voltage imaging) that
computes and displays validation metrics at every pipeline stage (motion correction, source identification,
demixing, ...), rather than adding them at the end.

## Layout

- `src/orbit/`: the pure-Python algorithms and validation metrics, with no Qt dependency. Every stage and every
  metric is a standalone, unit-tested function (e.g. `orbit.projections.mean_projection`) that the GUI calls rather
  than implements.
- `src/orbitapp/`: the PySide6 GUI. Each pipeline stage has one tab, and the tabs only call `orbit` functions and
  display their results. The design follows the sibling [pyGraFT](https://github.com/adamshch/GraFT-analysis)
  project (an `AppState` plus one tab per stage), and movie playback uses the `MovieSliderWidget` from the
  [roiapp](https://pypi.org/project/roiapp/) distribution.

## Install

```bash
pip install orbit-gui[gui]
```

or, for a development checkout:

```bash
pip install -e ".[test,gui]"
```

`orbit` has an optional native (C++) extension that speeds up the slower per-pixel and per-trace operations (the
local-correlation and mode projections, OASIS deconvolution and the per-pixel Ljung-Box test). It builds
automatically through `setup.py` whenever a C++ compiler is available, and the published PyPI wheels include it.
Without a compiler, `orbit` falls back to pure numpy, so the extension never blocks `pip install`. To rebuild it in
place after editing its `.cpp` source:

```bash
src/orbit/_native/build_native.sh
```

Real-SEUDO's per-cell FISTA solve (an accelerated proximal-gradient solver) has a second optional extension, which
also falls back to pure Python when it is missing. It needs FFTW3 as well as a C++14 compiler and pybind11
(Debian/Ubuntu: `apt-get install libfftw3-dev`). It builds alongside the first extension wherever FFTW3 is found,
including in the PyPI wheels for the platforms where CI could install FFTW3. To rebuild it in place after editing
its `.cpp` source:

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

Each processing tab runs its method in the background and shows the result as a candidate next to the input.
Nothing replaces the active dataset until the candidate is committed, and each commit is recorded in the pipeline
breadcrumb in the header. Movies too large for memory can be loaded memory-mapped, in which case a stage previews
the first 5000 frames and processes the whole movie in chunks on commit.

- **Load**: a movie (TIFF, folder of TIFFs, NPY, HDF5 or MAT; 2-D or volumetric), with a scrubbable movie player.
- **Data Projections**: mean, median, mode, variance, Fano-factor and local-correlation projections, computed on
  demand and cached.
- **Motion Correction**: rigid, patch-based (non-rigid) or PatchWarp (piecewise-affine) registration, with quality
  metrics (mMD, mCM, ECC, singular-value spectrum, spatial PC maps) and a parameter sweep.
- **Mask**: a field-of-view mask from a triangle, Otsu, manual or percentile threshold.
- **Denoising**: temporal or spatial wavelet, Gaussian, median or PCA denoising, with a parameter sweep.
- **Detrending**: a running-percentile or exponential-decay (Huber-fit) baseline removal.
- **Normalization**: centering and normalization by min, median, mean, mode, max or a robust standard deviation.
- **Source Extraction**: click-to-add correlation ROIs, plus PCA-ICA, CNMF, CNMF-E, GraFT and Real-SEUDO.
- **ROI Validation**: per-cell review and classification, with automatic classification and SEUDO
  contamination checks.
- **Save**: saving the pipeline, its output, or a full session that can be reloaded.

## Changelog

### 0.1.4

- Motion Correction: "Compare Methods" runs rigid, patch-based and PatchWarp
  registration on the preview and ranks them by their quality metrics.
  "Sweep Parameters" searches the selected method's parameters and ranks the
  results. Bin width and maximum deviation are now separate settings. The
  report records which ranked candidate was adopted and its score.
- Denoising: a parameter sweep for the selected method, ranked by the gain in
  local correlation and by how white the residual is.
- Lower peak memory: wavelet denoising, the Ljung-Box residual test, mask
  thresholding and CNMF-E noise estimation now process the movie in blocks.
  The residual preview movie is limited to its first 5000 frames, and stale
  preview movies are released.
- Fixes: the CPU usage display measured only the short time since the RAM
  display last refreshed. Axis lengths whose largest prime factor appears more
  than once (e.g. 59x59 = 3481) were not padded to a fast FFT size. 3D GraFT
  now limits its native threads as 2D GraFT does.
- Comments, docstrings and README rewritten in plain language, and the README
  now describes every tab.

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

- Fix the splash screen and header logo not appearing after `pip install orbit-gui`.
  The image was outside `src/`, so it was left out of the published wheels and
  sdist. It only appeared in a development checkout, where the file was still
  reachable.

### 0.1.0

- Initial PyPI release, with cross-platform wheel builds (Linux/macOS/Windows) for
  both optional native C++ extensions.

