"""CPU volume rendering for a (Z, Y, X) intensity volume. It does not use
OpenGL, so it works headless and over X forwarding. The Data Projections
tab uses it to show a volumetric movie's time projection as a 3D view the
user can rotate by dragging (see orbitapp.widgets.volume_view).

Two modes, both after rotating the volume into view:

- ``"mip"``: maximum-intensity projection along the view ray.
- ``"composite"``: emission-absorption compositing. Each voxel's opacity
  rises with its intensity (``intensity**gamma * density``, clipped to
  [0, 1]), so near-zero voxels are transparent and bright structure is
  opaque.

``render_volume`` returns a single-channel (n, n) float image in [0, 1].
The caller applies a colormap, so orbit does not need matplotlib (an
optional dependency).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import affine_transform


def downsample_volume(vol: np.ndarray, target_max_axis: int = 200) -> np.ndarray:
    """Mean-pools ``vol`` by an integer factor per axis so each axis is
    about ``target_max_axis`` voxels or fewer. Rendering cost grows with
    the cube of the working size, so axes of several hundred voxels must
    be reduced first. Returns float32. When every factor is 1 the volume
    is only converted to float32, without pooling."""
    factors = [max(1, round(n / target_max_axis)) for n in vol.shape]
    if all(f == 1 for f in factors):
        return np.asarray(vol, dtype=np.float32)
    z, y, x = (n // f * f for n, f in zip(vol.shape, factors))
    fz, fy, fx = factors
    trimmed = np.asarray(vol[:z, :y, :x], dtype=np.float32)
    return trimmed.reshape(z // fz, fz, y // fy, fy, x // fx, fx).mean(axis=(1, 3, 5))


def normalize_volume(vol: np.ndarray, high_percentile: float = 99.5) -> np.ndarray:
    """Divides ``vol`` by its ``high_percentile`` value and clips to
    [0, 1] (so the brightest tail saturates). The opacity function then
    gets the same input range whatever the movie's dtype or intensity
    range."""
    vol = np.ascontiguousarray(vol, dtype=np.float32)
    hi = float(np.percentile(vol, high_percentile))
    return np.clip(vol / max(hi, 1e-6), 0.0, 1.0)


def _rotation_matrix(az_deg: float, el_deg: float) -> np.ndarray:
    az, el = np.radians(az_deg), np.radians(el_deg)
    rz = np.array([[np.cos(az), -np.sin(az), 0.0], [np.sin(az), np.cos(az), 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(el), -np.sin(el)], [0.0, np.sin(el), np.cos(el)]])
    return rx @ rz


def render_volume(
    vol01: np.ndarray,
    az_deg: float,
    el_deg: float,
    *,
    gamma: float = 1.6,
    density: float = 3.0,
    mode: str = "composite",
    order: int = 1,
    box_scale: float = 1.15,
) -> np.ndarray:
    """``vol01``: (Z, Y, X) float in [0, 1]. Rotates it by azimuth and
    elevation (degrees) into an n x n x n cube and projects along the
    cube's first axis. Returns an (n, n) float image scaled so its maximum
    is 1.

    ``box_scale`` sets the cube side relative to the longest volume axis.
    Values above about 1.7 fit every rotation with no corner clipping but
    cost more. The default accepts a little clipping at extreme angles for
    speed. ``order=0`` (nearest neighbor) is the fast path for a drag
    preview, and ``order=1`` (trilinear) is for the final render."""
    n = int(round(box_scale * max(vol01.shape)))
    center_in = 0.5 * (np.asarray(vol01.shape) - 1.0)
    center_out = 0.5 * (n - 1.0)
    matrix = _rotation_matrix(az_deg, el_deg)
    offset = center_in - matrix @ np.full(3, center_out)
    resampled = np.clip(
        affine_transform(vol01, matrix, offset=offset, output_shape=(n, n, n), order=order, mode="constant", cval=0.0),
        0.0, 1.0,
    )

    if mode == "mip":
        proj = resampled.max(axis=0)
    else:  # emission-absorption, vectorized front to back over the first axis
        alpha = np.clip(resampled**gamma * density, 0.0, 1.0)
        transmittance = np.empty_like(alpha)
        transmittance[0] = 1.0
        np.cumprod(1.0 - alpha[:-1], axis=0, out=transmittance[1:])
        proj = (transmittance * alpha * resampled).sum(axis=0)

    return proj / max(float(proj.max()), 1e-6)
