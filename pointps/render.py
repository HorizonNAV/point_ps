"""Software point rasterization (numpy) and QImage conversion."""
from __future__ import annotations

import math

import numpy as np
from PyQt5.QtGui import QImage

from .camera import Projection


def pack_rgb(colors: np.ndarray) -> np.ndarray:
    colors = np.ascontiguousarray(colors, dtype=np.uint8)
    packed = np.full(len(colors), 0xFF000000, dtype=np.uint32)
    packed |= colors[:, 0].astype(np.uint32) << 16
    packed |= colors[:, 1].astype(np.uint32) << 8
    packed |= colors[:, 2].astype(np.uint32)
    return packed


def rasterize(
    projection: Projection,
    colors: np.ndarray,
    include: np.ndarray,
    width: int,
    height: int,
    point_scale: int = 1,
) -> np.ndarray:
    """Rasterize points into an ARGB32 uint32 buffer at reduced resolution.

    ``include`` is a boolean mask over all points.  The caller is responsible
    for depth visibility.  ``point_scale`` > 1 lowers the internal resolution,
    which makes points appear larger when the image is scaled up.
    """
    width = max(int(width), 1)
    height = max(int(height), 1)
    scale = max(int(point_scale), 1)
    out_w = max(1, int(math.ceil(width / scale)))
    out_h = max(1, int(math.ceil(height / scale)))
    image = np.zeros(out_w * out_h, dtype=np.uint32)
    indices = np.flatnonzero(include)
    if indices.size == 0:
        return image.reshape(out_h, out_w)

    sx = projection.sx[indices]
    sy = projection.sy[indices]
    x = np.floor(sx / scale).astype(np.int64, copy=False)
    y = np.floor(sy / scale).astype(np.int64, copy=False)
    inside = (x >= 0) & (x < out_w) & (y >= 0) & (y < out_h)
    if not inside.any():
        return image.reshape(out_h, out_w)
    x = x[inside]
    y = y[inside]
    packed = pack_rgb(colors[indices[inside]])
    image[y * out_w + x] = packed
    return image.reshape(out_h, out_w)


def array_to_qimage(buffer: np.ndarray) -> QImage:
    """Copy an (H, W) uint32 ARGB buffer into a QImage."""
    h, w = buffer.shape
    contiguous = np.ascontiguousarray(buffer, dtype=np.uint32)
    image = QImage(
        contiguous.data,
        w,
        h,
        w * 4,
        QImage.Format_ARGB32,
    )
    return image.copy()


def nice_step(extent: float, target_lines: int = 10) -> float:
    """A 1/2/5 × 10^n grid spacing close to ``extent / target_lines``."""
    if not np.isfinite(extent) or extent <= 0:
        return 1.0
    raw = extent / max(target_lines, 1)
    magnitude = 10.0 ** math.floor(math.log10(raw))
    residual = raw / magnitude
    if residual < 1.5:
        return magnitude
    if residual < 3.5:
        return 2.0 * magnitude
    if residual < 7.5:
        return 5.0 * magnitude
    return 10.0 * magnitude
