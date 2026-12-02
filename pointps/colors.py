"""Colormaps and per-point color assignment."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .cloud import PointCloud

SELECTED_COLOR = np.array([255, 177, 84], dtype=np.uint8)
UNIFORM_COLOR = np.array([191, 202, 214], dtype=np.uint8)

_COLOR_STOPS = {
    "turbo": [
        "#30123b", "#4145ab", "#4675ed", "#39a2fc", "#1bcfd4", "#24eca6",
        "#61fc6c", "#a4fc3b", "#d1e834", "#f3c63a", "#fe9b2d", "#f36315",
        "#e34a33", "#b52f22", "#7a0403",
    ],
    "viridis": [
        "#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89",
        "#35b779", "#6ece58", "#b5de2b", "#fde725",
    ],
    "magma": [
        "#000004", "#1b0c41", "#4a0c6b", "#781c6d", "#a52c60", "#cf4446",
        "#ed6925", "#fb9b06", "#f7d13d", "#fcfdbf",
    ],
    "gray": ["#171b20", "#dde5ee"],
}

COLORMAP_LABELS = {
    "turbo": "Turbo",
    "viridis": "Viridis",
    "magma": "Magma",
    "gray": "灰阶",
}


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def _build_lut(stops: list[str], size: int = 256) -> np.ndarray:
    anchors = np.array([_hex_to_rgb(s) for s in stops], dtype=np.float64)
    x_old = np.linspace(0.0, 1.0, len(anchors))
    x_new = np.linspace(0.0, 1.0, size)
    channels = [np.interp(x_new, x_old, anchors[:, i]) for i in range(3)]
    return np.clip(np.rint(np.column_stack(channels)), 0, 255).astype(np.uint8)


_LUTS = {name: _build_lut(stops) for name, stops in _COLOR_STOPS.items()}


def get_lut(name: str) -> np.ndarray:
    return _LUTS.get(name, _LUTS["turbo"])


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return np.zeros(0, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(len(values), dtype=np.float32)
    sample = values[finite]
    if len(sample) > 200_000:
        sample = sample[:: max(1, len(sample) // 200_000)]
    lo, hi = np.percentile(sample, [2.0, 98.0])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        lo = float(np.nanmin(sample))
        hi = float(np.nanmax(sample))
    if hi - lo < 1e-12:
        return np.full(len(values), 0.5, dtype=np.float32)
    norm = (values - lo) / (hi - lo)
    return np.clip(np.nan_to_num(norm, nan=0.0, posinf=1.0, neginf=0.0), 0, 1).astype(
        np.float32
    )


def apply_lut(norm: np.ndarray, lut: np.ndarray) -> np.ndarray:
    indices = np.clip((norm * 255.0).astype(np.int32), 0, 255)
    return lut[indices]


class Colorizer:
    """Tiny cache for full-cloud RGB arrays."""

    def __init__(self) -> None:
        self._key: Optional[tuple] = None
        self._colors: Optional[np.ndarray] = None

    def invalidate(self) -> None:
        self._key = None
        self._colors = None

    def colorize(
        self,
        cloud: PointCloud,
        mode: str = "height",
        colormap: str = "turbo",
    ) -> np.ndarray:
        if mode == "intensity" and not cloud.has_intensity:
            mode = "height"
        if mode == "rgb" and not cloud.has_colors:
            mode = "uniform"
        key = (id(cloud), cloud.version, cloud.count, mode, colormap)
        if self._key == key and self._colors is not None:
            return self._colors

        n = cloud.count
        if n == 0:
            colors = np.zeros((0, 3), dtype=np.uint8)
        elif mode == "rgb":
            colors = np.ascontiguousarray(cloud.colors, dtype=np.uint8)
        elif mode == "uniform":
            colors = np.empty((n, 3), dtype=np.uint8)
            colors[:] = UNIFORM_COLOR
        elif mode == "intensity":
            lut = get_lut(colormap)
            colors = apply_lut(_normalize(cloud.intensity), lut)
        else:
            lut = get_lut(colormap)
            colors = apply_lut(_normalize(cloud.points[:, 2]), lut)
        colors = np.ascontiguousarray(colors)
        self._key = key
        self._colors = colors
        return colors
