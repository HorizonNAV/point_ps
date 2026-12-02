"""Point cloud data model."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class PointCloud:
    """A point cloud with optional per-point RGB and intensity attributes.

    Coordinates are kept in float64 so that large survey coordinates remain
    usable.  Colors are always uint8 (0..255).  ``version`` is bumped whenever
    the arrays are replaced or edited; caches can use it as a key.
    """

    points: np.ndarray
    colors: Optional[np.ndarray] = None
    intensity: Optional[np.ndarray] = None
    name: str = "未命名点云"
    source_path: Optional[str] = None
    version: int = field(default=0, init=False)
    _bounds_cache: Optional[tuple[np.ndarray, np.ndarray]] = field(
        default=None, init=False, repr=False
    )
    _bounds_cache_version: int = field(default=-1, init=False, repr=False)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError("点坐标必须是 N×3 数组")

        if self.colors is not None:
            colors = np.asarray(self.colors)
            if colors.ndim != 2 or colors.shape[1] not in (3, 4):
                raise ValueError("颜色必须是 N×3 或 N×4 数组")
            if colors.shape[0] != self.points.shape[0]:
                raise ValueError("颜色数量与点数不一致")
            self.colors = np.ascontiguousarray(colors[:, :3], dtype=np.uint8)

        if self.intensity is not None:
            intensity = np.asarray(self.intensity, dtype=np.float32).reshape(-1)
            if intensity.shape[0] != self.points.shape[0]:
                raise ValueError("强度数量与点数不一致")
            self.intensity = intensity

    @property
    def count(self) -> int:
        return int(self.points.shape[0])

    @property
    def has_colors(self) -> bool:
        return self.colors is not None and self.count > 0

    @property
    def has_intensity(self) -> bool:
        return self.intensity is not None and self.count > 0

    @property
    def bounds(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Return (minimum, maximum) or ``None`` for an empty cloud."""
        if self._bounds_cache_version == self.version:
            return self._bounds_cache
        if self.count == 0:
            self._bounds_cache = None
            self._bounds_cache_version = self.version
            return None
        finite = np.isfinite(self.points).all(axis=1)
        if not finite.any():
            self._bounds_cache = None
        else:
            pts = self.points[finite]
            self._bounds_cache = (pts.min(axis=0), pts.max(axis=0))
        self._bounds_cache_version = self.version
        return self._bounds_cache

    @property
    def center(self) -> np.ndarray:
        bounds = self.bounds
        if bounds is None:
            return np.zeros(3, dtype=np.float64)
        return (bounds[0] + bounds[1]) * 0.5

    @property
    def radius(self) -> float:
        bounds = self.bounds
        if bounds is None:
            return 1.0
        return max(float(np.linalg.norm(bounds[1] - bounds[0]) * 0.5), 1e-6)

    def subset(self, indices) -> "PointCloud":
        """Create an independent copy containing only ``indices``."""
        idx = np.asarray(indices)
        return PointCloud(
            points=self.points[idx].copy(),
            colors=None if self.colors is None else self.colors[idx].copy(),
            intensity=None if self.intensity is None else self.intensity[idx].copy(),
            name=self.name,
            source_path=self.source_path,
        )

    def replace_arrays(self, points, colors, intensity) -> None:
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        self.colors = (
            None
            if colors is None
            else np.ascontiguousarray(colors, dtype=np.uint8)
        )
        self.intensity = (
            None
            if intensity is None
            else np.ascontiguousarray(intensity, dtype=np.float32)
        )
        self.version += 1

    def dropped_invalid_points(self) -> int:
        """Remove non-finite coordinates and matching attributes in place."""
        valid = np.isfinite(self.points).all(axis=1)
        removed = int((~valid).sum())
        if removed:
            self.replace_arrays(
                self.points[valid],
                None if self.colors is None else self.colors[valid],
                None if self.intensity is None else self.intensity[valid],
            )
        return removed

    def display_name(self) -> str:
        if self.source_path:
            return Path(self.source_path).name
        return self.name
