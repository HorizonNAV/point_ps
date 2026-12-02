"""Orbit camera and point projection (Z-up world)."""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin, tan
from typing import Optional

import numpy as np

WORLD_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return v.copy()
    return v / n


@dataclass
class Camera:
    target: np.ndarray
    distance: float = 10.0
    yaw_deg: float = 40.0
    pitch_deg: float = 30.0
    fov_deg: float = 45.0

    def __post_init__(self) -> None:
        self.target = np.asarray(self.target, dtype=np.float64).reshape(3)

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return eye, right, up, forward."""
        yaw = radians(self.yaw_deg)
        pitch = radians(np.clip(self.pitch_deg, -89.5, 89.5))
        cp, sp = cos(pitch), sin(pitch)
        direction = np.array(
            [cp * cos(yaw), cp * sin(yaw), sp], dtype=np.float64
        )
        eye = self.target + direction * max(self.distance, 1e-9)
        forward = -direction
        right = normalize(np.cross(forward, WORLD_UP))
        if np.linalg.norm(right) < 1e-8:
            right = np.array([1.0, 0.0, 0.0])
        up = normalize(np.cross(right, forward))
        return eye, right, up, forward

    def clone(self) -> "Camera":
        return Camera(
            target=self.target.copy(),
            distance=self.distance,
            yaw_deg=self.yaw_deg,
            pitch_deg=self.pitch_deg,
            fov_deg=self.fov_deg,
        )

    def fit(self, bounds: Optional[tuple[np.ndarray, np.ndarray]], aspect: float = 1.5) -> None:
        if bounds is None:
            self.target = np.zeros(3)
            self.distance = 10.0
            return
        lo, hi = bounds
        self.target = (lo + hi) * 0.5
        radius = max(float(np.linalg.norm(hi - lo)) * 0.5, 1e-3)
        aspect = max(float(aspect), 1e-3)
        vfov = radians(self.fov_deg)
        tan_half = tan(vfov * 0.5)
        yaw = radians(self.yaw_deg)
        pitch = radians(self.pitch_deg)
        cp, sp = cos(pitch), sin(pitch)
        direction = np.array([cp * cos(yaw), cp * sin(yaw), sp], dtype=np.float64)
        forward = -direction
        right = normalize(np.cross(forward, WORLD_UP))
        up = normalize(np.cross(right, forward))

        corners = np.array(
            [
                [x, y, z]
                for x in (lo[0], hi[0])
                for y in (lo[1], hi[1])
                for z in (lo[2], hi[2])
            ],
            dtype=np.float64,
        )
        relative = corners - self.target
        x = relative @ right
        y = relative @ up
        along = relative @ direction
        # Keep the point cloud inside 90% of the narrower screen dimension.
        margin = 0.90
        required = np.maximum(
            along + np.abs(x) / (tan_half * aspect * margin),
            along + np.abs(y) / (tan_half * margin),
        )
        distance = float(required.max())
        if not np.isfinite(distance) or distance <= 0:
            distance = radius / max(tan_half, 1e-4) * 1.1
        self.distance = max(distance * 1.03, radius * 1e-5, 1e-6)

    def orbit(self, dx: float, dy: float) -> None:
        self.yaw_deg = (self.yaw_deg - dx * 0.32) % 360.0
        self.pitch_deg = float(np.clip(self.pitch_deg + dy * 0.28, -89.0, 89.0))

    def pan(self, dx: float, dy: float, viewport_height: int) -> None:
        if viewport_height <= 0:
            return
        _, right, up, _ = self.basis()
        units_per_pixel = (
            2.0 * self.distance * tan(radians(self.fov_deg) * 0.5) / viewport_height
        )
        self.target = self.target - right * dx * units_per_pixel + up * dy * units_per_pixel

    def zoom(self, steps: float, scene_radius: float = 1.0) -> None:
        factor = float(np.exp(-steps * 0.12))
        lo = max(scene_radius * 1e-5, 1e-9)
        hi = max(scene_radius * 200.0, 1.0)
        self.distance = float(np.clip(self.distance * factor, lo, hi))

    def screen_direction(self, axis: np.ndarray) -> tuple[float, float, float]:
        """Project a world direction to screen (x, y, depth) for the axis gizmo."""
        _, right, up, forward = self.basis()
        axis = np.asarray(axis, dtype=np.float64)
        return (
            float(np.dot(axis, right)),
            -float(np.dot(axis, up)),
            float(np.dot(axis, forward)),
        )


@dataclass
class Projection:
    width: int
    height: int
    sx: np.ndarray
    sy: np.ndarray
    depth: np.ndarray
    valid: np.ndarray
    camera: Camera

    def pixel_coords(self) -> tuple[np.ndarray, np.ndarray]:
        return np.floor(self.sx).astype(np.int64), np.floor(self.sy).astype(np.int64)


def project_points(points: np.ndarray, camera: Camera, width: int, height: int) -> Projection:
    """Perspective projection into pixel coordinates.

    Coordinates are returned in physical pixels.  Points closer than a small
    fraction of the camera distance are marked invalid to avoid singular
    projections.
    """
    width = max(int(width), 1)
    height = max(int(height), 1)
    n = int(points.shape[0])
    eye, right, up, forward = camera.basis()
    sx = np.empty(n, dtype=np.float32)
    sy = np.empty(n, dtype=np.float32)
    depth = np.empty(n, dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    if n == 0:
        return Projection(width, height, sx, sy, depth, valid, camera.clone())

    # Process in chunks to limit peak memory for very large clouds.
    tan_half = tan(radians(camera.fov_deg) * 0.5)
    aspect = width / height
    near = max(camera.distance * 1e-7, 1e-9)
    chunk = 2_000_000
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        block = np.asarray(points[start:stop], dtype=np.float64) - eye
        x = block @ right
        y = block @ up
        z = block @ forward
        ok = z > near
        denom = np.where(ok, z, 1.0)
        xn = x / (denom * tan_half * aspect)
        yn = y / (denom * tan_half)
        sx[start:stop] = (xn * 0.5 + 0.5) * width
        sy[start:stop] = (0.5 - yn * 0.5) * height
        depth[start:stop] = z
        finite = np.isfinite(sx[start:stop]) & np.isfinite(sy[start:stop])
        valid[start:stop] = ok & finite
    sx[~valid] = -1e9
    sy[~valid] = -1e9
    depth[~valid] = 0.0
    return Projection(width, height, sx, sy, depth, valid, camera.clone())


def build_depth_buffer(projection: Projection) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a full-resolution z-buffer and visibility mask.

    Returns ``(buffer, linear_indices, visible)`` where ``buffer`` is a flat
    float32 image of the nearest depth at each pixel.  Points outside the
    viewport are not visible.
    """
    w, h = projection.width, projection.height
    x = np.floor(projection.sx).astype(np.int64, copy=False)
    y = np.floor(projection.sy).astype(np.int64, copy=False)
    inside = (
        projection.valid
        & (x >= 0)
        & (x < w)
        & (y >= 0)
        & (y < h)
    )
    # np.floor -> int conversion can overflow for inf; only index valid points.
    linear = np.zeros_like(x)
    if inside.any():
        linear[inside] = y[inside] * w + x[inside]
    depth_buffer = np.full(w * h, np.inf, dtype=np.float32)
    if inside.any():
        np.minimum.at(depth_buffer, linear[inside], projection.depth[inside])
    visible = np.zeros_like(inside)
    if inside.any():
        nearest = depth_buffer[linear[inside]]
        visible[inside] = projection.depth[inside] <= nearest + np.maximum(
            np.abs(nearest) * 1e-5, 1e-8
        )
    return depth_buffer, linear, visible
