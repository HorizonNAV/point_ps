"""Procedural demo scene so the editor can be explored without a file."""
from __future__ import annotations

import numpy as np

from .cloud import PointCloud


def _ground_z(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (
        0.38 * np.sin(x * 0.29) * np.cos(y * 0.24)
        + 0.16 * np.sin((x + y) * 0.63)
        + 0.08 * np.cos(x * 1.7) * np.sin(y * 1.4)
    )


def _jitter(rng: np.random.Generator, n: int, amount: float) -> np.ndarray:
    return rng.normal(0.0, amount, size=(n, 3))


def _ground(rng: np.random.Generator, n: int = 110_000):
    # Slightly denser near the middle.
    xy = rng.uniform(-18.0, 18.0, size=(n, 2))
    z = _ground_z(xy[:, 0], xy[:, 1])
    pts = np.column_stack([xy, z]) + _jitter(rng, n, 0.015)

    noise = (
        0.45
        + 0.25 * np.sin(xy[:, 0] * 0.8 + np.cos(xy[:, 1] * 0.5))
        + 0.12 * rng.normal(size=n)
    )
    base = np.column_stack(
        [
            70 + 28 * noise,
            88 + 30 * noise,
            55 + 22 * noise,
        ]
    )
    dry = np.clip((np.abs(xy[:, 0]) + np.abs(xy[:, 1])) / 30.0, 0, 1)
    base[:, 0] += dry * 28
    base[:, 1] -= dry * 8
    base[:, 2] -= dry * 12
    return pts, np.clip(base, 0, 255)


def _path(rng: np.random.Generator):
    t = rng.uniform(0.0, 1.0, 18_000)
    center_x = -17.0 + 20.0 * t + 1.3 * np.sin(t * 7.0)
    center_y = -14.0 + 15.0 * t + 2.5 * np.cos(t * 4.2)
    tangent_x = 20.0 + 9.1 * np.cos(t * 7.0)
    tangent_y = 15.0 - 10.5 * np.sin(t * 4.2)
    norm = np.hypot(tangent_x, tangent_y)
    side = rng.normal(0.0, 0.55, len(t))
    wobble = rng.normal(0.0, 0.12, len(t))
    x = center_x - tangent_y / norm * side + wobble
    y = center_y + tangent_x / norm * side + wobble
    z = _ground_z(x, y) + 0.035 + rng.normal(0.0, 0.008, len(t))
    pts = np.column_stack([x, y, z])
    shade = rng.uniform(0.7, 1.0, len(t))
    colors = np.column_stack(
        [165 * shade + 16, 148 * shade + 15, 118 * shade + 12]
    )
    return pts, np.clip(colors, 0, 255)


def _walls(rng: np.random.Generator):
    x0, x1, y0, y1 = 1.8, 7.8, 1.2, 6.0
    height = 3.4
    chunks = []
    for n, (ax, ay, bx, by) in (
        (9_000, (x0, y0, x1, y0)),
        (9_000, (x0, y1, x1, y1)),
        (7_000, (x0, y0, x0, y1)),
        (7_000, (x1, y0, x1, y1)),
    ):
        u = rng.uniform(0.0, 1.0, n)
        v = rng.uniform(0.0, 1.0, n)
        x = ax + (bx - ax) * u
        y = ay + (by - ay) * u
        z = v * height
        pts = np.column_stack([x, y, z])
        colors = np.tile(np.array([176.0, 168.0, 151.0]), (n, 1))
        colors *= (0.86 + 0.22 * v)[:, None]
        colors += rng.normal(0, 5.0, (n, 3))
        # Window bands.
        along = max(abs(bx - ax), abs(by - ay))
        horizontal = (x - min(ax, bx)) if ax != bx else (y - min(ay, by))
        window = (
            (horizontal > 1.0)
            & (horizontal < along - 1.0)
            & (z > 1.1)
            & (z < 2.35)
            & (((horizontal % 2.15) < 0.95))
        )
        glass = np.array([58.0, 88.0, 102.0])
        colors[window] = glass + rng.normal(0, 5, (int(window.sum()), 3))
        chunks.append((pts, np.clip(colors, 0, 255)))

    # Gable roof: two sloped planes along X.
    roof_n = 12_000
    u = rng.uniform(0.0, 1.0, roof_n)
    v = rng.uniform(0.0, 1.0, roof_n)
    side = rng.integers(0, 2, roof_n)
    x = x0 - 0.35 + (x1 - x0 + 0.7) * u
    ridge_y = 0.5 * (y0 + y1)
    y = np.where(side == 0, y0 - 0.35 + (ridge_y - y0 + 0.35) * v, ridge_y + (y1 + 0.35 - ridge_y) * v)
    z = height + 1.45 * np.where(side == 0, v, 1.0 - v) + rng.normal(0, 0.01, roof_n)
    pts = np.column_stack([x, y, z])
    shade = rng.uniform(0.8, 1.05, roof_n)
    colors = np.column_stack(
        [112 * shade + 15, 63 * shade + 8, 47 * shade + 8]
    )
    chunks.append((pts, np.clip(colors, 0, 255)))

    # Chimney.
    n = 900
    pts = np.column_stack(
        [
            rng.uniform(6.4, 7.1, n),
            rng.uniform(3.8, 4.5, n),
            rng.uniform(height + 0.3, height + 1.8, n),
        ]
    )
    colors = np.tile(np.array([120.0, 104.0, 91.0]), (n, 1))
    chunks.append((pts, colors))
    return chunks


def _trees(rng: np.random.Generator):
    positions = [
        (-6.5, -3.0, 1.25),
        (-2.0, -8.0, 1.05),
        (-10.0, -9.0, 1.3),
        (11.0, 3.0, 1.15),
        (10.0, -6.0, 1.0),
        (-4.0, 7.5, 1.2),
        (-12.0, 2.0, 1.1),
        (4.0, -12.0, 1.35),
        (13.0, 10.0, 1.25),
        (-14.0, -2.0, 0.95),
        (0.0, 11.0, 1.1),
        (8.0, 12.0, 1.0),
    ]
    chunks = []
    for tx, ty, scale in positions:
        n = int(1150 * scale)
        # Trunk.
        trunk_n = int(260 * scale)
        theta = rng.uniform(0, 2 * np.pi, trunk_n)
        radius = rng.uniform(0.08, 0.20, trunk_n) * scale
        z = rng.uniform(0.0, 2.1 * scale, trunk_n)
        pts = np.column_stack(
            [
                tx + np.cos(theta) * radius,
                ty + np.sin(theta) * radius,
                _ground_z(np.array([tx]), np.array([ty]))[0] + z,
            ]
        )
        colors = np.column_stack(
            [
                rng.uniform(67, 92, trunk_n),
                rng.uniform(48, 66, trunk_n),
                rng.uniform(34, 47, trunk_n),
            ]
        )
        chunks.append((pts, colors))

        # Canopy as a set of ellipsoid shells.
        for _ in range(3):
            cx = tx + rng.normal(0, 0.55 * scale)
            cy = ty + rng.normal(0, 0.55 * scale)
            cz = _ground_z(np.array([tx]), np.array([ty]))[0] + (2.55 + rng.normal(0, 0.35)) * scale
            theta = rng.uniform(0, 2 * np.pi, n)
            phi = np.arccos(rng.uniform(-1, 1, n))
            rr = 1.35 * scale * (0.55 + 0.55 * rng.uniform(0, 1, n) ** 0.45)
            x = cx + rr * np.sin(phi) * np.cos(theta)
            y = cy + rr * np.sin(phi) * np.sin(theta) * 0.9
            z = cz + rr * np.cos(phi) * 0.78
            pts = np.column_stack([x, y, z])
            light = 0.55 + 0.45 * (z - z.min()) / max(np.ptp(z), 1e-3)
            green = rng.uniform(0.75, 1.1, n)
            colors = np.column_stack(
                [
                    34 + 42 * light * green,
                    83 + 74 * light * green,
                    39 + 35 * light * green,
                ]
            )
            chunks.append((pts, np.clip(colors, 0, 255)))
    return chunks


def _pond_and_reeds(rng: np.random.Generator):
    n = 14_000
    r = np.sqrt(rng.uniform(0, 1, n))
    theta = rng.uniform(0, 2 * np.pi, n)
    x = -9.5 + np.cos(theta) * r * 5.2
    y = 8.5 + np.sin(theta) * r * 3.0
    z = -0.22 + rng.normal(0, 0.006, n)
    ripple = 0.5 + 0.5 * np.sin(x * 2.5 + y * 1.7)
    colors = np.column_stack(
        [24 + 16 * ripple, 56 + 35 * ripple, 73 + 38 * ripple]
    )
    chunks = [(np.column_stack([x, y, z]), colors)]

    n = 1_300
    theta = rng.uniform(0, 2 * np.pi, n)
    rr = rng.uniform(0.85, 1.08, n)
    x = -9.5 + np.cos(theta) * rr * 5.2
    y = 8.5 + np.sin(theta) * rr * 3.0
    z = rng.uniform(0.0, 0.9, n)
    pts = np.column_stack([x, y, _ground_z(x, y) + z])
    colors = np.column_stack(
        [
            rng.uniform(67, 96, n),
            rng.uniform(91, 126, n),
            rng.uniform(55, 75, n),
        ]
    )
    chunks.append((pts, colors))
    return chunks


def _rocks(rng: np.random.Generator):
    chunks = []
    for x, y, rx, ry, rz in (
        (-1.5, -11.0, 1.5, 1.0, 0.6),
        (3.0, 9.2, 0.9, 0.7, 0.45),
        (-15.0, 6.5, 1.3, 0.9, 0.55),
        (12.5, -2.0, 0.7, 1.1, 0.4),
    ):
        n = 1600
        theta = rng.uniform(0, 2 * np.pi, n)
        phi = np.arccos(rng.uniform(-1, 1, n))
        rr = rng.uniform(0.7, 1.0, n)
        pts = np.column_stack(
            [
                x + rx * rr * np.sin(phi) * np.cos(theta),
                y + ry * rr * np.sin(phi) * np.sin(theta),
                _ground_z(np.array([x]), np.array([y]))[0]
                + 0.15
                + rz * rr * np.cos(phi) * 0.8,
            ]
        )
        pts[:, 2] = np.maximum(pts[:, 2], _ground_z(pts[:, 0], pts[:, 1]))
        shade = rng.uniform(0.65, 1.0, n)
        colors = np.column_stack(
            [89 * shade + 14, 87 * shade + 14, 80 * shade + 14]
        )
        chunks.append((pts, np.clip(colors, 0, 255)))
    return chunks


def make_demo_cloud(seed: int = 7) -> PointCloud:
    rng = np.random.default_rng(seed)
    chunks = [_ground(rng), _path(rng)]
    chunks += _walls(rng)
    chunks += _trees(rng)
    chunks += _pond_and_reeds(rng)
    chunks += _rocks(rng)
    points = np.concatenate([c[0] for c in chunks], axis=0)
    colors = np.concatenate([c[1] for c in chunks], axis=0)
    order = rng.permutation(len(points))
    return PointCloud(
        points=points[order],
        colors=np.clip(colors[order], 0, 255).astype(np.uint8),
        name="示例场景",
    )
