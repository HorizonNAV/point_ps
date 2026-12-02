"""Editing session: point cloud, selection, and undoable commands."""
from __future__ import annotations

from math import cos, radians, sin
from typing import Optional

import numpy as np

from .cloud import PointCloud


class Command:
    label = "编辑"

    def redo(self, session: "Session") -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def undo(self, session: "Session") -> None:  # pragma: no cover - interface
        raise NotImplementedError


class RemovePointsCommand(Command):
    """Remove a fixed set of positions, keeping everything needed to restore."""

    def __init__(
        self,
        session: "Session",
        positions: np.ndarray,
        label: str,
    ) -> None:
        cloud = session.cloud
        self.positions = np.asarray(positions, dtype=np.int64).copy()
        self.points = cloud.points[self.positions].copy()
        self.colors = None if cloud.colors is None else cloud.colors[self.positions].copy()
        self.intensity = (
            None if cloud.intensity is None else cloud.intensity[self.positions].copy()
        )
        self.was_selected = session.selection[self.positions].copy()
        self.label = label

    def redo(self, session: "Session") -> None:
        n = session.cloud.count
        keep = np.ones(n, dtype=bool)
        if len(self.positions):
            keep[self.positions] = False
        cloud = session.cloud
        cloud.replace_arrays(
            cloud.points[keep],
            None if cloud.colors is None else cloud.colors[keep],
            None if cloud.intensity is None else cloud.intensity[keep],
        )
        session.selection = session.selection[keep]

    def undo(self, session: "Session") -> None:
        cloud = session.cloud
        current_n = cloud.count
        removed_n = len(self.positions)
        total_n = current_n + removed_n
        keep = np.ones(total_n, dtype=bool)
        if removed_n:
            keep[self.positions] = False

        points = np.empty((total_n, 3), dtype=np.float64)
        points[keep] = cloud.points
        points[self.positions] = self.points

        if cloud.colors is not None or self.colors is not None:
            if cloud.colors is None:
                colors = np.full((total_n, 3), 255, dtype=np.uint8)
                colors[keep] = 255
            else:
                colors = np.empty((total_n, 3), dtype=np.uint8)
                colors[keep] = cloud.colors
            if self.colors is not None:
                colors[self.positions] = self.colors
            else:
                colors[self.positions] = 255
        else:
            colors = None

        if cloud.intensity is not None or self.intensity is not None:
            if cloud.intensity is None:
                intensity = np.zeros(total_n, dtype=np.float32)
            else:
                intensity = np.empty(total_n, dtype=np.float32)
                intensity[keep] = cloud.intensity
            if self.intensity is not None:
                intensity[self.positions] = self.intensity
            else:
                intensity[self.positions] = 0.0
        else:
            intensity = None

        selection = np.zeros(total_n, dtype=bool)
        selection[keep] = session.selection
        selection[self.positions] = self.was_selected
        cloud.replace_arrays(points, colors, intensity)
        session.selection = selection


class TransformPointsCommand(Command):
    def __init__(
        self,
        session: "Session",
        indices: Optional[np.ndarray],
        matrix: np.ndarray,
        label: str,
    ) -> None:
        self.indices = None if indices is None else np.asarray(indices, dtype=np.int64).copy()
        self.matrix = np.asarray(matrix, dtype=np.float64)
        self.inverse = np.linalg.inv(self.matrix)
        self.label = label

    def _apply(self, session: "Session", matrix: np.ndarray) -> None:
        cloud = session.cloud
        linear = matrix[:3, :3]
        offset = matrix[:3, 3]
        if self.indices is None:
            cloud.replace_arrays(
                cloud.points @ linear.T + offset,
                cloud.colors,
                cloud.intensity,
            )
        else:
            pts = cloud.points[self.indices]
            cloud.points[self.indices] = pts @ linear.T + offset
            cloud.version += 1

    def redo(self, session: "Session") -> None:
        self._apply(session, self.matrix)

    def undo(self, session: "Session") -> None:
        self._apply(session, self.inverse)


def make_transform_matrix(
    center: np.ndarray,
    translation=(0.0, 0.0, 0.0),
    rotation_deg=(0.0, 0.0, 0.0),
    scale: float = 1.0,
) -> np.ndarray:
    """Build a transform that scales, rotates (Z*Y*X) and translates.

    Rotation and scaling are around ``center``; translation is applied last.
    """
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("缩放必须大于 0")
    center = np.asarray(center, dtype=np.float64).reshape(3)
    rx, ry, rz = (radians(v) for v in rotation_deg)
    cx, sx = cos(rx), sin(rx)
    cy, sy = cos(ry), sin(ry)
    cz, sz = cos(rz), sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)

    to_origin = np.eye(4)
    to_origin[:3, 3] = -center
    from_origin = np.eye(4)
    from_origin[:3, 3] = center
    rotate = np.eye(4)
    rotate[:3, :3] = Rz @ Ry @ Rx
    scale_m = np.eye(4)
    scale_m[:3, :3] *= float(scale)
    translate = np.eye(4)
    translate[:3, 3] = np.asarray(translation, dtype=np.float64)
    return translate @ from_origin @ rotate @ scale_m @ to_origin


class Session:
    """Mutable editing state with linear undo/redo."""

    MAX_UNDO = 50

    def __init__(self, cloud: Optional[PointCloud] = None) -> None:
        self.cloud = cloud if cloud is not None else PointCloud(np.zeros((0, 3)))
        self.selection = np.zeros(self.cloud.count, dtype=bool)
        self.undo_stack: list[Command] = []
        self.redo_stack: list[Command] = []
        self.dirty = False

    # -- lifecycle ---------------------------------------------------------
    def set_cloud(self, cloud: PointCloud, *, dirty: bool = False) -> None:
        self.cloud = cloud
        self.selection = np.zeros(cloud.count, dtype=bool)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.dirty = dirty

    def mark_saved(self) -> None:
        self.dirty = False

    @property
    def selection_count(self) -> int:
        return int(self.selection.sum())

    @property
    def can_undo(self) -> bool:
        return bool(self.undo_stack)

    @property
    def can_redo(self) -> bool:
        return bool(self.redo_stack)

    @property
    def next_undo_label(self) -> str:
        return self.undo_stack[-1].label if self.undo_stack else ""

    @property
    def next_redo_label(self) -> str:
        return self.redo_stack[-1].label if self.redo_stack else ""

    # -- selection ---------------------------------------------------------
    def _validate_selection(self, mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        if len(mask) != self.cloud.count:
            raise ValueError("选择掩码与点数不一致")
        return mask

    def set_selection(self, mask: np.ndarray) -> None:
        self.selection = self._validate_selection(mask).copy()

    def update_selection(self, mask: np.ndarray, mode: str = "replace") -> None:
        mask = self._validate_selection(mask)
        if mode == "add":
            self.selection |= mask
        elif mode == "subtract":
            self.selection &= ~mask
        elif mode == "toggle":
            self.selection ^= mask
        else:
            self.selection = mask.copy()

    def clear_selection(self) -> None:
        self.selection[:] = False

    def invert_selection(self) -> None:
        self.selection = ~self.selection

    def select_all(self) -> None:
        self.selection[:] = True

    # -- commands ----------------------------------------------------------
    def _run(self, command: Command) -> None:
        command.redo(self)
        self.undo_stack.append(command)
        if len(self.undo_stack) > self.MAX_UNDO:
            del self.undo_stack[0]
        self.redo_stack.clear()
        self.dirty = True

    def undo(self) -> Optional[str]:
        if not self.undo_stack:
            return None
        command = self.undo_stack.pop()
        command.undo(self)
        self.redo_stack.append(command)
        self.dirty = True
        return command.label

    def redo(self) -> Optional[str]:
        if not self.redo_stack:
            return None
        command = self.redo_stack.pop()
        command.redo(self)
        self.undo_stack.append(command)
        self.dirty = True
        return command.label

    def _remove_positions(self, positions: np.ndarray, label: str) -> bool:
        positions = np.asarray(positions, dtype=np.int64).reshape(-1)
        if len(positions) == 0:
            return False
        if positions.min() < 0 or positions.max() >= self.cloud.count:
            raise ValueError("无效的点索引")
        command = RemovePointsCommand(self, positions, label)
        self._run(command)
        return True

    def remove_mask(self, mask: np.ndarray, label: str = "删除点") -> bool:
        mask = self._validate_selection(mask)
        return self._remove_positions(np.flatnonzero(mask), label)

    def delete_selection(self) -> bool:
        if not self.selection.any():
            return False
        count = self.selection_count
        return self._remove_positions(
            np.flatnonzero(self.selection), f"删除 {count:,} 个点"
        )

    def keep_selection(self) -> bool:
        if not self.selection.any():
            return False
        total = self.cloud.count
        selected = int(self.selection.sum())
        removed = total - selected
        return self._remove_positions(
            np.flatnonzero(~self.selection),
            f"仅保留 {selected:,} 个点（删除 {removed:,} 个）",
        )

    def crop_box(
        self,
        low,
        high,
        *,
        keep_inside: bool = True,
    ) -> bool:
        low = np.asarray(low, dtype=np.float64).reshape(3)
        high = np.asarray(high, dtype=np.float64).reshape(3)
        if np.any(low > high):
            raise ValueError("裁剪盒的最小值必须小于最大值")
        pts = self.cloud.points
        inside = np.all((pts >= low) & (pts <= high), axis=1)
        remove = ~inside if keep_inside else inside
        removed = int(remove.sum())
        action = "保留盒内" if keep_inside else "删除盒内"
        return self.remove_mask(remove, f"{action}（删除 {removed:,} 个点）")

    def apply_transform(
        self,
        matrix: np.ndarray,
        *,
        use_selection: bool = False,
        label: str = "变换点云",
    ) -> None:
        indices = None
        if use_selection:
            if not self.selection.any():
                raise ValueError("当前没有选中的点")
            indices = np.flatnonzero(self.selection)
            label = f"{label}（{len(indices):,} 个点）"
        command = TransformPointsCommand(self, indices, matrix, label)
        self._run(command)

    def voxel_downsample(self, voxel_size: float) -> bool:
        if not np.isfinite(voxel_size) or voxel_size <= 0:
            raise ValueError("体素大小必须大于 0")
        n = self.cloud.count
        if n < 2:
            return False
        origin = self.cloud.points.min(axis=0)
        keys = np.floor((self.cloud.points - origin) / float(voxel_size)).astype(np.int64)
        _, first = np.unique(keys, axis=0, return_index=True)
        keep = np.zeros(n, dtype=bool)
        keep[first] = True
        removed = int((~keep).sum())
        if removed == 0:
            return False
        return self._remove_positions(
            np.flatnonzero(~keep), f"体素下采样（删除 {removed:,} 个点）"
        )

    def remove_statistical_outliers(self, neighbors: int = 20, std_ratio: float = 1.5) -> bool:
        try:
            from scipy.spatial import cKDTree
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "统计滤波需要 SciPy。请运行：pip install scipy"
            ) from exc
        n = self.cloud.count
        if n <= 2:
            return False
        k = max(1, min(int(neighbors), n - 1))
        tree = cKDTree(self.cloud.points)
        distances, _ = tree.query(self.cloud.points, k=k + 1, workers=-1)
        distances = np.atleast_2d(distances)
        mean_distance = distances[:, 1:].mean(axis=1)
        threshold = float(mean_distance.mean() + max(0.0, std_ratio) * mean_distance.std())
        remove = mean_distance > threshold
        removed = int(remove.sum())
        if removed == 0:
            return False
        return self._remove_positions(
            np.flatnonzero(remove),
            f"去噪（删除 {removed:,} 个点）",
        )

    def selected_cloud(self) -> PointCloud:
        if not self.selection.any():
            raise ValueError("当前没有选中的点")
        cloud = self.cloud.subset(np.flatnonzero(self.selection))
        cloud.name = (self.cloud.display_name() or "点云") + "_选中"
        cloud.source_path = None
        return cloud
