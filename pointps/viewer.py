"""Interactive point cloud viewport with selection, brush, and crop box."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QIcon,
    QLinearGradient,
    QPainter,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PyQt5.QtWidgets import QApplication, QWidget

from .camera import Camera, Projection, build_depth_buffer, project_points
from .colors import SELECTED_COLOR, Colorizer
from .icons import app_icon
from .render import array_to_qimage, nice_step, rasterize
from .session import Session
from .theme import (
    ACCENT,
    DANGER,
    MUTED,
    ORANGE,
    TEXT,
    TEXT_SOFT,
    VIEW_BG_BOTTOM,
    VIEW_BG_TOP,
)

TOOL_LABELS = {
    "orbit": "浏览",
    "rect": "框选",
    "lasso": "套索",
    "brush": "笔刷",
    "box": "裁剪盒",
}

_TOOL_HINTS = {
    "orbit": "左键旋转 · 右键平移 · 滚轮缩放 · 双击适应视图",
    "rect": "拖动框选 · Shift 加选 · Alt 减选 · 右键平移",
    "lasso": "拖动绘制套索 · Shift 加选 · Alt 减选 · 右键平移",
    "brush": "左键涂抹选择 · 右键擦除 · [ ] 调整笔刷 · Alt 反向",
    "box": "调整右侧裁剪范围 · 左键旋转视图 · 滚轮缩放",
}


def _fmt(n: int) -> str:
    return f"{int(n):,}"


def _points_in_polygon(x: np.ndarray, y: np.ndarray, polygon: list[QPointF]) -> np.ndarray:
    if len(polygon) < 3 or len(x) == 0:
        return np.zeros(len(x), dtype=bool)
    inside = np.zeros(len(x), dtype=bool)
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i].x(), polygon[i].y()
        xj, yj = polygon[j].x(), polygon[j].y()
        if yj != yi:
            x_at = (xj - xi) * (y - yi) / (yj - yi) + xi
            inside ^= ((yi > y) != (yj > y)) & (x < x_at)
        j = i
    return inside


class PointCloudViewer(QWidget):
    selectionChanged = pyqtSignal()
    statusMessage = pyqtSignal(str)
    deleteRequested = pyqtSignal()
    filesDropped = pyqtSignal(str)
    brushRadiusChanged = pyqtSignal(int)

    def __init__(self, session: Session, parent=None) -> None:
        super().__init__(parent)
        self.session = session
        self.camera = Camera(np.zeros(3))
        self.colorizer = Colorizer()

        self._tool = "orbit"
        self.color_mode = "height"
        self.colormap = "turbo"
        self.point_size = 1
        self.display_budget = 2_000_000
        self.show_grid = True
        self.show_crop_box = False
        self.visible_only = True
        self.brush_radius = 26.0
        self._crop_box: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._dpr = 1.0
        self._navigating = False

        self._render_proj: Optional[Projection] = None
        self._render_depth: Optional[np.ndarray] = None
        self._render_indices: Optional[np.ndarray] = None
        self._render_count = 0
        self._display_index_key: Optional[tuple] = None
        self._display_index_cache = np.zeros(0, dtype=np.int64)
        self._base_image = None
        self._selection_image = None
        self._selection_image_ready = False
        self._full_proj: Optional[Projection] = None
        self._full_visible: Optional[np.ndarray] = None
        self._last_render_total = 0

        self._drag: Optional[dict] = None
        self._mouse_pos: Optional[QPointF] = None
        self._last_modifiers = Qt.NoModifier
        self._icon: QIcon = app_icon()

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self.setAcceptDrops(True)
        self.setCursor(Qt.OpenHandCursor)
        self.setMinimumSize(480, 320)

    # -- public settings ---------------------------------------------------
    @property
    def tool(self) -> str:
        return self._tool

    def set_tool(self, tool: str) -> None:
        if tool not in TOOL_LABELS:
            return
        if self._drag is not None:
            self._drag = None
        self._tool = tool
        if tool == "brush":
            self.setCursor(Qt.BlankCursor)
        elif tool in ("rect", "lasso"):
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.OpenHandCursor)
        self.update()

    def set_color_mode(self, mode: str) -> None:
        if mode == self.color_mode:
            return
        self.color_mode = mode
        self._invalidate_view()

    def set_colormap(self, name: str) -> None:
        if name == self.colormap:
            return
        self.colormap = name
        self._invalidate_view()

    def set_point_size(self, size: int) -> None:
        size = max(1, int(size))
        if size == self.point_size:
            return
        self.point_size = size
        self._invalidate_view()

    def set_display_budget(self, budget: int) -> None:
        budget = max(0, int(budget))
        if budget == self.display_budget:
            return
        self.display_budget = budget
        self._invalidate_view()

    def set_visible_only(self, enabled: bool) -> None:
        if enabled == self.visible_only:
            return
        self.visible_only = bool(enabled)
        self._full_proj = None
        self._full_visible = None

    def set_show_grid(self, enabled: bool) -> None:
        self.show_grid = bool(enabled)
        self.update()

    def set_show_crop_box(self, enabled: bool) -> None:
        self.show_crop_box = bool(enabled)
        self.update()

    def set_brush_radius(self, radius: float) -> None:
        radius = float(np.clip(radius, 4.0, 240.0))
        if abs(radius - self.brush_radius) < 1e-6:
            return
        self.brush_radius = radius
        self.brushRadiusChanged.emit(int(round(radius)))
        self.update()

    def set_crop_box(self, low, high) -> None:
        self._crop_box = (
            np.asarray(low, dtype=np.float64).reshape(3),
            np.asarray(high, dtype=np.float64).reshape(3),
        )
        self.update()

    def set_crop_box_from_bounds(self, inset: float = 0.24) -> None:
        bounds = self.session.cloud.bounds
        if bounds is None:
            self._crop_box = None
        else:
            lo, hi = bounds
            span = hi - lo
            self._crop_box = (lo + span * inset, hi - span * inset)
        self.update()

    def crop_box(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        return self._crop_box

    def fit_view(self, reset_orientation: bool = False) -> None:
        aspect = self.width() / max(self.height(), 1)
        if reset_orientation:
            self.camera.yaw_deg = 40.0
            self.camera.pitch_deg = 30.0
        self.camera.fit(self.session.cloud.bounds, aspect)
        self._navigating = False
        self._invalidate_view()
        self.update()

    def cloud_changed(self) -> None:
        """Called after points were added/removed/moved externally."""
        self.colorizer.invalidate()
        self._invalidate_view()
        self.update()

    def notify_selection_changed(self, *, emit: bool = True, update: bool = True) -> None:
        self._selection_image = None
        self._selection_image_ready = False
        if update:
            self.update()
        if emit:
            self.selectionChanged.emit()

    def point_count(self) -> int:
        return self.session.cloud.count

    # -- cache handling ----------------------------------------------------
    def _screen_size(self) -> tuple[int, int]:
        return (
            max(1, int(round(self.width() * self._dpr))),
            max(1, int(round(self.height() * self._dpr))),
        )

    def _display_cap(self) -> int:
        budget = self.display_budget
        if budget == 0:
            budget = self.session.cloud.count
        if self._navigating:
            budget = min(budget, 900_000)
        return max(1, int(budget))

    def _display_indices(self) -> np.ndarray:
        cloud = self.session.cloud
        n = cloud.count
        cap = self._display_cap()
        key = (id(cloud), cloud.version, n, cap)
        if key == self._display_index_key:
            return self._display_index_cache
        if n <= cap:
            indices = np.arange(n, dtype=np.int64)
        else:
            indices = np.linspace(0, n - 1, cap, dtype=np.int64)
        self._display_index_key = key
        self._display_index_cache = indices
        return indices

    def _effective_point_scale(self) -> int:
        return max(1, int(round(self.point_size * self._dpr)))

    def _invalidate_view(self) -> None:
        self._render_proj = None
        self._render_depth = None
        self._render_indices = None
        self._base_image = None
        self._selection_image = None
        self._selection_image_ready = False
        self._full_proj = None
        self._full_visible = None

    def _invalidate_after_camera(self) -> None:
        self._invalidate_view()
        self.update()

    # -- rendering ---------------------------------------------------------
    def _ensure_render(self) -> None:
        cloud = self.session.cloud
        if self._base_image is not None or cloud.count == 0:
            return
        w, h = self._screen_size()
        indices = self._display_indices()
        points = cloud.points[indices]
        projection = project_points(points, self.camera, w, h)
        depth_buffer, _, visible = build_depth_buffer(projection)
        colors = self.colorizer.colorize(cloud, self.color_mode, self.colormap)[indices]
        image = rasterize(
            projection,
            colors,
            visible,
            w,
            h,
            self._effective_point_scale(),
        )
        self._render_proj = projection
        self._render_depth = depth_buffer
        self._render_indices = indices
        self._render_count = len(indices)
        self._last_render_total = cloud.count
        self._base_image = array_to_qimage(image)

    def _ensure_selection_image(self) -> None:
        if self._selection_image_ready:
            return
        self._selection_image_ready = True
        self._selection_image = None
        cloud = self.session.cloud
        if cloud.count == 0 or not self.session.selection.any():
            return
        selected = np.flatnonzero(self.session.selection)
        cap = max(self._display_cap(), 500_000)
        if len(selected) > cap:
            selected = selected[np.linspace(0, len(selected) - 1, cap, dtype=np.int64)]
        if len(selected) == 0:
            return
        w, h = self._screen_size()
        projection = project_points(cloud.points[selected], self.camera, w, h)
        x = np.floor(projection.sx).astype(np.int64, copy=False)
        y = np.floor(projection.sy).astype(np.int64, copy=False)
        inside = (
            projection.valid
            & (x >= 0)
            & (x < w)
            & (y >= 0)
            & (y < h)
        )
        if self._render_depth is not None and inside.any():
            linear = y[inside] * w + x[inside]
            nearest = self._render_depth[linear]
            inside[inside] = projection.depth[inside] <= nearest + np.maximum(
                np.abs(nearest) * 1e-5, 1e-8
            )
        colors = np.empty((len(selected), 3), dtype=np.uint8)
        colors[:] = SELECTED_COLOR
        image = rasterize(
            projection,
            colors,
            inside,
            w,
            h,
            self._effective_point_scale(),
        )
        self._selection_image = array_to_qimage(image)

    def paintEvent(self, event) -> None:  # noqa: N802
        dpr = float(self.devicePixelRatioF())
        if abs(dpr - self._dpr) > 1e-4:
            self._dpr = dpr
            self._invalidate_view()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.TextAntialiasing, True)

        self._draw_background(painter)
        cloud = self.session.cloud
        if cloud.count == 0:
            if not cloud.source_path and cloud.name in ("未命名点云", "点云"):
                self._draw_welcome(painter)
            else:
                self._draw_empty(painter)
            painter.end()
            return

        self._ensure_render()
        if self.show_grid:
            self._draw_grid(painter)
        if self._base_image is not None:
            painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
            painter.drawImage(
                QRectF(0, 0, self.width(), self.height()),
                self._base_image,
            )
        self._ensure_selection_image()
        if self._selection_image is not None:
            painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
            painter.drawImage(
                QRectF(0, 0, self.width(), self.height()),
                self._selection_image,
            )
        self._draw_crop_box(painter)
        self._draw_interaction(painter)
        self._draw_hud(painter)
        self._draw_axis_gizmo(painter)
        painter.end()

    def _draw_background(self, painter: QPainter) -> None:
        gradient = QLinearGradient(0, 0, 0, self.height())
        gradient.setColorAt(0.0, QColor(VIEW_BG_TOP))
        gradient.setColorAt(1.0, QColor(VIEW_BG_BOTTOM))
        painter.fillRect(self.rect(), gradient)
        glow = QRadialGradient(
            QPointF(self.width() * 0.52, self.height() * 0.42),
            max(self.width(), self.height()) * 0.6,
        )
        glow.setColorAt(0.0, QColor(72, 122, 135, 24))
        glow.setColorAt(1.0, QColor(72, 122, 135, 0))
        painter.fillRect(self.rect(), glow)

    def _draw_welcome(self, painter: QPainter) -> None:
        painter.save()
        center_y = self.height() * 0.39
        icon = self._icon.pixmap(72, 72)
        painter.drawPixmap(
            int(self.width() / 2 - icon.width() / 2),
            int(center_y - 88),
            icon,
        )
        painter.setPen(QColor(TEXT))
        title_font = QFont(self.font())
        title_font.setPointSizeF(20)
        title_font.setWeight(QFont.DemiBold)
        painter.setFont(title_font)
        painter.drawText(
            QRectF(0, center_y, self.width(), 40),
            Qt.AlignHCenter | Qt.AlignTop,
            "拖入点云，开始编辑",
        )
        painter.setPen(QColor(MUTED))
        sub_font = QFont(self.font())
        sub_font.setPointSizeF(10)
        painter.setFont(sub_font)
        painter.drawText(
            QRectF(0, center_y + 44, self.width(), 26),
            Qt.AlignHCenter,
            "PLY / PCD / XYZ / CSV / PTS / NPY / ROS Bag",
        )
        painter.setPen(QColor("#5f7183"))
        hint_font = QFont(self.font())
        hint_font.setPointSizeF(9)
        painter.setFont(hint_font)
        painter.drawText(
            QRectF(0, center_y + 82, self.width(), 24),
            Qt.AlignHCenter,
            "文件 → 打开 ROS Bag，或载入示例场景 (Ctrl+D)",
        )
        painter.restore()

    def _draw_empty(self, painter: QPainter) -> None:
        painter.save()
        painter.setPen(QColor(ORANGE))
        font = QFont(self.font())
        font.setPointSizeF(13)
        font.setWeight(QFont.DemiBold)
        painter.setFont(font)
        painter.drawText(
            QRectF(0, self.height() * 0.38, self.width(), 32),
            Qt.AlignHCenter,
            "点云为空",
        )
        painter.setPen(QColor(MUTED))
        font2 = QFont(self.font())
        font2.setPointSizeF(9.5)
        painter.setFont(font2)
        painter.drawText(
            QRectF(0, self.height() * 0.38 + 38, self.width(), 26),
            Qt.AlignHCenter,
            "按 Ctrl+Z 撤销上一次删除",
        )
        painter.restore()

    def _project_world(self, points: np.ndarray):
        w, h = self._screen_size()
        eye, right, up, forward = self.camera.basis()
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3) - eye
        depth = pts @ forward
        ok = depth > max(self.camera.distance * 1e-7, 1e-9)
        tan_half = math.tan(math.radians(self.camera.fov_deg) * 0.5)
        aspect = w / h
        denom = np.where(ok, depth, 1.0)
        x = pts @ right / (denom * tan_half * aspect)
        y = pts @ up / (denom * tan_half)
        sx = (x * 0.5 + 0.5) * w / self._dpr
        sy = (0.5 - y * 0.5) * h / self._dpr
        return sx, sy, ok

    def _draw_grid(self, painter: QPainter) -> None:
        bounds = self.session.cloud.bounds
        if bounds is None:
            return
        lo, hi = bounds
        extent = float(max(hi[0] - lo[0], hi[1] - lo[1]))
        if extent <= 0:
            return
        step = nice_step(extent, 10)
        half = step * 5
        cx = float((lo[0] + hi[0]) * 0.5)
        cy = float((lo[1] + hi[1]) * 0.5)
        z = float(lo[2]) - max(extent, 1.0) * 0.001
        lines = []
        for i in range(-5, 6):
            lines.append(
                np.array(
                    [[cx + i * step, cy - half, z], [cx + i * step, cy + half, z]],
                    dtype=np.float64,
                )
            )
            lines.append(
                np.array(
                    [[cx - half, cy + i * step, z], [cx + half, cy + i * step, z]],
                    dtype=np.float64,
                )
            )
        painter.save()
        painter.setClipRect(self.rect())
        painter.setPen(QPen(QColor(150, 180, 200, 24), 1.0))
        for seg in lines:
            sx, sy, ok = self._project_world(seg)
            if ok.all():
                painter.drawLine(QPointF(float(sx[0]), float(sy[0])), QPointF(float(sx[1]), float(sy[1])))
        # A subtle center-cross helps orientation.
        painter.setPen(QPen(QColor(88, 214, 186, 45), 1.0))
        center = np.array(
            [[cx - half, cy, z], [cx + half, cy, z], [cx, cy - half, z], [cx, cy + half, z]],
            dtype=np.float64,
        )
        sx, sy, ok = self._project_world(center)
        if ok[0] and ok[1]:
            painter.drawLine(QPointF(float(sx[0]), float(sy[0])), QPointF(float(sx[1]), float(sy[1])))
        if ok[2] and ok[3]:
            painter.drawLine(QPointF(float(sx[2]), float(sy[2])), QPointF(float(sx[3]), float(sy[3])))
        painter.restore()

    def _draw_crop_box(self, painter: QPainter) -> None:
        if not self.show_crop_box or self._crop_box is None:
            return
        lo, hi = self._crop_box
        corners = np.array(
            [
                [lo[0], lo[1], lo[2]],
                [hi[0], lo[1], lo[2]],
                [hi[0], hi[1], lo[2]],
                [lo[0], hi[1], lo[2]],
                [lo[0], lo[1], hi[2]],
                [hi[0], lo[1], hi[2]],
                [hi[0], hi[1], hi[2]],
                [lo[0], hi[1], hi[2]],
            ]
        )
        sx, sy, ok = self._project_world(corners)
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        painter.save()
        painter.setClipRect(self.rect())
        pen = QPen(QColor(88, 214, 186, 210), 1.25, Qt.DashLine, Qt.RoundCap)
        pen.setDashPattern([4.0, 3.5])
        painter.setPen(pen)
        for a, b in edges:
            if ok[a] and ok[b]:
                painter.drawLine(QPointF(float(sx[a]), float(sy[a])), QPointF(float(sx[b]), float(sy[b])))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(88, 214, 186, 160))
        for i in range(8):
            if ok[i]:
                painter.drawEllipse(QPointF(float(sx[i]), float(sy[i])), 1.8, 1.8)
        painter.restore()

    def _draw_interaction(self, painter: QPainter) -> None:
        if self._drag is None:
            if self._tool == "brush" and self._mouse_pos is not None:
                subtract = bool(self._last_modifiers & (Qt.AltModifier | Qt.ControlModifier))
                color = QColor(DANGER if subtract else ACCENT)
                color.setAlpha(220)
                painter.save()
                painter.setPen(QPen(color, 1.3, Qt.DashLine))
                painter.setBrush(QColor(color.red(), color.green(), color.blue(), 18))
                painter.drawEllipse(self._mouse_pos, self.brush_radius, self.brush_radius)
                painter.setPen(QPen(color, 1.2))
                painter.setBrush(color)
                painter.drawEllipse(self._mouse_pos, 1.4, 1.4)
                painter.restore()
            return

        kind = self._drag.get("kind")
        if kind == "rect":
            a = self._drag["start"]
            b = self._drag["current"]
            rect = QRectF(
                min(a.x(), b.x()) / self._dpr,
                min(a.y(), b.y()) / self._dpr,
                abs(b.x() - a.x()) / self._dpr,
                abs(b.y() - a.y()) / self._dpr,
            )
            painter.save()
            painter.setPen(QPen(QColor(88, 214, 186, 220), 1.2, Qt.DashLine))
            painter.setBrush(QColor(88, 214, 186, 24))
            painter.drawRect(rect)
            painter.restore()
        elif kind == "lasso":
            path = [QPointF(p.x() / self._dpr, p.y() / self._dpr) for p in self._drag["points"]]
            if len(path) >= 2:
                poly = QPolygonF(path)
                painter.save()
                painter.setPen(QPen(QColor(88, 214, 186, 230), 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                painter.setBrush(QColor(88, 214, 186, 22))
                painter.drawPolygon(poly)
                if len(path) > 2:
                    painter.setPen(QPen(QColor(88, 214, 186, 90), 1.0, Qt.DashLine))
                    painter.drawLine(path[-1], path[0])
                painter.restore()
        elif kind == "brush":
            a = self._drag.get("last", self._drag["start"])
            b = self._drag["current"]
            subtract = self._drag.get("mode") == "subtract"
            color = QColor(DANGER if subtract else ACCENT)
            painter.save()
            painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 120), 1.1, Qt.DashLine))
            painter.drawLine(
                QPointF(a.x() / self._dpr, a.y() / self._dpr),
                QPointF(b.x() / self._dpr, b.y() / self._dpr),
            )
            painter.setPen(QPen(color, 1.3, Qt.DashLine))
            painter.setBrush(QColor(color.red(), color.green(), color.blue(), 16))
            painter.drawEllipse(
                QPointF(b.x() / self._dpr, b.y() / self._dpr),
                self.brush_radius,
                self.brush_radius,
            )
            painter.restore()

    def _draw_hud(self, painter: QPainter) -> None:
        cloud = self.session.cloud
        if cloud.count == 0:
            return
        painter.save()
        font = QFont(self.font())
        font.setPointSizeF(9.5)
        font.setWeight(QFont.DemiBold)
        painter.setFont(font)
        title_metrics = QFontMetrics(font)
        name = title_metrics.elidedText(cloud.display_name(), Qt.ElideMiddle, 250)
        font2 = QFont(self.font())
        font2.setPointSizeF(8.8)
        painter.setFont(font2)
        metrics = QFontMetrics(font2)
        count_text = f"{_fmt(cloud.count)} 个点"
        if self._render_count and self._render_count < cloud.count:
            count_text += f"  ·  显示 {_fmt(self._render_count)}"
        selected_text = f"已选 {_fmt(self.session.selection_count)} 个点"
        card_w = max(
            title_metrics.horizontalAdvance(name) + 34,
            metrics.horizontalAdvance(count_text) + 30,
            metrics.horizontalAdvance(selected_text) + 30 if self.session.selection.any() else 0,
            210,
        )
        card_h = 54 + (18 if self.session.selection.any() else 0)
        rect = QRectF(18, 16, card_w, card_h)
        painter.setPen(QPen(QColor(50, 67, 82, 160), 1))
        painter.setBrush(QColor(13, 21, 29, 218))
        painter.drawRoundedRect(rect, 8, 8)
        painter.setPen(QColor(TEXT))
        painter.setFont(font)
        painter.drawText(QRectF(32, 24, card_w - 28, 20), Qt.AlignLeft | Qt.AlignVCenter, name)
        painter.setFont(font2)
        painter.setPen(QColor(MUTED))
        painter.drawText(QRectF(32, 46, card_w - 28, 18), Qt.AlignLeft | Qt.AlignVCenter, count_text)
        if self.session.selection.any():
            painter.setPen(QColor(ORANGE))
            painter.drawText(
                QRectF(32, 64, card_w - 28, 18),
                Qt.AlignLeft | Qt.AlignVCenter,
                selected_text,
            )
        painter.restore()

        hint = _TOOL_HINTS.get(self._tool, "")
        painter.save()
        font3 = QFont(self.font())
        font3.setPointSizeF(8.6)
        painter.setFont(font3)
        fm = QFontMetrics(font3)
        available = max(self.width() - int(rect.right()) - 54, 120)
        hint = fm.elidedText(hint, Qt.ElideRight, available)
        hint_w = fm.horizontalAdvance(hint) + 28
        hint_rect = QRectF(self.width() - hint_w - 18, 20, hint_w, 30)
        painter.setPen(QPen(QColor(50, 67, 82, 150), 1))
        painter.setBrush(QColor(13, 21, 29, 190))
        painter.drawRoundedRect(hint_rect, 15, 15)
        painter.setPen(QColor(TEXT_SOFT))
        painter.drawText(hint_rect, Qt.AlignCenter, hint)
        painter.restore()

    def _draw_axis_gizmo(self, painter: QPainter) -> None:
        cx = 50.0
        cy = self.height() - 52.0
        painter.save()
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(11, 18, 25, 170))
        painter.drawEllipse(QPointF(cx, cy), 35, 35)
        axes = [
            (np.array([1.0, 0, 0]), QColor("#ff6f7d"), "X"),
            (np.array([0, 1.0, 0]), QColor("#62dc91"), "Y"),
            (np.array([0, 0, 1.0]), QColor("#66aaff"), "Z"),
        ]
        entries = []
        for axis, color, label in axes:
            dx, dy, _ = self.camera.screen_direction(axis)
            entries.append((dx, dy, color, label))
        entries.sort(key=lambda item: abs(item[0]) + abs(item[1]))
        font = QFont(self.font())
        font.setPointSizeF(7.5)
        font.setWeight(QFont.Bold)
        painter.setFont(font)
        for dx, dy, color, label in entries:
            end = QPointF(cx + dx * 21, cy + dy * 21)
            painter.setPen(QPen(color, 1.8, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(QPointF(cx, cy), end)
            painter.setBrush(color)
            painter.drawEllipse(end, 1.7, 1.7)
            painter.setPen(color)
            label_pos = QPointF(end.x() + dx * 7, end.y() + dy * 7)
            painter.drawText(
                QRectF(label_pos.x() - 6, label_pos.y() - 8, 12, 14),
                Qt.AlignCenter,
                label,
            )
        painter.restore()

    # -- projection for selections ----------------------------------------
    def _ensure_full_projection(self) -> Optional[Projection]:
        cloud = self.session.cloud
        if cloud.count == 0:
            return None
        if self._full_proj is None:
            w, h = self._screen_size()
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                projection = project_points(cloud.points, self.camera, w, h)
                if self.visible_only:
                    _, _, visible = build_depth_buffer(projection)
                    self._full_visible = visible
                else:
                    self._full_visible = None
                self._full_proj = projection
            finally:
                QApplication.restoreOverrideCursor()
        return self._full_proj

    def _selection_mode(self, modifiers) -> str:
        if modifiers & (Qt.AltModifier | Qt.ControlModifier):
            return "subtract"
        if modifiers & Qt.ShiftModifier:
            return "add"
        return "replace"

    def _apply_screen_selection(self, mask: np.ndarray, mode: str) -> None:
        self.session.update_selection(mask, mode)
        self.notify_selection_changed()
        label = {"replace": "选择", "add": "加选", "subtract": "减选"}[mode]
        self.statusMessage.emit(f"{label}：当前选中 {_fmt(self.session.selection_count)} 个点")

    def _select_rect(self, start: QPointF, end: QPointF, mode: str) -> None:
        projection = self._ensure_full_projection()
        if projection is None:
            return
        x0, x1 = sorted((start.x(), end.x()))
        y0, y1 = sorted((start.y(), end.y()))
        inside = (
            projection.valid
            & (projection.sx >= x0)
            & (projection.sx <= x1)
            & (projection.sy >= y0)
            & (projection.sy <= y1)
        )
        if self.visible_only and self._full_visible is not None:
            inside &= self._full_visible
        self._apply_screen_selection(inside, mode)

    def _select_lasso(self, polygon: list[QPointF], mode: str) -> None:
        if len(polygon) < 3:
            self.statusMessage.emit("套索范围太小，未修改选择")
            return
        projection = self._ensure_full_projection()
        if projection is None:
            return
        mask = projection.valid & _points_in_polygon(projection.sx, projection.sy, polygon)
        if self.visible_only and self._full_visible is not None:
            mask &= self._full_visible
        self._apply_screen_selection(mask, mode)

    def _brush_mask(self, p0: QPointF, p1: QPointF, radius: float) -> Optional[np.ndarray]:
        projection = self._ensure_full_projection()
        if projection is None:
            return None
        valid = projection.valid
        if self.visible_only and self._full_visible is not None:
            valid = valid & self._full_visible
        dx = projection.sx - p0.x()
        dy = projection.sy - p0.y()
        vx = p1.x() - p0.x()
        vy = p1.y() - p0.y()
        length2 = vx * vx + vy * vy
        if length2 < 1e-6:
            dist2 = dx * dx + dy * dy
        else:
            t = np.clip((dx * vx + dy * vy) / length2, 0.0, 1.0)
            dist2 = (dx - t * vx) ** 2 + (dy - t * vy) ** 2
        return valid & (dist2 <= radius * radius)

    def _brush_apply(self, p0: QPointF, p1: QPointF, add: bool) -> None:
        radius = self.brush_radius * self._dpr
        mask = self._brush_mask(p0, p1, radius)
        if mask is None:
            return
        if add:
            self.session.selection |= mask
        else:
            self.session.selection &= ~mask
        self.notify_selection_changed()

    # -- mouse / keyboard --------------------------------------------------
    def _physical(self, pos: QPointF) -> QPointF:
        return QPointF(pos.x() * self._dpr, pos.y() * self._dpr)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.setFocus(Qt.MouseFocusReason)
        self._last_modifiers = event.modifiers()
        pos = QPointF(event.pos())
        physical = self._physical(pos)
        self._mouse_pos = pos
        if event.button() == Qt.MiddleButton:
            self._drag = {"kind": "pan", "last": pos, "button": event.button()}
            self._navigating = True
            self.setCursor(Qt.ClosedHandCursor)
            return
        if event.button() == Qt.RightButton:
            if self._tool == "brush" and self.session.cloud.count:
                self._drag = {
                    "kind": "brush",
                    "start": physical,
                    "last": physical,
                    "current": physical,
                    "mode": "subtract",
                }
                self._brush_apply(physical, physical, False)
                return
            self._drag = {"kind": "pan", "last": pos, "button": event.button()}
            self._navigating = True
            self.setCursor(Qt.ClosedHandCursor)
            return
        if event.button() != Qt.LeftButton:
            return

        if self._tool in ("orbit", "box"):
            self._drag = {"kind": "orbit", "last": pos, "button": event.button()}
            self._navigating = True
            self.setCursor(Qt.ClosedHandCursor)
        elif self._tool == "rect":
            self._drag = {
                "kind": "rect",
                "start": physical,
                "current": physical,
            }
        elif self._tool == "lasso":
            self._drag = {"kind": "lasso", "points": [physical]}
        elif self._tool == "brush":
            mode = "subtract" if event.modifiers() & (Qt.AltModifier | Qt.ControlModifier) else "add"
            self._drag = {
                "kind": "brush",
                "start": physical,
                "last": physical,
                "current": physical,
                "mode": mode,
            }
            self._brush_apply(physical, physical, mode == "add")
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = QPointF(event.pos())
        physical = self._physical(pos)
        self._mouse_pos = pos
        self._last_modifiers = event.modifiers()
        if self._drag is None:
            if self._tool == "brush":
                self.update()
            return
        kind = self._drag.get("kind")
        if kind in ("orbit", "pan"):
            last = self._drag["last"]
            dx = pos.x() - last.x()
            dy = pos.y() - last.y()
            self._drag["last"] = pos
            if kind == "orbit":
                self.camera.orbit(dx, dy)
            else:
                self.camera.pan(dx, dy, int(self.height()))
            self._invalidate_after_camera()
        elif kind == "rect":
            self._drag["current"] = physical
            self.update()
        elif kind == "lasso":
            points = self._drag["points"]
            last = points[-1]
            if math.hypot(physical.x() - last.x(), physical.y() - last.y()) >= 2.0 * self._dpr:
                points.append(physical)
            self._drag["current"] = physical
            self.update()
        elif kind == "brush":
            last = self._drag["current"]
            add = self._drag["mode"] == "add"
            self._brush_apply(last, physical, add)
            self._drag["last"] = last
            self._drag["current"] = physical
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag is None:
            return
        kind = self._drag.get("kind")
        self._last_modifiers = event.modifiers()
        physical = self._physical(QPointF(event.pos()))
        if kind in ("orbit", "pan"):
            self._navigating = False
            self._drag = None
            self._invalidate_view()
            self.setCursor(Qt.OpenHandCursor if self._tool in ("orbit", "box") else self.cursor())
            self.update()
            return
        if kind == "rect" and event.button() == Qt.LeftButton:
            start = self._drag["start"]
            end = physical
            self._drag = None
            self.update()
            if abs(end.x() - start.x()) < 4 * self._dpr or abs(end.y() - start.y()) < 4 * self._dpr:
                self.statusMessage.emit("拖动框选一个区域")
                return
            self._select_rect(start, end, self._selection_mode(event.modifiers()))
        elif kind == "lasso" and event.button() == Qt.LeftButton:
            points = self._drag["points"]
            if math.hypot(
                physical.x() - points[-1].x(), physical.y() - points[-1].y()
            ) >= 2.0 * self._dpr:
                points.append(physical)
            self._drag = None
            self.update()
            self._select_lasso(points, self._selection_mode(event.modifiers()))
        elif kind == "brush" and event.button() in (Qt.LeftButton, Qt.RightButton):
            last = self._drag["current"]
            if math.hypot(physical.x() - last.x(), physical.y() - last.y()) > 0.5:
                self._brush_apply(last, physical, self._drag["mode"] == "add")
            self._drag = None
            self.selectionChanged.emit()
            self.update()
        # Synthesize a release for the overwritten gesture, if any.
        if self._tool == "brush":
            self.setCursor(Qt.BlankCursor)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton and self._tool in ("orbit", "box"):
            self.fit_view()

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0:
            return
        steps = delta / 120.0
        if self._tool == "brush" and (event.modifiers() & Qt.ControlModifier):
            self.set_brush_radius(self.brush_radius + steps * 5.0)
            self.statusMessage.emit(f"笔刷半径：{self.brush_radius:.0f} px")
            return
        self.camera.zoom(steps, self.session.cloud.radius)
        self._invalidate_after_camera()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._mouse_pos = None
        self.update()
        super().leaveEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key == Qt.Key_Escape:
            if self._drag is not None:
                self._drag = None
                self.update()
            elif self.session.selection.any():
                self.session.clear_selection()
                self.notify_selection_changed()
                self.statusMessage.emit("已清除选择")
            return
        if key in (Qt.Key_Delete, Qt.Key_Backspace):
            self.deleteRequested.emit()
            return
        if key == Qt.Key_BracketLeft:
            self.set_brush_radius(self.brush_radius - 3.0)
            self.statusMessage.emit(f"笔刷半径：{self.brush_radius:.0f} px")
            return
        if key == Qt.Key_BracketRight:
            self.set_brush_radius(self.brush_radius + 3.0)
            self.statusMessage.emit(f"笔刷半径：{self.brush_radius:.0f} px")
            return
        if key == Qt.Key_F:
            self.fit_view()
            return
        super().keyPressEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        self._invalidate_view()
        super().resizeEvent(event)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        for url in urls:
            if url.isLocalFile():
                path = Path(url.toLocalFile())
                if not path.exists():
                    continue
                if path.is_dir() or path.suffix.lower() in (
                    ".ply", ".pcd", ".xyz", ".txt", ".csv", ".pts", ".npy", ".npz",
                    ".bag", ".db3", ".mcap",
                ):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if not path.exists():
                continue
            if path.is_dir() or path.suffix.lower() in (
                ".ply", ".pcd", ".xyz", ".txt", ".csv", ".pts", ".npy", ".npz",
                ".bag", ".db3", ".mcap",
            ):
                event.acceptProposedAction()
                self.filesDropped.emit(str(path))
                return
        event.ignore()
