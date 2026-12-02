"""Small line icons drawn with QPainter (no external assets)."""
from __future__ import annotations

import math

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from .theme import ACCENT, TEXT_SOFT


def _arrow_head(p: QPainter, tip: QPointF, direction: QPointF, size: float = 3.6) -> None:
    length = math.hypot(direction.x(), direction.y())
    if length < 1e-6:
        return
    ux, uy = direction.x() / length, direction.y() / length
    left = QPointF(tip.x() - ux * size - uy * size * 0.65, tip.y() - uy * size + ux * size * 0.65)
    right = QPointF(tip.x() - ux * size + uy * size * 0.65, tip.y() - uy * size - ux * size * 0.65)
    p.drawLine(tip, left)
    p.drawLine(tip, right)


def make_icon(kind: str, color: str = TEXT_SOFT) -> QIcon:
    logical = 24
    dpr = 2
    pm = QPixmap(logical * dpr, logical * dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.scale(dpr, dpr)
    qcolor = QColor(color)
    pen = QPen(qcolor, 1.7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)

    if kind == "open":
        path = QPainterPath()
        path.moveTo(3.0, 7.0)
        path.lineTo(9.5, 7.0)
        path.lineTo(11.4, 9.2)
        path.lineTo(21.0, 9.2)
        path.lineTo(21.0, 19.0)
        path.lineTo(3.0, 19.0)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(3.3, 10.5), QPointF(20.7, 10.5))
    elif kind == "save":
        p.drawLine(QPointF(12, 3.5), QPointF(12, 14.5))
        p.drawLine(QPointF(8.2, 10.8), QPointF(12, 14.6))
        p.drawLine(QPointF(15.8, 10.8), QPointF(12, 14.6))
        p.drawLine(QPointF(4.5, 15.5), QPointF(4.5, 19.5))
        p.drawLine(QPointF(4.5, 19.5), QPointF(19.5, 19.5))
        p.drawLine(QPointF(19.5, 19.5), QPointF(19.5, 15.5))
    elif kind == "orbit":
        path = QPainterPath()
        path.moveTo(12.0, 3.0)
        path.lineTo(20.0, 7.2)
        path.lineTo(20.0, 16.2)
        path.lineTo(12.0, 20.5)
        path.lineTo(4.0, 16.2)
        path.lineTo(4.0, 7.2)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(4.0, 7.2), QPointF(12.0, 11.6))
        p.drawLine(QPointF(20.0, 7.2), QPointF(12.0, 11.6))
        p.drawLine(QPointF(12.0, 11.6), QPointF(12.0, 20.5))
    elif kind == "rect":
        dashed = QPen(qcolor, 1.6, Qt.DashLine, Qt.RoundCap)
        dashed.setDashPattern([3.0, 2.4])
        p.setPen(dashed)
        p.drawRect(QRectF(3.5, 5.5, 17.0, 13.0))
        p.setPen(QPen(qcolor, 1.8))
        p.setBrush(qcolor)
        for x, y in ((3.5, 5.5), (20.5, 5.5), (3.5, 18.5), (20.5, 18.5)):
            p.drawEllipse(QPointF(x, y), 1.35, 1.35)
        p.setBrush(Qt.NoBrush)
    elif kind == "lasso":
        path = QPainterPath()
        path.moveTo(11.5, 5.0)
        path.cubicTo(17.8, 3.0, 21.8, 8.2, 18.4, 12.3)
        path.cubicTo(15.0, 16.4, 6.0, 16.8, 4.8, 11.7)
        path.cubicTo(4.0, 8.3, 7.5, 5.4, 12.0, 5.6)
        p.drawPath(path)
        p.drawLine(QPointF(5.2, 15.4), QPointF(4.1, 19.8))
        p.setBrush(qcolor)
        p.drawEllipse(QPointF(4.0, 20.2), 1.3, 1.3)
        p.setBrush(Qt.NoBrush)
    elif kind == "brush":
        p.setPen(QPen(qcolor, 2.1, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawLine(QPointF(17.0, 4.0), QPointF(11.0, 10.0))
        body = QPainterPath()
        body.moveTo(11.8, 8.3)
        body.lineTo(15.2, 11.7)
        body.lineTo(10.0, 16.8)
        body.lineTo(6.6, 13.4)
        body.closeSubpath()
        p.drawPath(body)
        p.setPen(QPen(qcolor, 1.4))
        p.drawLine(QPointF(6.6, 13.4), QPointF(4.0, 19.7))
        p.drawLine(QPointF(7.4, 15.7), QPointF(5.2, 20.0))
        p.drawLine(QPointF(8.8, 16.4), QPointF(6.8, 20.4))
    elif kind == "crop":
        p.drawLine(QPointF(7.0, 3.0), QPointF(7.0, 17.0))
        p.drawLine(QPointF(7.0, 17.0), QPointF(21.0, 17.0))
        p.drawLine(QPointF(3.0, 7.0), QPointF(17.0, 7.0))
        p.drawLine(QPointF(17.0, 7.0), QPointF(17.0, 21.0))
    elif kind == "undo":
        path = QPainterPath()
        path.moveTo(5.0, 8.5)
        path.lineTo(5.0, 14.0)
        path.quadTo(5.0, 18.0, 9.0, 18.0)
        path.lineTo(16.0, 18.0)
        path.quadTo(20.5, 18.0, 20.5, 13.8)
        path.quadTo(20.5, 9.6, 16.0, 9.6)
        path.lineTo(9.5, 9.6)
        p.drawPath(path)
        _arrow_head(p, QPointF(5.0, 8.5), QPointF(0.0, -1.0), 4.0)
    elif kind == "redo":
        path = QPainterPath()
        path.moveTo(19.0, 8.5)
        path.lineTo(19.0, 14.0)
        path.quadTo(19.0, 18.0, 15.0, 18.0)
        path.lineTo(8.0, 18.0)
        path.quadTo(3.5, 18.0, 3.5, 13.8)
        path.quadTo(3.5, 9.6, 8.0, 9.6)
        path.lineTo(14.5, 9.6)
        p.drawPath(path)
        _arrow_head(p, QPointF(19.0, 8.5), QPointF(0.0, -1.0), 4.0)
    elif kind == "fit":
        p.drawLine(QPointF(4.0, 9.0), QPointF(4.0, 5.0))
        p.drawLine(QPointF(4.0, 5.0), QPointF(8.0, 5.0))
        p.drawLine(QPointF(16.0, 5.0), QPointF(20.0, 5.0))
        p.drawLine(QPointF(20.0, 5.0), QPointF(20.0, 9.0))
        p.drawLine(QPointF(20.0, 15.0), QPointF(20.0, 19.0))
        p.drawLine(QPointF(20.0, 19.0), QPointF(16.0, 19.0))
        p.drawLine(QPointF(8.0, 19.0), QPointF(4.0, 19.0))
        p.drawLine(QPointF(4.0, 19.0), QPointF(4.0, 15.0))
        p.setBrush(qcolor)
        p.drawEllipse(QPointF(12.0, 12.0), 1.25, 1.25)
        p.setBrush(Qt.NoBrush)
    elif kind == "delete":
        p.drawLine(QPointF(4.5, 7.0), QPointF(19.5, 7.0))
        p.drawLine(QPointF(9.0, 7.0), QPointF(9.5, 4.5))
        p.drawLine(QPointF(9.5, 4.5), QPointF(14.5, 4.5))
        p.drawLine(QPointF(14.5, 4.5), QPointF(15.0, 7.0))
        body = QPainterPath()
        body.moveTo(6.2, 7.0)
        body.lineTo(7.2, 20.0)
        body.lineTo(16.8, 20.0)
        body.lineTo(17.8, 7.0)
        p.drawPath(body)
        p.drawLine(QPointF(10.0, 10.5), QPointF(10.3, 16.8))
        p.drawLine(QPointF(14.0, 10.5), QPointF(13.7, 16.8))
    elif kind == "transform":
        p.drawLine(QPointF(12.0, 3.5), QPointF(12.0, 20.5))
        p.drawLine(QPointF(3.5, 12.0), QPointF(20.5, 12.0))
        _arrow_head(p, QPointF(12.0, 3.5), QPointF(0.0, -1.0), 3.4)
        _arrow_head(p, QPointF(12.0, 20.5), QPointF(0.0, 1.0), 3.4)
        _arrow_head(p, QPointF(3.5, 12.0), QPointF(-1.0, 0.0), 3.4)
        _arrow_head(p, QPointF(20.5, 12.0), QPointF(1.0, 0.0), 3.4)
    elif kind == "voxel":
        for ox, oy in ((0.0, 0.0), (8.5, 0.0), (0.0, 8.5), (8.5, 8.5)):
            p.drawRect(QRectF(3.0 + ox, 3.0 + oy, 6.0, 6.0))
            p.drawLine(QPointF(3.0 + ox, 6.0 + oy), QPointF(9.0 + ox, 6.0 + oy))
    elif kind == "denoise":
        p.setBrush(qcolor)
        for x, y, r in (
            (5.5, 9.0, 1.1),
            (10.0, 18.0, 1.0),
            (7.0, 15.0, 0.85),
            (15.5, 20.0, 0.9),
            (4.5, 18.0, 0.8),
        ):
            p.drawEllipse(QPointF(x, y), r, r)
        p.setBrush(Qt.NoBrush)
        p.drawLine(QPointF(15.0, 4.5), QPointF(15.0, 11.5))
        p.drawLine(QPointF(11.5, 8.0), QPointF(18.5, 8.0))
        p.drawLine(QPointF(20.0, 13.5), QPointF(20.0, 17.5))
        p.drawLine(QPointF(18.0, 15.5), QPointF(22.0, 15.5))
    elif kind == "export":
        p.drawLine(QPointF(12.0, 16.5), QPointF(12.0, 4.0))
        p.drawLine(QPointF(8.0, 8.0), QPointF(12.0, 4.0))
        p.drawLine(QPointF(16.0, 8.0), QPointF(12.0, 4.0))
        p.drawLine(QPointF(4.5, 15.0), QPointF(4.5, 20.0))
        p.drawLine(QPointF(4.5, 20.0), QPointF(19.5, 20.0))
        p.drawLine(QPointF(19.5, 20.0), QPointF(19.5, 15.0))
    elif kind == "bag":
        p.drawEllipse(QRectF(4.0, 3.5, 16.0, 5.0))
        path = QPainterPath()
        path.moveTo(4.0, 6.0)
        path.lineTo(4.0, 18.0)
        path.cubicTo(4.0, 20.0, 8.0, 21.0, 12.0, 21.0)
        path.cubicTo(16.0, 21.0, 20.0, 20.0, 20.0, 18.0)
        path.lineTo(20.0, 6.0)
        p.drawPath(path)
        p.drawLine(QPointF(4.0, 12.0), QPointF(20.0, 12.0))
        p.drawLine(QPointF(4.0, 17.5), QPointF(20.0, 17.5))
    elif kind == "prev":
        p.drawLine(QPointF(5.0, 4.5), QPointF(5.0, 19.5))
        triangle = QPainterPath()
        triangle.moveTo(19.0, 4.5)
        triangle.lineTo(8.0, 12.0)
        triangle.lineTo(19.0, 19.5)
        triangle.closeSubpath()
        p.drawPath(triangle)
    elif kind == "next":
        p.drawLine(QPointF(19.0, 4.5), QPointF(19.0, 19.5))
        triangle = QPainterPath()
        triangle.moveTo(5.0, 4.5)
        triangle.lineTo(16.0, 12.0)
        triangle.lineTo(5.0, 19.5)
        triangle.closeSubpath()
        p.drawPath(triangle)
    elif kind == "play":
        triangle = QPainterPath()
        triangle.moveTo(7.0, 4.0)
        triangle.lineTo(19.5, 12.0)
        triangle.lineTo(7.0, 20.0)
        triangle.closeSubpath()
        p.setBrush(qcolor)
        p.drawPath(triangle)
        p.setBrush(Qt.NoBrush)
    elif kind == "pause":
        p.setBrush(qcolor)
        p.drawRoundedRect(QRectF(6.5, 4.5, 3.5, 15.0), 1.0, 1.0)
        p.drawRoundedRect(QRectF(14.0, 4.5, 3.5, 15.0), 1.0, 1.0)
        p.setBrush(Qt.NoBrush)
    elif kind == "topic":
        path = QPainterPath()
        path.moveTo(4.0, 5.0)
        path.lineTo(20.0, 5.0)
        path.lineTo(20.0, 16.0)
        path.lineTo(12.0, 16.0)
        path.lineTo(8.0, 20.0)
        path.lineTo(8.0, 16.0)
        path.lineTo(4.0, 16.0)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(8.0, 9.5), QPointF(16.0, 9.5))
        p.drawLine(QPointF(8.0, 12.5), QPointF(14.0, 12.5))
    elif kind == "demo":
        path = QPainterPath()
        path.moveTo(12.0, 3.0)
        path.lineTo(14.3, 9.7)
        path.lineTo(21.0, 12.0)
        path.lineTo(14.3, 14.3)
        path.lineTo(12.0, 21.0)
        path.lineTo(9.7, 14.3)
        path.lineTo(3.0, 12.0)
        path.lineTo(9.7, 9.7)
        path.closeSubpath()
        p.drawPath(path)
    elif kind == "app":
        path = QPainterPath()
        path.moveTo(12.0, 2.5)
        path.lineTo(21.0, 7.0)
        path.lineTo(21.0, 17.0)
        path.lineTo(12.0, 21.5)
        path.lineTo(3.0, 17.0)
        path.lineTo(3.0, 7.0)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(3.0, 7.0), QPointF(12.0, 11.8))
        p.drawLine(QPointF(21.0, 7.0), QPointF(12.0, 11.8))
        p.drawLine(QPointF(12.0, 11.8), QPointF(12.0, 21.5))
    else:
        p.drawEllipse(QRectF(5, 5, 14, 14))
    p.end()
    return QIcon(pm)


def app_icon() -> QIcon:
    return make_icon("app", ACCENT)
