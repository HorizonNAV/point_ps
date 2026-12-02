"""Small modal dialogs for transforms and cleanup operations."""
from __future__ import annotations

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .session import Session, make_transform_matrix
from .theme import MUTED, TEXT


def _header(title: str, subtitle: str) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    title_label = QLabel(title)
    title_label.setStyleSheet(f"color: {TEXT}; font-size: 14pt; font-weight: 600;")
    sub = QLabel(subtitle)
    sub.setStyleSheet(f"color: {MUTED}; font-size: 9pt;")
    sub.setWordWrap(True)
    layout.addWidget(title_label)
    layout.addWidget(sub)
    return widget


def _card() -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setProperty("role", "card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(13, 13, 13, 13)
    layout.setSpacing(9)
    return frame, layout


def _double_spin(
    minimum: float,
    maximum: float,
    value: float,
    *,
    decimals: int = 4,
    step: float = 0.1,
    suffix: str = "",
) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(minimum, maximum)
    spin.setDecimals(decimals)
    spin.setSingleStep(step)
    spin.setValue(value)
    spin.setKeyboardTracking(False)
    spin.setGroupSeparatorShown(True)
    if suffix:
        spin.setSuffix(suffix)
    spin.setAlignment(Qt.AlignRight)
    return spin


def _base_dialog(parent, title: str, width: int = 500) -> QDialog:
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setModal(True)
    dialog.setMinimumWidth(width)
    dialog.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
    return dialog


class TransformDialog(QDialog):
    def __init__(self, session: Session, parent=None) -> None:
        super().__init__(parent)
        self.session = session
        self.setWindowTitle("变换点云")
        self.setModal(True)
        self.setMinimumWidth(500)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)

        cloud = session.cloud
        self._selection_count = session.selection_count
        self._cloud_center = cloud.center.copy()
        if self._selection_count:
            selected = cloud.points[session.selection]
            self._selection_center = (selected.min(axis=0) + selected.max(axis=0)) * 0.5
        else:
            self._selection_center = self._cloud_center

        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 18)
        outer.setSpacing(14)
        outer.addWidget(
            _header(
                "变换点云",
                "围绕点云中心进行缩放与旋转，再沿世界坐标轴平移。",
            )
        )

        scope_frame, scope_layout = _card()
        row = QHBoxLayout()
        row.setSpacing(12)
        label = QLabel("作用范围")
        label.setStyleSheet(f"color: {MUTED};")
        self.scope_combo = QComboBox()
        self.scope_combo.addItem("整个点云", False)
        if self._selection_count:
            self.scope_combo.addItem(f"选中的 {self._selection_count:,} 个点", True)
            self.scope_combo.setCurrentIndex(1)
        row.addWidget(label)
        row.addWidget(self.scope_combo, 1)
        scope_layout.addLayout(row)
        self.center_label = QLabel()
        self.center_label.setStyleSheet(f"color: {MUTED}; font-size: 8.5pt;")
        scope_layout.addWidget(self.center_label)
        outer.addWidget(scope_frame)

        form_frame, form_layout = _card()
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(9)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        translate_row = QHBoxLayout()
        translate_row.setSpacing(7)
        self.tx = _double_spin(-1e9, 1e9, 0.0, decimals=4, step=0.1)
        self.ty = _double_spin(-1e9, 1e9, 0.0, decimals=4, step=0.1)
        self.tz = _double_spin(-1e9, 1e9, 0.0, decimals=4, step=0.1)
        for spin, axis in zip((self.tx, self.ty, self.tz), "XYZ"):
            spin.setToolTip(f"{axis} 轴平移")
            translate_row.addWidget(spin)
        wrapper = QWidget()
        wrapper.setLayout(translate_row)
        form.addRow("平移 X / Y / Z", wrapper)

        rotate_row = QHBoxLayout()
        rotate_row.setSpacing(7)
        self.rx = _double_spin(-360.0, 360.0, 0.0, decimals=2, step=5.0, suffix="°")
        self.ry = _double_spin(-360.0, 360.0, 0.0, decimals=2, step=5.0, suffix="°")
        self.rz = _double_spin(-360.0, 360.0, 0.0, decimals=2, step=5.0, suffix="°")
        for spin, axis in zip((self.rx, self.ry, self.rz), "XYZ"):
            spin.setToolTip(f"绕 {axis} 轴旋转")
            rotate_row.addWidget(spin)
        wrapper2 = QWidget()
        wrapper2.setLayout(rotate_row)
        form.addRow("旋转 X / Y / Z", wrapper2)

        self.scale = _double_spin(0.001, 1000.0, 1.0, decimals=3, step=0.05, suffix=" ×")
        form.addRow("统一缩放", self.scale)
        form_layout.addLayout(form)

        hint = QLabel("旋转顺序为 Z → Y → X；缩放与旋转以所选范围的中心为基准。")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {MUTED}; font-size: 8.5pt;")
        form_layout.addWidget(hint)
        outer.addWidget(form_frame)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.Reset
        )
        self.buttons.button(QDialogButtonBox.Ok).setText("应用")
        self.buttons.button(QDialogButtonBox.Ok).setProperty("role", "primary")
        self.buttons.button(QDialogButtonBox.Cancel).setText("取消")
        self.buttons.button(QDialogButtonBox.Reset).setText("归零")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(QDialogButtonBox.Reset).clicked.connect(self._reset)
        outer.addWidget(self.buttons)

        self.scope_combo.currentIndexChanged.connect(self._update_center)
        self._update_center()

    def _update_center(self) -> None:
        center = (
            self._selection_center
            if self.scope_combo.currentData()
            else self._cloud_center
        )
        self.center_label.setText(
            "旋转 / 缩放中心："
            f"({center[0]:,.3f}, {center[1]:,.3f}, {center[2]:,.3f})"
        )

    def _reset(self) -> None:
        for spin in (self.tx, self.ty, self.tz, self.rx, self.ry, self.rz):
            spin.setValue(0.0)
        self.scale.setValue(1.0)

    def result_transform(self) -> tuple[np.ndarray, bool]:
        use_selection = bool(self.scope_combo.currentData())
        center = self._selection_center if use_selection else self._cloud_center
        matrix = make_transform_matrix(
            center,
            translation=(self.tx.value(), self.ty.value(), self.tz.value()),
            rotation_deg=(self.rx.value(), self.ry.value(), self.rz.value()),
            scale=self.scale.value(),
        )
        return matrix, use_selection


class VoxelDialog(QDialog):
    def __init__(self, session: Session, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("体素下采样")
        self.setModal(True)
        self.setMinimumWidth(470)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 18)
        outer.setSpacing(14)
        outer.addWidget(
            _header(
                "体素下采样",
                "将空间划分为规则体素，每个体素只保留一个点，以减少点数。",
            )
        )
        card, card_layout = _card()
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(10)
        default_size = max(session.cloud.radius / 180.0, 1e-6)
        self.size_spin = _double_spin(
            1e-9,
            1e12,
            default_size,
            decimals=6,
            step=max(default_size / 4.0, 1e-6),
        )
        self.size_spin.setSuffix("  单位")
        form.addRow("体素边长", self.size_spin)
        card_layout.addLayout(form)
        info = QLabel(f"当前点云包含 {session.cloud.count:,} 个点。")
        info.setStyleSheet(f"color: {MUTED}; font-size: 8.7pt;")
        card_layout.addWidget(info)
        tip = QLabel("提示：体素越大，保留点越少；可以随时 Ctrl+Z 撤销。")
        tip.setStyleSheet(f"color: {MUTED}; font-size: 8.5pt;")
        tip.setWordWrap(True)
        card_layout.addWidget(tip)
        outer.addWidget(card)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("执行下采样")
        buttons.button(QDialogButtonBox.Ok).setProperty("role", "primary")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    def voxel_size(self) -> float:
        return float(self.size_spin.value())


class OutlierDialog(QDialog):
    def __init__(self, session: Session, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("统计滤波去噪")
        self.setModal(True)
        self.setMinimumWidth(480)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 18)
        outer.setSpacing(14)
        outer.addWidget(
            _header(
                "统计滤波去噪",
                "删除邻域平均距离明显偏大的离群点（与邻域平均距离的均值 + k×标准差比较）。",
            )
        )
        card, card_layout = _card()
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(10)
        self.neighbors = QSpinBox()
        self.neighbors.setRange(3, 500)
        self.neighbors.setValue(20)
        self.neighbors.setAlignment(Qt.AlignRight)
        self.std_ratio = _double_spin(0.1, 10.0, 1.5, decimals=2, step=0.1, suffix=" σ")
        form.addRow("邻域点数 k", self.neighbors)
        form.addRow("标准差倍数", self.std_ratio)
        card_layout.addLayout(form)
        info = QLabel(f"当前点云包含 {session.cloud.count:,} 个点。")
        info.setStyleSheet(f"color: {MUTED}; font-size: 8.7pt;")
        card_layout.addWidget(info)
        tip = QLabel("该操作需要 SciPy；点数很大时可能需要较长时间。")
        tip.setStyleSheet(f"color: {MUTED}; font-size: 8.5pt;")
        tip.setWordWrap(True)
        card_layout.addWidget(tip)
        outer.addWidget(card)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("执行去噪")
        buttons.button(QDialogButtonBox.Ok).setProperty("role", "primary")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    def parameters(self) -> tuple[int, float]:
        return int(self.neighbors.value()), float(self.std_ratio.value())
