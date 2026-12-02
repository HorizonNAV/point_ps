"""Right-hand inspector / operations panel."""
from __future__ import annotations

from typing import Optional

import numpy as np
from PyQt5.QtCore import QSize, Qt, pyqtSignal
from PyQt5.QtGui import QFontMetrics
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .cloud import PointCloud
from .icons import make_icon
from .theme import ACCENT, DANGER, MUTED, ORANGE, TEXT, TEXT_SOFT


def _fmt_count(n: int) -> str:
    return f"{int(n):,}"


def _coord_decimals(extent: float) -> int:
    if not np.isfinite(extent) or extent <= 0:
        return 4
    if extent < 0.01:
        return 6
    if extent < 1.0:
        return 5
    if extent < 100.0:
        return 3
    return 2


def _fmt_coord(value: float, decimals: int) -> str:
    return f"{value:,.{decimals}f}"


def _section_header(title: str, subtitle: str | None = None) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(3)
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(8)
    bar = QFrame()
    bar.setFixedSize(3, 15)
    bar.setStyleSheet(f"background: {ACCENT}; border-radius: 1px;")
    label = QLabel(title)
    label.setProperty("role", "section")
    row.addWidget(bar)
    row.addWidget(label)
    row.addStretch(1)
    layout.addLayout(row)
    if subtitle:
        sub = QLabel(subtitle)
        sub.setProperty("role", "muted")
        sub.setWordWrap(True)
        sub.setContentsMargins(11, 0, 0, 0)
        layout.addWidget(sub)
    return widget


def _hline() -> QFrame:
    line = QFrame()
    line.setFixedHeight(1)
    line.setStyleSheet("background: #1c2835;")
    return line


class Sidebar(QWidget):
    requestDelete = pyqtSignal()
    requestKeep = pyqtSignal()
    requestInvert = pyqtSignal()
    requestClear = pyqtSignal()
    keepInsideRequested = pyqtSignal(object, object)
    removeInsideRequested = pyqtSignal(object, object)
    cropBoxChanged = pyqtSignal(object, object)
    cropFitRequested = pyqtSignal()
    cropFullRequested = pyqtSignal()
    transformRequested = pyqtSignal()
    downsampleRequested = pyqtSignal()
    denoiseRequested = pyqtSignal()
    colorModeChanged = pyqtSignal(str)
    colormapChanged = pyqtSignal(str)
    pointSizeChanged = pyqtSignal(int)
    budgetChanged = pyqtSignal(int)
    brushRadiusChanged = pyqtSignal(int)
    visibleOnlyChanged = pyqtSignal(bool)
    gridChanged = pyqtSignal(bool)
    cropBoxVisibleChanged = pyqtSignal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._cloud: Optional[PointCloud] = None
        self._bounds: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._syncing = False
        self._decimals = 3

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        content = QWidget()
        self.scroll.setWidget(content)
        outer.addWidget(self.scroll)

        layout = QVBoxLayout(content)
        layout.setContentsMargins(16, 14, 16, 20)
        layout.setSpacing(13)

        # -- overview ------------------------------------------------------
        layout.addWidget(_section_header("点云概览"))
        overview = QFrame()
        overview.setProperty("role", "card")
        ov = QVBoxLayout(overview)
        ov.setContentsMargins(12, 11, 12, 11)
        ov.setSpacing(5)
        self.file_label = QLabel("尚未载入点云")
        self.file_label.setStyleSheet(f"color: {TEXT}; font-weight: 600;")
        self.file_label.setWordWrap(False)
        self.file_label.setToolTip("")
        ov.addWidget(self.file_label)
        count_row = QHBoxLayout()
        count_row.setSpacing(6)
        self.count_label = QLabel("0")
        self.count_label.setProperty("role", "stat")
        count_unit = QLabel("个点")
        count_unit.setProperty("role", "muted")
        count_row.addWidget(self.count_label)
        count_row.addWidget(count_unit, 0, Qt.AlignBottom)
        count_row.addStretch(1)
        self.selection_badge = QLabel("未选择")
        self.selection_badge.setStyleSheet(f"color: {ORANGE}; font-weight: 600;")
        count_row.addWidget(self.selection_badge)
        ov.addLayout(count_row)

        bounds_grid = QGridLayout()
        bounds_grid.setContentsMargins(0, 3, 0, 0)
        bounds_grid.setHorizontalSpacing(7)
        bounds_grid.setVerticalSpacing(2)
        self.bound_labels = {}
        for row, axis in enumerate("XYZ"):
            axis_label = QLabel(axis)
            axis_label.setStyleSheet(f"color: {MUTED}; font-weight: 600; font-size: 8.5pt;")
            value_label = QLabel("—")
            value_label.setProperty("role", "value")
            value_label.setStyleSheet("font-family: monospace; font-size: 8.5pt;")
            bounds_grid.addWidget(axis_label, row, 0)
            bounds_grid.addWidget(value_label, row, 1)
            self.bound_labels[axis] = value_label
        ov.addLayout(bounds_grid)
        layout.addWidget(overview)

        # -- selection -----------------------------------------------------
        layout.addWidget(
            _section_header(
                "选择与清理",
                "框选、套索或笔刷选中点后，可删除或仅保留选中部分。",
            )
        )
        selection_card = QFrame()
        selection_card.setProperty("role", "card")
        sl = QVBoxLayout(selection_card)
        sl.setContentsMargins(11, 11, 11, 11)
        sl.setSpacing(8)
        self.selection_count_label = QLabel("当前未选择点")
        self.selection_count_label.setStyleSheet(f"color: {TEXT_SOFT};")
        sl.addWidget(self.selection_count_label)
        grid = QGridLayout()
        grid.setHorizontalSpacing(7)
        grid.setVerticalSpacing(7)
        self.delete_btn = QPushButton("删除选中")
        self.delete_btn.setProperty("role", "danger")
        self.keep_btn = QPushButton("仅保留选中")
        self.keep_btn.setProperty("role", "primary")
        self.invert_btn = QPushButton("反选")
        self.clear_btn = QPushButton("清除选择")
        for i, button in enumerate((self.delete_btn, self.keep_btn, self.invert_btn, self.clear_btn)):
            button.setIcon(make_icon("delete" if i == 0 else "crop" if i == 1 else "rect", TEXT_SOFT))
            button.setIconSize(QSize(16, 16))
            grid.addWidget(button, i // 2, i % 2)
        sl.addLayout(grid)
        hint = QLabel("Shift 加选 · Alt / Ctrl 减选 · Del 删除")
        hint.setProperty("role", "muted")
        hint.setWordWrap(True)
        sl.addWidget(hint)
        layout.addWidget(selection_card)
        layout.addWidget(_hline())

        # -- crop box ------------------------------------------------------
        layout.addWidget(
            _section_header(
                "轴对齐裁剪盒",
                "设置 X / Y / Z 范围，直观裁剪盒会显示在视图中。",
            )
        )
        crop_card = QFrame()
        crop_card.setProperty("role", "card")
        cl = QVBoxLayout(crop_card)
        cl.setContentsMargins(11, 11, 11, 11)
        cl.setSpacing(8)

        header = QGridLayout()
        header.setContentsMargins(27, 0, 0, 0)
        min_label = QLabel("最小")
        max_label = QLabel("最大")
        for label in (min_label, max_label):
            label.setStyleSheet(f"color: {MUTED}; font-size: 8pt;")
        header.addWidget(min_label, 0, 0)
        header.addWidget(max_label, 0, 1)
        cl.addLayout(header)

        crop_grid = QGridLayout()
        crop_grid.setHorizontalSpacing(6)
        crop_grid.setVerticalSpacing(6)
        crop_grid.setColumnMinimumWidth(0, 20)
        self.crop_spins: dict[str, tuple[QDoubleSpinBox, QDoubleSpinBox]] = {}
        axis_colors = {"X": "#ff7a84", "Y": "#68df96", "Z": "#6aaaff"}
        for row, axis in enumerate("XYZ"):
            axis_label = QLabel(axis)
            axis_label.setStyleSheet(
                f"color: {axis_colors[axis]}; font-weight: 700; font-size: 8.5pt;"
            )
            lo = self._make_spin()
            hi = self._make_spin()
            self.crop_spins[axis] = (lo, hi)
            crop_grid.addWidget(axis_label, row, 0)
            crop_grid.addWidget(lo, row, 1)
            crop_grid.addWidget(hi, row, 2)
        crop_grid.setColumnStretch(1, 1)
        crop_grid.setColumnStretch(2, 1)
        cl.addLayout(crop_grid)

        self.crop_warning = QLabel("最小值不能大于最大值")
        self.crop_warning.setStyleSheet(f"color: {DANGER}; font-size: 8.5pt;")
        self.crop_warning.hide()
        cl.addWidget(self.crop_warning)

        range_row = QHBoxLayout()
        range_row.setSpacing(6)
        self.reset_crop_btn = QPushButton("重置框")
        self.reset_crop_btn.setProperty("role", "ghost")
        self.full_crop_btn = QPushButton("全范围")
        self.full_crop_btn.setProperty("role", "ghost")
        range_row.addWidget(self.reset_crop_btn)
        range_row.addWidget(self.full_crop_btn)
        cl.addLayout(range_row)

        crop_buttons = QHBoxLayout()
        crop_buttons.setSpacing(6)
        self.keep_inside_btn = QPushButton("保留盒内")
        self.keep_inside_btn.setProperty("role", "primary")
        self.remove_inside_btn = QPushButton("删除盒内")
        self.remove_inside_btn.setProperty("role", "danger")
        crop_buttons.addWidget(self.keep_inside_btn)
        crop_buttons.addWidget(self.remove_inside_btn)
        cl.addLayout(crop_buttons)
        self.crop_card = crop_card
        layout.addWidget(crop_card)
        layout.addWidget(_hline())

        # -- edit ----------------------------------------------------------
        layout.addWidget(
            _section_header("编辑工具", "所有修改均支持撤销与重做。")
        )
        edit_card = QFrame()
        edit_card.setProperty("role", "card")
        el = QVBoxLayout(edit_card)
        el.setContentsMargins(11, 11, 11, 11)
        el.setSpacing(7)
        self.transform_btn = QPushButton("变换点云…")
        self.transform_btn.setIcon(make_icon("transform", TEXT_SOFT))
        self.voxel_btn = QPushButton("体素下采样…")
        self.voxel_btn.setIcon(make_icon("voxel", TEXT_SOFT))
        self.denoise_btn = QPushButton("统计滤波去噪…")
        self.denoise_btn.setIcon(make_icon("denoise", TEXT_SOFT))
        for button in (self.transform_btn, self.voxel_btn, self.denoise_btn):
            button.setStyleSheet("text-align: left; padding-left: 12px;")
            el.addWidget(button)
        layout.addWidget(edit_card)
        layout.addWidget(_hline())

        # -- display -------------------------------------------------------
        layout.addWidget(_section_header("显示"))
        display_card = QFrame()
        display_card.setProperty("role", "card")
        dl = QVBoxLayout(display_card)
        dl.setContentsMargins(11, 10, 11, 11)
        dl.setSpacing(8)
        form = QGridLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(8)
        form.setColumnStretch(1, 1)

        form.addWidget(self._form_label("着色"), 0, 0)
        self.color_combo = QComboBox()
        self.color_combo.addItem("高度", "height")
        self.color_combo.addItem("原始 RGB", "rgb")
        self.color_combo.addItem("强度", "intensity")
        self.color_combo.addItem("单色", "uniform")
        form.addWidget(self.color_combo, 0, 1)

        form.addWidget(self._form_label("色带"), 1, 0)
        self.colormap_combo = QComboBox()
        self.colormap_combo.addItem("Turbo", "turbo")
        self.colormap_combo.addItem("Viridis", "viridis")
        self.colormap_combo.addItem("Magma", "magma")
        self.colormap_combo.addItem("灰阶", "gray")
        form.addWidget(self.colormap_combo, 1, 1)

        form.addWidget(self._form_label("点大小"), 2, 0)
        size_row = QHBoxLayout()
        size_row.setSpacing(8)
        self.point_slider = QSlider(Qt.Horizontal)
        self.point_slider.setRange(1, 5)
        self.point_slider.setValue(1)
        self.point_value = QLabel("1 px")
        self.point_value.setProperty("role", "value")
        self.point_value.setMinimumWidth(34)
        size_row.addWidget(self.point_slider, 1)
        size_row.addWidget(self.point_value)
        form.addLayout(size_row, 2, 1)

        form.addWidget(self._form_label("显示上限"), 3, 0)
        self.budget_combo = QComboBox()
        for label, value in (
            ("50 万点", 500_000),
            ("100 万点", 1_000_000),
            ("200 万点", 2_000_000),
            ("400 万点", 4_000_000),
            ("全部点", 0),
        ):
            self.budget_combo.addItem(label, value)
        self.budget_combo.setCurrentIndex(2)
        form.addWidget(self.budget_combo, 3, 1)

        form.addWidget(self._form_label("笔刷半径"), 4, 0)
        brush_row = QHBoxLayout()
        brush_row.setSpacing(8)
        self.brush_slider = QSlider(Qt.Horizontal)
        self.brush_slider.setRange(6, 120)
        self.brush_slider.setValue(26)
        self.brush_value = QLabel("26 px")
        self.brush_value.setProperty("role", "value")
        self.brush_value.setMinimumWidth(40)
        brush_row.addWidget(self.brush_slider, 1)
        brush_row.addWidget(self.brush_value)
        form.addLayout(brush_row, 4, 1)
        dl.addLayout(form)

        self.visible_checkbox = QCheckBox("仅选择可见点")
        self.visible_checkbox.setChecked(True)
        self.grid_checkbox = QCheckBox("显示地面网格")
        self.grid_checkbox.setChecked(True)
        self.crop_visible_checkbox = QCheckBox("显示裁剪盒")
        for checkbox in (
            self.visible_checkbox,
            self.grid_checkbox,
            self.crop_visible_checkbox,
        ):
            dl.addWidget(checkbox)
        layout.addWidget(display_card)

        tip = QLabel("快捷键：1–5 切换工具 · F 适应视图 · Ctrl+Z 撤销")
        tip.setProperty("role", "muted")
        tip.setWordWrap(True)
        layout.addWidget(tip)
        layout.addStretch(1)

        self.setMinimumWidth(324)
        self.setMaximumWidth(360)
        self._wire_signals()
        self._set_actions_enabled(False)
        for spins in self.crop_spins.values():
            for spin in spins:
                spin.setEnabled(False)
        self.update_selection(0, 0)
        self._update_crop_validation()

    # -- construction helpers ---------------------------------------------
    @staticmethod
    def _form_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setProperty("role", "key")
        return label

    @staticmethod
    def _make_spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(3)
        spin.setKeyboardTracking(False)
        spin.setRange(-1e12, 1e12)
        spin.setSingleStep(0.1)
        spin.setGroupSeparatorShown(True)
        spin.setMinimumWidth(78)
        spin.setAlignment(Qt.AlignRight)
        return spin

    def _wire_signals(self) -> None:
        self.delete_btn.clicked.connect(self.requestDelete)
        self.keep_btn.clicked.connect(self.requestKeep)
        self.invert_btn.clicked.connect(self.requestInvert)
        self.clear_btn.clicked.connect(self.requestClear)
        self.keep_inside_btn.clicked.connect(self._emit_keep_inside)
        self.remove_inside_btn.clicked.connect(self._emit_remove_inside)
        self.reset_crop_btn.clicked.connect(self.cropFitRequested)
        self.full_crop_btn.clicked.connect(self.cropFullRequested)
        self.transform_btn.clicked.connect(self.transformRequested)
        self.voxel_btn.clicked.connect(self.downsampleRequested)
        self.denoise_btn.clicked.connect(self.denoiseRequested)
        self.color_combo.currentIndexChanged.connect(self._emit_color_mode)
        self.colormap_combo.currentIndexChanged.connect(self._emit_colormap)
        self.point_slider.valueChanged.connect(self._on_point_size)
        self.budget_combo.currentIndexChanged.connect(self._emit_budget)
        self.brush_slider.valueChanged.connect(self._on_brush_radius)
        self.visible_checkbox.toggled.connect(self.visibleOnlyChanged)
        self.grid_checkbox.toggled.connect(self.gridChanged)
        self.crop_visible_checkbox.toggled.connect(self.cropBoxVisibleChanged)
        for spins in self.crop_spins.values():
            for spin in spins:
                spin.valueChanged.connect(self._on_crop_spin_changed)

    # -- public updates ----------------------------------------------------
    def focus_crop_section(self) -> None:
        self.scroll.ensureWidgetVisible(self.crop_card, 20, 20)

    def set_cloud(
        self,
        cloud: PointCloud,
        crop_box: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ) -> None:
        self._cloud = cloud
        name = cloud.display_name()
        self.file_label.setToolTip(name)
        metrics = QFontMetrics(self.file_label.font())
        self.file_label.setText(metrics.elidedText(name, Qt.ElideMiddle, 260))
        self.count_label.setText(_fmt_count(cloud.count))
        bounds = cloud.bounds
        self._bounds = bounds
        if bounds is None:
            for label in self.bound_labels.values():
                label.setText("—")
            self._syncing = True
            for spins in self.crop_spins.values():
                for spin in spins:
                    spin.setEnabled(False)
                    spin.setValue(0.0)
            self._syncing = False
        else:
            lo, hi = bounds
            extent = float(max(hi - lo))
            self._decimals = _coord_decimals(extent)
            for i, axis in enumerate("XYZ"):
                self.bound_labels[axis].setText(
                    f"{_fmt_coord(lo[i], self._decimals)}  …  {_fmt_coord(hi[i], self._decimals)}"
                )
            self._configure_crop_ranges(lo, hi, crop_box)
        self._update_crop_validation()
        self._set_actions_enabled(cloud.count > 0)

    def set_crop_box(self, low, high) -> None:
        self._syncing = True
        try:
            for i, axis in enumerate("XYZ"):
                self.crop_spins[axis][0].setValue(float(low[i]))
                self.crop_spins[axis][1].setValue(float(high[i]))
        finally:
            self._syncing = False
        self._update_crop_validation()

    def update_selection(self, selected: int, total: int) -> None:
        if selected <= 0:
            self.selection_badge.setText("未选择")
            self.selection_count_label.setText("当前未选择点")
            self.selection_count_label.setStyleSheet(f"color: {TEXT_SOFT};")
        else:
            self.selection_badge.setText(f"选中 {_fmt_count(selected)}")
            self.selection_count_label.setText(
                f"已选中 {_fmt_count(selected)} 个点  ·  共 {_fmt_count(total)} 个"
            )
            self.selection_count_label.setStyleSheet(f"color: {ORANGE};")
        has_selection = selected > 0
        self.delete_btn.setEnabled(has_selection)
        self.keep_btn.setEnabled(has_selection)
        self.clear_btn.setEnabled(has_selection)
        self.invert_btn.setEnabled(total > 0)
        self.transform_btn.setEnabled(total > 0)
        self.voxel_btn.setEnabled(total > 0)
        self.denoise_btn.setEnabled(total > 0)

    def set_capabilities(self, has_colors: bool, has_intensity: bool) -> None:
        model = self.color_combo.model()
        for i in range(self.color_combo.count()):
            data = self.color_combo.itemData(i)
            item = model.item(i)
            if item is not None:
                item.setEnabled(
                    (data != "rgb" or has_colors)
                    and (data != "intensity" or has_intensity)
                )
        self.colormap_combo.setEnabled(
            self.color_combo.currentData() in ("height", "intensity")
        )

    def set_color_mode(self, mode: str) -> None:
        index = self.color_combo.findData(mode)
        if index < 0:
            mode = "height"
            index = self.color_combo.findData("height")
        self.color_combo.blockSignals(True)
        self.color_combo.setCurrentIndex(index)
        self.color_combo.blockSignals(False)
        self.colormap_combo.setEnabled(mode in ("height", "intensity"))

    def set_colormap(self, name: str) -> None:
        index = self.colormap_combo.findData(name)
        if index >= 0:
            self.colormap_combo.blockSignals(True)
            self.colormap_combo.setCurrentIndex(index)
            self.colormap_combo.blockSignals(False)

    def set_point_size(self, size: int) -> None:
        self.point_slider.blockSignals(True)
        self.point_slider.setValue(int(size))
        self.point_slider.blockSignals(False)
        self.point_value.setText(f"{int(size)} px")

    def set_budget(self, budget: int) -> None:
        index = self.budget_combo.findData(int(budget))
        if index >= 0:
            self.budget_combo.blockSignals(True)
            self.budget_combo.setCurrentIndex(index)
            self.budget_combo.blockSignals(False)

    def set_brush_radius(self, radius: int) -> None:
        radius = int(round(radius))
        self.brush_slider.blockSignals(True)
        self.brush_slider.setValue(radius)
        self.brush_slider.blockSignals(False)
        self.brush_value.setText(f"{radius} px")

    def set_crop_visible_checked(self, checked: bool) -> None:
        self.crop_visible_checkbox.blockSignals(True)
        self.crop_visible_checkbox.setChecked(bool(checked))
        self.crop_visible_checkbox.blockSignals(False)

    # -- internals ---------------------------------------------------------
    def _configure_crop_ranges(self, lo: np.ndarray, hi: np.ndarray, crop_box) -> None:
        span = np.maximum(hi - lo, 1e-9)
        margin = np.maximum(span * 0.35, 1e-6)
        if crop_box is not None:
            cb_lo, cb_hi = crop_box
            low_limit = np.minimum(lo, cb_lo) - margin
            high_limit = np.maximum(hi, cb_hi) + margin
        else:
            low_limit = lo - margin
            high_limit = hi + margin
        self._syncing = True
        try:
            for i, axis in enumerate("XYZ"):
                for spin in self.crop_spins[axis]:
                    spin.setEnabled(True)
                    spin.setDecimals(self._decimals)
                    spin.setRange(float(low_limit[i]), float(high_limit[i]))
                    spin.setSingleStep(float(max(span[i] / 100.0, 10 ** (-self._decimals))))
                if crop_box is None:
                    inset = span[i] * 0.22
                    self.crop_spins[axis][0].setValue(float(lo[i] + inset))
                    self.crop_spins[axis][1].setValue(float(hi[i] - inset))
                else:
                    self.crop_spins[axis][0].setValue(float(crop_box[0][i]))
                    self.crop_spins[axis][1].setValue(float(crop_box[1][i]))
        finally:
            self._syncing = False

    def _on_crop_spin_changed(self, _value: float) -> None:
        if self._syncing:
            return
        self._update_crop_validation()
        lo, hi = self.crop_values()
        if lo is not None:
            self.cropBoxChanged.emit(lo, hi)

    def _update_crop_validation(self) -> None:
        lo, hi = self.crop_values()
        valid = False
        if lo is not None and hi is not None:
            valid = bool(np.all(lo <= hi))
        self.crop_warning.setVisible(bool(self._bounds is not None and not valid))
        has_cloud = self._bounds is not None
        self.keep_inside_btn.setEnabled(has_cloud and valid)
        self.remove_inside_btn.setEnabled(has_cloud and valid)
        self.reset_crop_btn.setEnabled(has_cloud)
        self.full_crop_btn.setEnabled(has_cloud)

    def crop_values(self):
        if self._bounds is None:
            return None, None
        lo = np.array([self.crop_spins[a][0].value() for a in "XYZ"], dtype=np.float64)
        hi = np.array([self.crop_spins[a][1].value() for a in "XYZ"], dtype=np.float64)
        return lo, hi

    def _emit_keep_inside(self) -> None:
        lo, hi = self.crop_values()
        if lo is not None:
            self.keepInsideRequested.emit(lo, hi)

    def _emit_remove_inside(self) -> None:
        lo, hi = self.crop_values()
        if lo is not None:
            self.removeInsideRequested.emit(lo, hi)

    def _emit_color_mode(self) -> None:
        mode = self.color_combo.currentData()
        if mode is None:
            return
        self.colormap_combo.setEnabled(mode in ("height", "intensity"))
        self.colorModeChanged.emit(str(mode))

    def _emit_colormap(self) -> None:
        name = self.colormap_combo.currentData()
        if name is not None:
            self.colormapChanged.emit(str(name))

    def _on_point_size(self, value: int) -> None:
        self.point_value.setText(f"{int(value)} px")
        self.pointSizeChanged.emit(int(value))

    def _emit_budget(self) -> None:
        value = self.budget_combo.currentData()
        if value is not None:
            self.budgetChanged.emit(int(value))

    def _on_brush_radius(self, value: int) -> None:
        self.brush_value.setText(f"{int(value)} px")
        self.brushRadiusChanged.emit(int(value))

    def _set_actions_enabled(self, enabled: bool) -> None:
        self.transform_btn.setEnabled(enabled)
        self.voxel_btn.setEnabled(enabled)
        self.denoise_btn.setEnabled(enabled)
        self.invert_btn.setEnabled(enabled)
        self._update_crop_validation()
