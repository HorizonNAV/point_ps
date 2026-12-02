"""ROS bag topic chooser."""
from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
)

from .rosbag import RosbagSource, format_bag_time
from .theme import ACCENT, MUTED, TEXT


class BagTopicDialog(QDialog):
    def __init__(
        self,
        source: RosbagSource,
        parent=None,
        *,
        current_topic: str | None = None,
        current_frame: int = 0,
    ) -> None:
        super().__init__(parent)
        self.source = source
        self.setWindowTitle("选择 ROS Bag 点云话题")
        self.setModal(True)
        self.setMinimumWidth(540)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 18)
        outer.setSpacing(14)

        title = QLabel("选择点云话题")
        title.setStyleSheet(f"color: {TEXT}; font-size: 15pt; font-weight: 600;")
        subtitle = QLabel(
            f"{source.info.kind} · {source.info.message_count:,} 条消息 · "
            f"时长 {format_bag_time(source.info.duration_s)}"
        )
        subtitle.setStyleSheet(f"color: {MUTED}; font-size: 9pt;")
        outer.addWidget(title)
        outer.addWidget(subtitle)

        path_card = QFrame()
        path_card.setProperty("role", "card")
        path_layout = QHBoxLayout(path_card)
        path_layout.setContentsMargins(12, 9, 12, 9)
        path_layout.setSpacing(9)
        path_label = QLabel(source.path.name if source.path.is_file() else source.path.name)
        path_label.setStyleSheet(f"color: {TEXT}; font-size: 9pt; font-weight: 600;")
        path_label.setToolTip(str(source.path))
        path_layout.addWidget(path_label, 1)
        kind = QLabel(source.kind)
        kind.setStyleSheet(
            f"color: {ACCENT}; background: #142b27; border: 1px solid #2c6659;"
            "border-radius: 4px; padding: 2px 6px; font-size: 7.5pt; font-weight: 600;"
        )
        path_layout.addWidget(kind)
        outer.addWidget(path_card)

        form_card = QFrame()
        form_card.setProperty("role", "card")
        form_layout = QVBoxLayout(form_card)
        form_layout.setContentsMargins(13, 13, 13, 13)
        form_layout.setSpacing(10)
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(10)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        self.topic_combo = QComboBox()
        for topic in source.topics:
            self.topic_combo.addItem(f"{topic.topic}   ·   {topic.count} 帧", topic.topic)
        form.addRow("点云话题", self.topic_combo)

        self.type_label = QLabel("—")
        self.type_label.setProperty("role", "value")
        form.addRow("消息类型", self.type_label)

        self.count_label = QLabel("—")
        self.count_label.setProperty("role", "value")
        form.addRow("可用帧数", self.count_label)

        self.start_spin = QSpinBox()
        self.start_spin.setRange(1, 1)
        self.start_spin.setValue(1)
        self.start_spin.setAlignment(Qt.AlignRight)
        self.start_spin.setToolTip("载入后也可以使用底部时间轴切换帧")
        form.addRow("起始帧", self.start_spin)
        form_layout.addLayout(form)

        hint = QLabel(
            "载入后将从所选帧开始显示，底部会出现 bag 时间轴，可逐帧浏览、拖动或播放。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {MUTED}; font-size: 8.5pt;")
        form_layout.addWidget(hint)
        outer.addWidget(form_card)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("载入点云")
        self.buttons.button(QDialogButtonBox.Ok).setProperty("role", "primary")
        self.buttons.button(QDialogButtonBox.Cancel).setText("取消")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        outer.addWidget(self.buttons)

        if current_topic:
            index = self.topic_combo.findData(current_topic)
            if index >= 0:
                self.topic_combo.setCurrentIndex(index)
        self.topic_combo.currentIndexChanged.connect(self._topic_changed)
        self._topic_changed()
        if current_topic and self.topic_combo.currentData() == current_topic:
            self.start_spin.setValue(min(max(current_frame + 1, 1), self.start_spin.maximum()))

    def _topic_changed(self) -> None:
        topic = self.topic_combo.currentData()
        item = next((entry for entry in self.source.topics if entry.topic == topic), None)
        if item is None:
            self.type_label.setText("—")
            self.count_label.setText("—")
            self.start_spin.setRange(1, 1)
            return
        self.type_label.setText(item.short_type)
        self.count_label.setText(f"{item.count:,} 帧")
        self.start_spin.blockSignals(True)
        self.start_spin.setRange(1, max(item.count, 1))
        self.start_spin.setValue(1)
        self.start_spin.blockSignals(False)

    def selected_topic(self) -> str:
        return str(self.topic_combo.currentData())

    def start_frame_index(self) -> int:
        return max(self.start_spin.value() - 1, 0)
