"""Timeline / transport bar shown while a ROS bag is open."""
from __future__ import annotations

from PyQt5.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFontMetrics
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .icons import make_icon
from .rosbag import format_bag_time
from .theme import ACCENT, MUTED, TEXT, TEXT_SOFT


class BagBar(QFrame):
    previousRequested = pyqtSignal()
    nextRequested = pyqtSignal()
    playbackToggled = pyqtSignal(bool)
    frameRequested = pyqtSignal(int)
    scrubStarted = pyqtSignal()
    chooseTopicRequested = pyqtSignal()
    closeRequested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("BagBar")
        self.setFixedHeight(64)
        self.setStyleSheet(
            "QFrame#BagBar { background: #0d151d; border-top: 1px solid #1c2835; }"
        )
        self._syncing = False
        self._frame = 0
        self._count = 0
        self._bag_start_ns = 0
        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(120)
        self._scrub_timer.timeout.connect(self._emit_slider_frame)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(12)

        badge = QLabel("ROS BAG")
        badge.setStyleSheet(
            f"color: {ACCENT}; background: #142b27; border: 1px solid #2c6659;"
            "border-radius: 4px; padding: 3px 7px; font-size: 7.5pt; font-weight: 700;"
            "letter-spacing: 1px;"
        )
        layout.addWidget(badge)

        info = QWidget()
        info.setMinimumWidth(210)
        info.setMaximumWidth(300)
        info_layout = QVBoxLayout(info)
        info_layout.setContentsMargins(0, 0, 0, 0)
        info_layout.setSpacing(1)
        self.topic_label = QLabel("—")
        self.topic_label.setStyleSheet(
            f"color: {TEXT}; font-weight: 600; font-size: 9.5pt;"
        )
        self.meta_label = QLabel("")
        self.meta_label.setStyleSheet(f"color: {MUTED}; font-size: 8pt;")
        info_layout.addWidget(self.topic_label)
        info_layout.addWidget(self.meta_label)
        layout.addWidget(info)

        controls = QWidget()
        control_layout = QHBoxLayout(controls)
        control_layout.setContentsMargins(0, 0, 0, 0)
        control_layout.setSpacing(2)
        self.prev_btn = self._transport_button("prev", "上一帧")
        self.play_btn = self._transport_button("play", "播放 / 暂停")
        self.play_btn.setCheckable(True)
        self.next_btn = self._transport_button("next", "下一帧")
        control_layout.addWidget(self.prev_btn)
        control_layout.addWidget(self.play_btn)
        control_layout.addWidget(self.next_btn)
        layout.addWidget(controls)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setPageStep(1)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)
        self.slider.setSingleStep(1)
        self.slider.setToolTip("拖动浏览 bag 中的点云帧")
        layout.addWidget(self.slider, 1)

        counter = QWidget()
        counter.setFixedWidth(96)
        counter_layout = QVBoxLayout(counter)
        counter_layout.setContentsMargins(0, 0, 0, 0)
        counter_layout.setSpacing(1)
        self.frame_label = QLabel("0 / 0")
        self.frame_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.frame_label.setStyleSheet(
            f"color: {TEXT_SOFT}; font-family: monospace; font-size: 8.8pt;"
        )
        self.time_label = QLabel("t = --:--.---")
        self.time_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.time_label.setStyleSheet(
            f"color: {MUTED}; font-family: monospace; font-size: 8pt;"
        )
        counter_layout.addWidget(self.frame_label)
        counter_layout.addWidget(self.time_label)
        layout.addWidget(counter)

        self.topic_btn = QPushButton("话题")
        self.topic_btn.setProperty("role", "ghost")
        self.topic_btn.setToolTip("切换 bag 中的点云话题")
        self.close_btn = QPushButton("关闭")
        self.close_btn.setProperty("role", "ghost")
        self.close_btn.setToolTip("关闭 bag，当前帧保留为普通点云")
        for button in (self.topic_btn, self.close_btn):
            button.setFixedHeight(27)
            button.setStyleSheet("padding: 3px 11px;")
            layout.addWidget(button)

        self.prev_btn.clicked.connect(lambda: self.previousRequested.emit())
        self.next_btn.clicked.connect(lambda: self.nextRequested.emit())
        self.play_btn.clicked.connect(
            lambda: self.playbackToggled.emit(self.play_btn.isChecked())
        )
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.slider.valueChanged.connect(self._on_slider_changed)
        self.topic_btn.clicked.connect(lambda: self.chooseTopicRequested.emit())
        self.close_btn.clicked.connect(lambda: self.closeRequested.emit())

    @staticmethod
    def _transport_button(kind: str, tooltip: str) -> QToolButton:
        button = QToolButton()
        button.setIcon(make_icon(kind, TEXT_SOFT))
        button.setIconSize(QSize(17, 17))
        button.setFixedSize(29, 29)
        button.setToolTip(tooltip)
        return button

    def set_bag_info(
        self,
        *,
        file_name: str,
        topic: str,
        msgtype: str,
        count: int,
        bag_start_ns: int,
    ) -> None:
        self._count = max(int(count), 0)
        self._bag_start_ns = int(bag_start_ns)
        display_type = msgtype.replace("/msg/", "/")
        metrics = QFontMetrics(self.topic_label.font())
        elided_topic = metrics.elidedText(topic, Qt.ElideMiddle, 278)
        self.topic_label.setText(elided_topic)
        self.topic_label.setToolTip(topic)
        self.meta_label.setText(f"{file_name} · {display_type}")
        self.meta_label.setToolTip(f"{file_name}\n{display_type}")
        self._syncing = True
        self.slider.setRange(0, max(self._count - 1, 0))
        self.slider.setValue(0)
        self._syncing = False
        self.slider.setEnabled(self._count > 1)
        self.prev_btn.setEnabled(self._count > 1)
        self.next_btn.setEnabled(self._count > 1)
        self.play_btn.setEnabled(self._count > 1)
        self._frame = 0
        self._update_frame_labels()
        self.time_label.setText("t = --:--.---")

    def set_frame(self, index: int, bag_time_ns: int) -> None:
        self._frame = int(index)
        self._syncing = True
        self.slider.setValue(self._frame)
        self._syncing = False
        self._update_frame_labels()
        relative = (int(bag_time_ns) - self._bag_start_ns) / 1e9
        self.time_label.setText(f"t = {format_bag_time(relative)}")
        self.prev_btn.setEnabled(self._frame > 0)
        self.next_btn.setEnabled(self._frame < self._count - 1)
        self.play_btn.setEnabled(self._count > 1)

    def set_playing(self, playing: bool) -> None:
        self._syncing = True
        self.play_btn.setChecked(bool(playing))
        self.play_btn.setIcon(make_icon("pause" if playing else "play", TEXT_SOFT))
        self.play_btn.setToolTip("暂停" if playing else "播放")
        self._syncing = False

    def _update_frame_labels(self) -> None:
        self.frame_label.setText(f"{self._frame + 1} / {self._count}")
        if not self._count:
            self.time_label.setText("t = --:--.---")

    def _on_slider_pressed(self) -> None:
        self._scrub_timer.stop()
        self.scrubStarted.emit()

    def _on_slider_changed(self, value: int) -> None:
        if self._syncing:
            return
        # Immediate visual feedback; actual loading is debounced / on release.
        self._frame = int(value)
        self.frame_label.setText(f"{self._frame + 1} / {self._count}")
        self._scrub_timer.start()

    def _on_slider_released(self) -> None:
        self._scrub_timer.stop()
        if not self._syncing:
            self._emit_slider_frame()

    def _emit_slider_frame(self) -> None:
        if self._syncing:
            return
        value = int(self.slider.value())
        if value != self._frame:
            self._frame = value
            self._update_frame_labels()
        self.frameRequested.emit(value)
