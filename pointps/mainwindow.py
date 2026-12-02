"""Main application window and all user actions."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import re
from typing import Optional

from PyQt5.QtCore import QSize, QThread, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QCloseEvent, QKeySequence
from PyQt5.QtWidgets import (
    QAction,
    QActionGroup,
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QSizePolicy,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from .bagbar import BagBar
from .bagdialogs import BagTopicDialog

from .cloud import PointCloud
from .demo import make_demo_cloud
from .dialogs import OutlierDialog, TransformDialog, VoxelDialog
from .icons import app_icon, make_icon
from .io import (
    FILE_FILTER,
    OPEN_FILE_FILTER,
    ROS_BAG_FILTER,
    SUPPORTED_SUFFIXES,
    PointCloudIOError,
    load_point_cloud,
    save_point_cloud,
)
from .rosbag import (
    ROSBAG_EXTENSIONS,
    RosbagError,
    RosbagSource,
    is_bag_input,
)
from .session import Session
from .sidebar import Sidebar
from .theme import ACCENT, MUTED, TEXT_SOFT
from .viewer import PointCloudViewer, TOOL_LABELS


def _safe_filename(value: str) -> str:
    value = re.sub(r"[^\w\u4e00-\u9fff.\-]+", "_", value).strip("._")
    return value or "pointcloud"


@contextmanager
def wait_cursor():
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


@contextmanager
def busy_progress(parent, title: str, text: str):
    dialog = QProgressDialog(text, "", 0, 0, parent)
    dialog.setWindowTitle(title)
    dialog.setWindowModality(Qt.WindowModal)
    dialog.setCancelButton(None)
    dialog.setMinimumDuration(0)
    dialog.setMinimumWidth(380)
    dialog.show()
    QApplication.processEvents()
    try:
        yield
    finally:
        dialog.close()
        dialog.deleteLater()
        QApplication.processEvents()


class LoadWorker(QThread):
    loaded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, path: Path, parent=None) -> None:
        super().__init__(parent)
        self.path = path

    def run(self) -> None:
        try:
            cloud = load_point_cloud(self.path)
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.loaded.emit(cloud)


class MainWindow(QMainWindow):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("点云修改器")
        self.setWindowIcon(app_icon())
        self.resize(1440, 900)
        self.setMinimumSize(1080, 680)
        self.setAcceptDrops(True)

        self.session = Session()
        self.viewer = PointCloudViewer(self.session)
        self.sidebar = Sidebar()
        self.bag_bar = BagBar()
        self.bag_bar.hide()
        self._last_dir = str(Path.home())
        self._load_worker: Optional[LoadWorker] = None
        self._progress: Optional[QProgressDialog] = None
        self._crop_visible = False
        self.bag_source: Optional[RosbagSource] = None
        self.bag_topic: Optional[str] = None
        self.bag_frame_index = 0
        self._bag_playing = False
        self._bag_play_timer = QTimer(self)
        self._bag_play_timer.setInterval(140)
        self._bag_play_timer.timeout.connect(self._advance_bag_frame)

        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_layout()
        self._build_status_bar()
        self._connect_signals()
        self._update_ui()
        self.statusBar().showMessage(
            "就绪 · 打开点云文件、ROS Bag，或拖入窗口开始编辑", 6000
        )

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_actions(self) -> None:
        self.open_action = self._make_action(
            "打开…", "open", "Ctrl+O", self.open_dialog, "打开点云文件"
        )
        self.open_bag_action = self._make_action(
            "打开 ROS Bag…",
            "bag",
            "Ctrl+Shift+O",
            self.open_bag_dialog,
            "打开 ROS 1 .bag、ROS 2 .db3/.mcap 或 Bag 目录",
        )
        self.open_bag_dir_action = self._make_action(
            "打开 ROS 2 Bag 目录…",
            "bag",
            None,
            self.open_bag_directory_dialog,
            "选择包含 metadata.yaml 的 ROS 2 Bag 目录",
        )
        self.demo_action = self._make_action(
            "载入示例场景", "demo", "Ctrl+D", self.load_demo, "载入内置示例点云"
        )
        self.save_action = self._make_action(
            "保存", "save", "Ctrl+S", self.save_current, "保存到当前文件"
        )
        self.save_as_action = self._make_action(
            "另存为…", None, "Ctrl+Shift+S", self.save_as, "保存到新文件"
        )
        self.export_action = self._make_action(
            "导出选中…", "export", "Ctrl+E", self.export_selection, "将选中的点导出为新点云"
        )
        self.exit_action = self._make_action(
            "退出", None, "Ctrl+Q", self.close
        )

        self.undo_action = self._make_action(
            "撤销", "undo", "Ctrl+Z", self.undo, "撤销上一次修改"
        )
        self.redo_action = self._make_action(
            "重做", "redo", ["Ctrl+Shift+Z", "Ctrl+Y"], self.redo, "重做"
        )
        self.delete_action = self._make_action(
            "删除选中", "delete", ["Delete", "Backspace"], self.delete_selection, "删除选中的点"
        )
        self.keep_action = self._make_action(
            "仅保留选中", "crop", "Ctrl+Shift+K", self.keep_selection, "删除所有未选中的点"
        )
        self.invert_action = self._make_action(
            "反选", "rect", "Ctrl+I", self.invert_selection, "反转选择"
        )
        self.clear_action = self._make_action(
            "清除选择", None, "Ctrl+Shift+A", self.clear_selection, "清除当前选择"
        )
        self.transform_action = self._make_action(
            "变换…", "transform", "Ctrl+T", self.show_transform, "平移、旋转或缩放点云"
        )
        self.downsample_action = self._make_action(
            "体素下采样…", "voxel", "Ctrl+Shift+D", self.show_downsample, "按体素减少点数"
        )
        self.denoise_action = self._make_action(
            "统计滤波去噪…", "denoise", "Ctrl+Shift+N", self.show_denoise, "删除离群点"
        )

        self.fit_action = self._make_action(
            "适应视图",
            "fit",
            "F",
            lambda checked=False: self.viewer.fit_view(),
            "将相机调整到点云范围",
        )
        self.grid_action = self._make_action(
            "显示地面网格", None, None, None, "显示 / 隐藏地面参考网格"
        )
        self.grid_action.setCheckable(True)
        self.grid_action.setChecked(True)
        self.crop_visible_action = self._make_action(
            "显示裁剪盒", None, "Ctrl+B", None, "显示 / 隐藏 3D 裁剪盒"
        )
        self.crop_visible_action.setCheckable(True)

        self.tool_actions: dict[str, QAction] = {}
        self.tool_group = QActionGroup(self)
        self.tool_group.setExclusive(True)
        tools = [
            ("orbit", "浏览", "orbit", "1"),
            ("rect", "框选", "rect", "2"),
            ("lasso", "套索", "lasso", "3"),
            ("brush", "笔刷", "brush", "4"),
            ("box", "裁剪盒", "crop", "5"),
        ]
        for key, label, icon_name, shortcut in tools:
            action = self._make_action(
                label,
                icon_name,
                shortcut,
                lambda checked=False, k=key: self._select_tool(k),
                f"切换到{label}工具",
            )
            action.setCheckable(True)
            self.tool_group.addAction(action)
            self.tool_actions[key] = action
        self.tool_actions["orbit"].setChecked(True)

        self.shortcut_action = self._make_action(
            "快捷键参考", None, "F1", self.show_shortcuts
        )
        self.about_action = self._make_action("关于", None, None, self.show_about)

    def _make_action(
        self,
        text: str,
        icon_name: Optional[str],
        shortcut=None,
        slot=None,
        tip: str = "",
    ) -> QAction:
        action = QAction(text, self)
        if icon_name:
            action.setIcon(make_icon(icon_name, TEXT_SOFT))
        if shortcut:
            if isinstance(shortcut, (list, tuple)):
                action.setShortcuts([QKeySequence(s) for s in shortcut])
            else:
                action.setShortcut(QKeySequence(shortcut))
        if slot is not None:
            action.triggered.connect(slot)
        if tip:
            action.setToolTip(tip)
            action.setStatusTip(tip)
        return action

    def _build_menus(self) -> None:
        menu = self.menuBar()
        file_menu = menu.addMenu("文件")
        file_menu.addAction(self.open_action)
        file_menu.addAction(self.open_bag_action)
        file_menu.addAction(self.open_bag_dir_action)
        file_menu.addSeparator()
        file_menu.addAction(self.demo_action)
        file_menu.addSeparator()
        file_menu.addAction(self.save_action)
        file_menu.addAction(self.save_as_action)
        file_menu.addAction(self.export_action)
        file_menu.addSeparator()
        file_menu.addAction(self.exit_action)

        edit_menu = menu.addMenu("编辑")
        edit_menu.addAction(self.undo_action)
        edit_menu.addAction(self.redo_action)
        edit_menu.addSeparator()
        edit_menu.addAction(self.delete_action)
        edit_menu.addAction(self.keep_action)
        edit_menu.addAction(self.invert_action)
        edit_menu.addAction(self.clear_action)
        edit_menu.addSeparator()
        edit_menu.addAction(self.transform_action)
        edit_menu.addAction(self.downsample_action)
        edit_menu.addAction(self.denoise_action)

        view_menu = menu.addMenu("视图")
        view_menu.addAction(self.fit_action)
        view_menu.addSeparator()
        view_menu.addAction(self.grid_action)
        view_menu.addAction(self.crop_visible_action)

        tools_menu = menu.addMenu("工具")
        for key in ("orbit", "rect", "lasso", "brush", "box"):
            tools_menu.addAction(self.tool_actions[key])

        help_menu = menu.addMenu("帮助")
        help_menu.addAction(self.shortcut_action)
        help_menu.addAction(self.about_action)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("主工具栏")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setIconSize(QSize(20, 20))
        toolbar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(toolbar)
        toolbar.addAction(self.open_action)
        toolbar.addAction(self.open_bag_action)
        toolbar.addAction(self.save_action)
        toolbar.addSeparator()
        for key in ("orbit", "rect", "lasso", "brush", "box"):
            toolbar.addAction(self.tool_actions[key])
        toolbar.addSeparator()
        toolbar.addAction(self.undo_action)
        toolbar.addAction(self.redo_action)
        toolbar.addSeparator()
        toolbar.addAction(self.fit_action)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        toolbar.addWidget(spacer)
        brand = QLabel("POINT CLOUD STUDIO")
        brand.setStyleSheet(
            f"color: {ACCENT}; font-size: 8pt; font-weight: 700; letter-spacing: 2px;"
        )
        toolbar.addWidget(brand)

    def _build_layout(self) -> None:
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(1)
        splitter.addWidget(self.viewer)
        splitter.addWidget(self.sidebar)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([1080, 340])

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.bag_bar)
        self.setCentralWidget(central)

    def _build_status_bar(self) -> None:
        status = self.statusBar()
        status.setSizeGripEnabled(False)
        self.info_label = QLabel("0 个点 · 未选择")
        self.info_label.setStyleSheet(f"color: {MUTED}; padding-right: 8px;")
        status.addPermanentWidget(self.info_label)

    def _connect_signals(self) -> None:
        self.viewer.selectionChanged.connect(self._on_selection_changed)
        self.viewer.statusMessage.connect(self._show_status)
        self.viewer.deleteRequested.connect(self.delete_selection)
        self.viewer.filesDropped.connect(self._open_dropped)
        self.viewer.brushRadiusChanged.connect(self.sidebar.set_brush_radius)

        self.sidebar.requestDelete.connect(self.delete_selection)
        self.sidebar.requestKeep.connect(self.keep_selection)
        self.sidebar.requestInvert.connect(self.invert_selection)
        self.sidebar.requestClear.connect(self.clear_selection)
        self.sidebar.keepInsideRequested.connect(
            lambda lo, hi: self.apply_crop(lo, hi, True)
        )
        self.sidebar.removeInsideRequested.connect(
            lambda lo, hi: self.apply_crop(lo, hi, False)
        )
        self.sidebar.cropBoxChanged.connect(self._on_crop_box_changed)
        self.sidebar.cropFitRequested.connect(self.reset_crop_box)
        self.sidebar.cropFullRequested.connect(self.full_crop_box)
        self.sidebar.transformRequested.connect(self.show_transform)
        self.sidebar.downsampleRequested.connect(self.show_downsample)
        self.sidebar.denoiseRequested.connect(self.show_denoise)
        self.sidebar.colorModeChanged.connect(self.viewer.set_color_mode)
        self.sidebar.colormapChanged.connect(self.viewer.set_colormap)
        self.sidebar.pointSizeChanged.connect(self.viewer.set_point_size)
        self.sidebar.budgetChanged.connect(self.viewer.set_display_budget)
        self.sidebar.brushRadiusChanged.connect(self.viewer.set_brush_radius)
        self.sidebar.visibleOnlyChanged.connect(self.viewer.set_visible_only)
        self.sidebar.gridChanged.connect(self._set_show_grid)
        self.sidebar.cropBoxVisibleChanged.connect(self._set_crop_box_visible)
        self.grid_action.toggled.connect(self._set_show_grid)
        self.crop_visible_action.toggled.connect(self._set_crop_box_visible)

        self.bag_bar.previousRequested.connect(self._previous_bag_frame)
        self.bag_bar.nextRequested.connect(self._next_bag_frame)
        self.bag_bar.playbackToggled.connect(self._toggle_bag_playback)
        self.bag_bar.frameRequested.connect(self._request_bag_frame)
        self.bag_bar.scrubStarted.connect(self._stop_bag_playback)
        self.bag_bar.chooseTopicRequested.connect(self._choose_bag_topic)
        self.bag_bar.closeRequested.connect(self.close_bag)

    # ------------------------------------------------------------------
    # File operations
    # ------------------------------------------------------------------
    def open_dialog(self) -> None:
        self._stop_bag_playback()
        path, _ = QFileDialog.getOpenFileName(
            self, "打开点云或 ROS Bag", self._last_dir, OPEN_FILE_FILTER
        )
        if path:
            self.open_path(path)

    def open_path(self, path: str | Path) -> None:
        if self._load_worker is not None:
            self._show_status("正在读取另一个文件，请稍候")
            return
        self._stop_bag_playback()
        path = Path(path)
        if path.is_dir() or path.suffix.lower() in ROSBAG_EXTENSIONS:
            self.open_bag_path(path)
            return
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            QMessageBox.warning(
                self,
                "无法打开",
                f"不支持的文件格式：{path.suffix or '无扩展名'}\n"
                f"支持：{', '.join(SUPPORTED_SUFFIXES)}，以及 ROS Bag "
                f"({', '.join(ROSBAG_EXTENSIONS)})",
            )
            return
        if not path.exists():
            QMessageBox.warning(self, "无法打开", f"文件不存在：\n{path}")
            return
        if not self._confirm_discard():
            return
        self._last_dir = str(path.parent)
        progress = QProgressDialog(
            f"正在读取 {path.name} …", "", 0, 0, self
        )
        progress.setWindowTitle("打开点云")
        progress.setWindowModality(Qt.WindowModal)
        progress.setCancelButton(None)
        progress.setMinimumDuration(150)
        progress.setMinimumWidth(380)
        progress.show()
        self._progress = progress
        worker = LoadWorker(path, self)
        self._load_worker = worker
        worker.loaded.connect(self._on_load_success)
        worker.failed.connect(self._on_load_failure)
        worker.finished.connect(self._on_load_finished)
        worker.start()

    def _on_load_success(self, cloud: PointCloud) -> None:
        self._adopt_cloud(cloud, status_prefix="已打开")
        self._last_dir = str(Path(cloud.source_path).parent) if cloud.source_path else self._last_dir

    def _on_load_failure(self, message: str) -> None:
        QMessageBox.critical(self, "打开失败", message)

    def _on_load_finished(self) -> None:
        if self._progress is not None:
            progress = self._progress
            progress.close()
            progress.deleteLater()
            self._progress = None
        worker = self._load_worker
        self._load_worker = None
        if worker is not None:
            worker.deleteLater()

    def _adopt_cloud(self, cloud: PointCloud, *, status_prefix: str) -> None:
        self.close_bag(silent=True)
        self.session.set_cloud(cloud, dirty=False)
        self.sidebar.set_capabilities(cloud.has_colors, cloud.has_intensity)
        has_visible_rgb = cloud.has_colors and int(cloud.colors.max()) > 24
        mode = "rgb" if has_visible_rgb else "height"
        self.viewer.set_color_mode(mode)
        self.sidebar.set_color_mode(mode)
        self._set_show_crop_box(False)
        self.viewer.cloud_changed()
        self.viewer.fit_view(reset_orientation=True)
        if cloud.bounds is not None:
            low, high = cloud.bounds
            self.viewer.set_crop_box(low, high)
            self.sidebar.set_cloud(cloud, crop_box=self.viewer.crop_box())
        else:
            self.sidebar.set_cloud(cloud)
        self.sidebar.update_selection(0, cloud.count)
        self._update_ui()
        if cloud.count:
            self._show_status(
                f"{status_prefix}：{cloud.display_name()} · {cloud.count:,} 个点"
            )
        else:
            self._show_status("载入的点云为空")

    def load_demo(self) -> None:
        self._stop_bag_playback()
        if not self._confirm_discard():
            return
        with wait_cursor():
            cloud = make_demo_cloud()
        cloud.source_path = None
        self._adopt_cloud(cloud, status_prefix="已载入示例")

    def save_current(self) -> bool:
        self._stop_bag_playback()
        if self.session.cloud.count == 0:
            self._show_status("当前没有可保存的点云")
            return False
        source = self.session.cloud.source_path
        if not source:
            return self.save_as()
        return self._save_to(source, mark_saved=True)

    def save_as(self) -> bool:
        self._stop_bag_playback()
        if self.session.cloud.count == 0:
            self._show_status("当前没有可保存的点云")
            return False
        source_suffix = Path(self.session.cloud.source_path or "").suffix.lower()
        suffix = source_suffix if source_suffix in SUPPORTED_SUFFIXES else ".ply"
        path = self._suggest_save_path(suffix=suffix)
        chosen, _ = QFileDialog.getSaveFileName(
            self, "另存点云", path, FILE_FILTER
        )
        if not chosen:
            return False
        target = self._ensure_suffix(Path(chosen))
        if not self._save_to(target, mark_saved=True):
            return False
        return True

    def export_selection(self) -> None:
        self._stop_bag_playback()
        if not self.session.selection.any():
            self._show_status("请先选择要导出的点")
            return
        try:
            cloud = self.session.selected_cloud()
        except ValueError as exc:
            self._show_status(str(exc))
            return
        suffix = Path(self.session.cloud.source_path or "").suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            suffix = ".ply"
        default_path = self._suggest_save_path(
            suffix=suffix, suffix_label="_selected"
        )
        chosen, _ = QFileDialog.getSaveFileName(
            self, "导出选中点", default_path, FILE_FILTER
        )
        if not chosen:
            return
        target = self._ensure_suffix(Path(chosen))
        error = None
        with wait_cursor():
            try:
                save_point_cloud(cloud, target)
            except PointCloudIOError as exc:
                error = str(exc)
        if error is not None:
            QMessageBox.critical(self, "导出失败", error)
            return
        self._last_dir = str(target.parent)
        self._show_status(f"已导出 {cloud.count:,} 个点到 {target.name}")
        self.viewer.setFocus()

    def _suggest_save_path(self, *, suffix: str, suffix_label: str = "") -> str:
        cloud = self.session.cloud
        source = Path(cloud.source_path) if cloud.source_path else None
        if source:
            stem = source.stem + suffix_label
            folder = source.parent
            if suffix_label and source.suffix.lower() in SUPPORTED_SUFFIXES:
                suffix = source.suffix.lower()
            return str(folder / f"{stem}{suffix}")
        if self.bag_source is not None:
            bag_stem = self.bag_source.path.stem or self.bag_source.path.name
            topic = (self.bag_topic or "points").strip("/").replace("/", "_")
            frame = self.bag_frame_index + 1
            stem = _safe_filename(f"{bag_stem}_{topic}_frame{frame:05d}{suffix_label}")
            return str(Path(self._last_dir) / f"{stem}{suffix}")
        name = cloud.name or "pointcloud"
        stem = _safe_filename(name + suffix_label)
        return str(Path(self._last_dir) / f"{stem}{suffix}")

    @staticmethod
    def _ensure_suffix(path: Path) -> Path:
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            return path
        return Path(str(path) + ".ply")

    def _save_to(self, path: str | Path, *, mark_saved: bool) -> bool:
        path = Path(path)
        error = None
        with wait_cursor():
            try:
                save_point_cloud(self.session.cloud, path)
            except PointCloudIOError as exc:
                error = str(exc)
            except Exception as exc:
                error = f"无法保存文件：\n{exc}"
        if error is not None:
            QMessageBox.critical(self, "保存失败", error)
            return False
        self.session.cloud.source_path = str(path)
        self._last_dir = str(path.parent)
        if mark_saved:
            self.session.mark_saved()
        self.sidebar.set_cloud(self.session.cloud, crop_box=self.viewer.crop_box())
        self.sidebar.update_selection(
            self.session.selection_count, self.session.cloud.count
        )
        self._update_ui()
        self._show_status(f"已保存到 {path.name}")
        return True

    def _confirm_discard(self) -> bool:
        if not self.session.dirty:
            return True
        box = QMessageBox(self)
        box.setWindowTitle("未保存的修改")
        box.setIcon(QMessageBox.Question)
        box.setText("当前点云有未保存的修改。")
        box.setInformativeText("是否在继续之前保存修改？")
        box.setStandardButtons(
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
        )
        box.setDefaultButton(QMessageBox.Save)
        box.button(QMessageBox.Save).setText("保存")
        box.button(QMessageBox.Discard).setText("放弃")
        box.button(QMessageBox.Cancel).setText("取消")
        result = box.exec_()
        if result == QMessageBox.Save:
            return self.save_current()
        return result == QMessageBox.Discard

    # ------------------------------------------------------------------
    # ROS bag browsing
    # ------------------------------------------------------------------
    def open_bag_dialog(self) -> None:
        self._stop_bag_playback()
        path, _ = QFileDialog.getOpenFileName(
            self, "打开 ROS Bag", self._last_dir, ROS_BAG_FILTER
        )
        if path:
            self.open_bag_path(path)

    def open_bag_directory_dialog(self) -> None:
        self._stop_bag_playback()
        path = QFileDialog.getExistingDirectory(
            self, "选择 ROS 2 Bag 目录", self._last_dir
        )
        if path:
            self.open_bag_path(path)

    def open_bag_path(self, path: str | Path) -> None:
        self._stop_bag_playback()
        if self._load_worker is not None:
            self._show_status("正在读取另一个文件，请稍候")
            return
        path = Path(path)
        if not path.exists():
            QMessageBox.warning(self, "无法打开 ROS Bag", f"路径不存在：\n{path}")
            return
        if not is_bag_input(path):
            QMessageBox.warning(
                self,
                "无法打开 ROS Bag",
                "无法识别该路径。\n\n"
                "支持：ROS 1 .bag、ROS 2 .db3 / .mcap 文件，\n"
                "或包含 metadata.yaml / .db3 / .mcap 的 ROS 2 Bag 目录。",
            )
            return
        if not self._confirm_discard():
            return

        source = None
        try:
            with wait_cursor(), busy_progress(self, "打开 ROS Bag", f"正在打开 {path.name}…"):
                source = RosbagSource(path)
        except Exception as exc:
            if source is not None:
                source.close()
            QMessageBox.critical(self, "无法打开 ROS Bag", str(exc))
            return

        if not source.topics:
            topic_summary = source.available_topic_summary()
            source.close()
            QMessageBox.warning(
                self,
                "没有点云话题",
                "该 Bag 中没有可识别的点云话题。\n\n"
                "支持 sensor_msgs/PointCloud2、sensor_msgs/PointCloud "
                "以及 Livox CustomMsg。\n\n"
                f"文件中的话题：\n{topic_summary}",
            )
            return

        dialog = BagTopicDialog(source, self)
        if dialog.exec_() != dialog.Accepted:
            source.close()
            return
        topic = dialog.selected_topic()
        start = dialog.start_frame_index()

        try:
            with wait_cursor(), busy_progress(
                self, "索引 ROS Bag", f"正在索引 {topic} 的帧…"
            ):
                source.select_topic(topic)
                count = source.frame_count
                if count <= 0:
                    raise RosbagError("话题中没有可读取的帧")
                start = min(max(start, 0), count - 1)
                frame = source.load_frame(start)
        except Exception as exc:
            source.close()
            QMessageBox.critical(self, "无法载入 ROS Bag", str(exc))
            return

        old = self.bag_source
        self._stop_bag_playback()
        self.bag_source = source
        self.bag_topic = topic
        self.bag_frame_index = frame.index
        selected_topic = source.selected_topic
        self.bag_bar.set_bag_info(
            file_name=source.display_name,
            topic=topic,
            msgtype=selected_topic.msgtype if selected_topic is not None else "",
            count=count,
            bag_start_ns=source.info.start_time_ns,
        )
        self.bag_bar.show()
        self._adopt_bag_frame(frame, fit=True)
        if old is not None and old is not source:
            old.close()
        self._last_dir = str(path.parent)
        self._show_status(
            f"已打开 {source.kind} · {topic} · {count:,} 帧"
        )
        self.viewer.setFocus()

    def _adopt_bag_frame(self, frame, *, fit: bool) -> None:
        cloud = frame.cloud
        cloud.name = f"{self.bag_topic} · {frame.index + 1}/{frame.total}"
        cloud.source_path = None
        self.session.set_cloud(cloud, dirty=False)
        self.bag_frame_index = frame.index
        self.sidebar.set_capabilities(cloud.has_colors, cloud.has_intensity)

        mode = self.viewer.color_mode
        if fit:
            mode = "rgb" if cloud.has_colors and int(cloud.colors.max()) > 24 else "height"
        elif mode == "rgb" and not cloud.has_colors:
            mode = "height"
        elif mode == "intensity" and not cloud.has_intensity:
            mode = "height"
        self.viewer.set_color_mode(mode)
        self.sidebar.set_color_mode(mode)

        self.viewer.cloud_changed()
        if fit:
            self.viewer.fit_view(reset_orientation=True)
        if cloud.bounds is not None:
            low, high = cloud.bounds
            self.viewer.set_crop_box(low, high)
            self.sidebar.set_cloud(cloud, crop_box=self.viewer.crop_box())
        else:
            self.sidebar.set_cloud(cloud)
        self.sidebar.update_selection(0, cloud.count)
        self._update_ui()
        if self.bag_source is not None:
            self.bag_bar.set_frame(frame.index, frame.bag_time_ns)

    def _bag_frame_time(self, index: int) -> int:
        if self.bag_source is None:
            return 0
        try:
            return self.bag_source.frame_time_ns(index)
        except Exception:
            return 0

    def _confirm_bag_switch(self) -> bool:
        if not self.session.dirty:
            return True
        if not self._confirm_discard():
            return False
        # After saving or explicitly discarding, the current frame is ready to
        # be replaced (or playback can continue without immediately stopping).
        self.session.dirty = False
        return True

    def _request_bag_frame(self, index: int) -> None:
        if self.bag_source is None:
            return
        self._stop_bag_playback()
        index = min(max(int(index), 0), self.bag_source.frame_count - 1)
        if index == self.bag_frame_index:
            self.bag_bar.set_frame(
                self.bag_frame_index, self._bag_frame_time(self.bag_frame_index)
            )
            return
        if not self._confirm_bag_switch():
            self.bag_bar.set_frame(
                self.bag_frame_index, self._bag_frame_time(self.bag_frame_index)
            )
            return
        try:
            with wait_cursor():
                frame = self.bag_source.load_frame(index)
        except Exception as exc:
            QMessageBox.critical(self, "读取 ROS Bag 帧失败", str(exc))
            self.bag_bar.set_frame(
                self.bag_frame_index, self._bag_frame_time(self.bag_frame_index)
            )
            return
        self._adopt_bag_frame(frame, fit=False)
        self._show_status(
            f"帧 {frame.index + 1} / {frame.total} · {self.bag_topic}"
        )

    def _previous_bag_frame(self) -> None:
        if self.bag_source is not None:
            self._request_bag_frame(self.bag_frame_index - 1)

    def _next_bag_frame(self) -> None:
        if self.bag_source is not None:
            self._request_bag_frame(self.bag_frame_index + 1)

    def _toggle_bag_playback(self, playing: bool) -> None:
        if self.bag_source is None or self.bag_source.frame_count < 2:
            self._stop_bag_playback()
            return
        if not playing:
            self._stop_bag_playback()
            return
        if not self._confirm_bag_switch():
            self.bag_bar.set_playing(False)
            return
        if self.bag_frame_index >= self.bag_source.frame_count - 1:
            try:
                with wait_cursor():
                    frame = self.bag_source.load_frame(0)
            except Exception as exc:
                QMessageBox.critical(self, "读取 ROS Bag 帧失败", str(exc))
                self.bag_bar.set_playing(False)
                return
            self._adopt_bag_frame(frame, fit=False)
        self._bag_playing = True
        self.bag_bar.set_playing(True)
        self._schedule_next_bag_frame()

    def _advance_bag_frame(self) -> None:
        if not self._bag_playing or self.bag_source is None:
            return
        if QApplication.activeModalWidget() is not None:
            self._stop_bag_playback()
            return
        if self.session.dirty:
            self._stop_bag_playback()
            self._show_status("检测到未保存修改，已暂停播放")
            return
        next_index = self.bag_frame_index + 1
        if next_index >= self.bag_source.frame_count:
            self._stop_bag_playback()
            return
        try:
            frame = self.bag_source.load_frame(next_index)
        except Exception as exc:
            self._stop_bag_playback()
            self._show_status(f"读取帧失败：{exc}", 6000)
            return
        self._adopt_bag_frame(frame, fit=False)
        if self._bag_playing:
            self._schedule_next_bag_frame()

    def _schedule_next_bag_frame(self) -> None:
        if not self._bag_playing or self.bag_source is None:
            return
        next_index = self.bag_frame_index + 1
        if next_index >= self.bag_source.frame_count:
            self._stop_bag_playback()
            return
        delta_ns = self.bag_source.frame_time_ns(next_index) - self.bag_source.frame_time_ns(
            self.bag_frame_index
        )
        interval_ms = int(min(max(delta_ns / 1e6, 40.0), 1000.0))
        self._bag_play_timer.start(interval_ms)

    def _stop_bag_playback(self) -> None:
        self._bag_play_timer.stop()
        self._bag_playing = False
        self.bag_bar.set_playing(False)

    def _choose_bag_topic(self) -> None:
        if self.bag_source is None:
            return
        self._stop_bag_playback()
        if not self._confirm_bag_switch():
            return
        dialog = BagTopicDialog(
            self.bag_source,
            self,
            current_topic=self.bag_topic,
            current_frame=self.bag_frame_index,
        )
        if dialog.exec_() != dialog.Accepted:
            return
        topic = dialog.selected_topic()
        start = dialog.start_frame_index()
        self._stop_bag_playback()
        try:
            with wait_cursor(), busy_progress(
                self, "索引 ROS Bag", f"正在索引 {topic} 的帧…"
            ):
                self.bag_source.select_topic(topic)
                count = self.bag_source.frame_count
                start = min(max(start, 0), max(count - 1, 0))
                frame = self.bag_source.load_frame(start)
        except Exception as exc:
            QMessageBox.critical(self, "切换话题失败", str(exc))
            self.close_bag(silent=True)
            return
        self.bag_topic = topic
        self.bag_frame_index = frame.index
        selected_topic = self.bag_source.selected_topic
        self.bag_bar.set_bag_info(
            file_name=self.bag_source.display_name,
            topic=topic,
            msgtype=selected_topic.msgtype if selected_topic is not None else "",
            count=count,
            bag_start_ns=self.bag_source.info.start_time_ns,
        )
        self.bag_bar.show()
        self._adopt_bag_frame(frame, fit=True)
        self._show_status(f"已切换话题：{topic} · {count:,} 帧")

    def close_bag(self, checked=False, *, silent: bool = False) -> None:
        self._stop_bag_playback()
        if self.bag_source is not None:
            self.bag_source.close()
        had_bag = self.bag_source is not None
        self.bag_source = None
        self.bag_topic = None
        self.bag_frame_index = 0
        self.bag_bar.hide()
        self._update_title()
        if had_bag and not silent:
            self._show_status("已关闭 ROS Bag，当前帧保留为普通点云")
            self._update_ui()

    # ------------------------------------------------------------------
    # Editing operations
    # ------------------------------------------------------------------
    def delete_selection(self) -> None:
        if not self.session.selection.any():
            self._show_status("没有选中的点")
            return
        count = self.session.selection_count
        if self.session.delete_selection():
            self._after_geometry_change()
            self._show_status(f"已删除 {count:,} 个点 · Ctrl+Z 可撤销")
        self.viewer.setFocus()

    def keep_selection(self) -> None:
        if not self.session.selection.any():
            self._show_status("没有选中的点")
            return
        kept = self.session.selection_count
        if self.session.keep_selection():
            self.session.clear_selection()
            self.viewer.notify_selection_changed(emit=False)
            self._after_geometry_change(refit=True)
            self._show_status(f"仅保留 {kept:,} 个点 · Ctrl+Z 可撤销")
        self.viewer.setFocus()

    def invert_selection(self) -> None:
        if self.session.cloud.count == 0:
            return
        self.session.invert_selection()
        self.viewer.notify_selection_changed()
        self._show_status(f"当前选中 {self.session.selection_count:,} 个点")
        self.viewer.setFocus()

    def clear_selection(self) -> None:
        if not self.session.selection.any():
            return
        self.session.clear_selection()
        self.viewer.notify_selection_changed()
        self._show_status("已清除选择")
        self.viewer.setFocus()

    def apply_crop(self, low, high, keep_inside: bool) -> None:
        if self.session.cloud.count == 0:
            return
        try:
            changed = self.session.crop_box(low, high, keep_inside=keep_inside)
        except ValueError as exc:
            QMessageBox.warning(self, "裁剪范围无效", str(exc))
            return
        if not changed:
            self._show_status("裁剪范围内没有可删除的点")
            return
        self._after_geometry_change(refit=True)
        verb = "保留盒内点" if keep_inside else "删除盒内点"
        self._show_status(f"{verb} · 当前 {self.session.cloud.count:,} 个点 · Ctrl+Z 可撤销")
        self.viewer.setFocus()

    def reset_crop_box(self) -> None:
        if self.session.cloud.bounds is None:
            return
        self.viewer.set_crop_box_from_bounds(0.22)
        box = self.viewer.crop_box()
        if box is not None:
            self.sidebar.set_crop_box(*box)
        self._set_show_crop_box(True)
        self._show_status("裁剪盒已重置到点云中心区域")

    def full_crop_box(self) -> None:
        bounds = self.session.cloud.bounds
        if bounds is None:
            return
        self.viewer.set_crop_box(bounds[0], bounds[1])
        self.sidebar.set_crop_box(bounds[0], bounds[1])
        self._set_show_crop_box(True)
        self._show_status("裁剪盒已匹配点云完整范围")

    def _on_crop_box_changed(self, low, high) -> None:
        self.viewer.set_crop_box(low, high)
        if not self.viewer.show_crop_box:
            self._set_show_crop_box(True)

    def show_transform(self) -> None:
        self._stop_bag_playback()
        if self.session.cloud.count == 0:
            return
        dialog = TransformDialog(self.session, self)
        if dialog.exec_() != dialog.Accepted:
            return
        matrix, use_selection = dialog.result_transform()
        try:
            self.session.apply_transform(
                matrix, use_selection=use_selection, label="变换点云"
            )
        except ValueError as exc:
            QMessageBox.warning(self, "变换失败", str(exc))
            return
        self._after_geometry_change()
        self._show_status("已应用变换 · Ctrl+Z 可撤销")
        self.viewer.setFocus()

    def show_downsample(self) -> None:
        self._stop_bag_playback()
        if self.session.cloud.count < 2:
            return
        dialog = VoxelDialog(self.session, self)
        if dialog.exec_() != dialog.Accepted:
            return
        error = None
        changed = False
        with wait_cursor():
            try:
                changed = self.session.voxel_downsample(dialog.voxel_size())
            except ValueError as exc:
                error = str(exc)
        if error is not None:
            QMessageBox.warning(self, "下采样失败", error)
            return
        if not changed:
            self._show_status("体素尺寸太小，没有点被删除", 4000)
            return
        self._after_geometry_change()
        self._show_status(
            f"下采样完成 · 当前 {self.session.cloud.count:,} 个点 · Ctrl+Z 可撤销"
        )
        self.viewer.setFocus()

    def show_denoise(self) -> None:
        self._stop_bag_playback()
        if self.session.cloud.count <= 2:
            return
        dialog = OutlierDialog(self.session, self)
        if dialog.exec_() != dialog.Accepted:
            return
        neighbors, std_ratio = dialog.parameters()
        error = None
        error_title = "去噪失败"
        changed = False
        with wait_cursor():
            try:
                changed = self.session.remove_statistical_outliers(neighbors, std_ratio)
            except RuntimeError as exc:
                error = str(exc)
                error_title = "无法去噪"
            except Exception as exc:
                error = str(exc)
        if error is not None:
            QMessageBox.warning(self, error_title, error)
            return
        if not changed:
            self._show_status("统计滤波未找到可删除的离群点", 4000)
            return
        self._after_geometry_change()
        self._show_status(
            f"去噪完成 · 当前 {self.session.cloud.count:,} 个点 · Ctrl+Z 可撤销"
        )
        self.viewer.setFocus()

    def undo(self) -> None:
        label = self.session.undo()
        if label is None:
            return
        self._after_geometry_change(refit=False)
        self._show_status(f"已撤销：{label}")
        self.viewer.setFocus()

    def redo(self) -> None:
        label = self.session.redo()
        if label is None:
            return
        self._after_geometry_change(refit=False)
        self._show_status(f"已重做：{label}")
        self.viewer.setFocus()

    def _after_geometry_change(self, *, refit: bool = False) -> None:
        cloud = self.session.cloud
        self.viewer.cloud_changed()
        self.sidebar.set_cloud(cloud, crop_box=self.viewer.crop_box())
        self.sidebar.update_selection(self.session.selection_count, cloud.count)
        self.sidebar.set_capabilities(cloud.has_colors, cloud.has_intensity)
        self._update_ui()
        if refit and cloud.count > 0:
            self.viewer.fit_view()

    # ------------------------------------------------------------------
    # Tool / view state
    # ------------------------------------------------------------------
    def _select_tool(self, tool: str) -> None:
        action = self.tool_actions.get(tool)
        if action is not None and not action.isChecked():
            action.setChecked(True)
        if tool == "box":
            if self.session.cloud.bounds is not None and self.viewer.crop_box() is None:
                self.viewer.set_crop_box_from_bounds(0.22)
                box = self.viewer.crop_box()
                if box is not None:
                    self.sidebar.set_crop_box(*box)
            self._set_show_crop_box(True)
            self.sidebar.focus_crop_section()
        self.viewer.set_tool(tool)
        self._show_status(f"{TOOL_LABELS[tool]}工具 · {self._tool_hint(tool)}", 5000)
        self.viewer.setFocus()

    @staticmethod
    def _tool_hint(tool: str) -> str:
        return {
            "orbit": "左键旋转，右键平移，滚轮缩放",
            "rect": "拖动框选，Shift 加选，Alt 减选",
            "lasso": "拖动绘制套索，Shift 加选，Alt 减选",
            "brush": "左键涂抹选择，右键擦除，[ ] 调整笔刷",
            "box": "在右侧设置裁剪盒范围",
        }[tool]

    def _set_show_grid(self, checked: bool) -> None:
        checked = bool(checked)
        self.viewer.set_show_grid(checked)
        self.grid_action.blockSignals(True)
        self.grid_action.setChecked(checked)
        self.grid_action.blockSignals(False)
        self.sidebar.grid_checkbox.blockSignals(True)
        self.sidebar.grid_checkbox.setChecked(checked)
        self.sidebar.grid_checkbox.blockSignals(False)

    def _set_crop_box_visible(self, checked: bool) -> None:
        self._set_show_crop_box(checked)

    def _set_show_crop_box(self, checked: bool) -> None:
        checked = bool(checked)
        self._crop_visible = checked
        self.viewer.set_show_crop_box(checked)
        self.crop_visible_action.blockSignals(True)
        self.crop_visible_action.setChecked(checked)
        self.crop_visible_action.blockSignals(False)
        self.sidebar.set_crop_visible_checked(checked)

    # ------------------------------------------------------------------
    # State updates
    # ------------------------------------------------------------------
    def _on_selection_changed(self) -> None:
        self.sidebar.update_selection(
            self.session.selection_count, self.session.cloud.count
        )
        self._update_actions()

    def _update_ui(self) -> None:
        self.sidebar.update_selection(
            self.session.selection_count, self.session.cloud.count
        )
        self._update_actions()
        self._update_title()

    def _update_actions(self) -> None:
        count = self.session.cloud.count
        selected = self.session.selection_count
        has_cloud = count > 0
        has_selection = selected > 0
        self.save_action.setEnabled(has_cloud)
        self.save_as_action.setEnabled(has_cloud)
        self.export_action.setEnabled(has_selection)
        self.delete_action.setEnabled(has_selection)
        self.keep_action.setEnabled(has_selection)
        self.clear_action.setEnabled(has_selection)
        self.invert_action.setEnabled(has_cloud)
        self.transform_action.setEnabled(has_cloud)
        self.downsample_action.setEnabled(count > 1)
        self.denoise_action.setEnabled(count > 2)
        self.undo_action.setEnabled(self.session.can_undo)
        self.redo_action.setEnabled(self.session.can_redo)
        self.undo_action.setToolTip(
            f"撤销：{self.session.next_undo_label}"
            if self.session.next_undo_label
            else "没有可撤销的操作"
        )
        self.redo_action.setToolTip(
            f"重做：{self.session.next_redo_label}"
            if self.session.next_redo_label
            else "没有可重做的操作"
        )
        self.info_label.setText(
            f"{count:,} 个点" + (f" · 选中 {selected:,}" if selected else " · 未选择")
        )

    def _update_title(self) -> None:
        cloud = self.session.cloud
        if self.bag_source is not None and self.bag_topic is not None:
            frame = self.bag_frame_index + 1
            total = max(self.bag_source.frame_count, 1)
            base = (
                f"{self.bag_source.display_name} · {self.bag_topic} · "
                f"帧 {frame}/{total} — 点云修改器"
            )
        elif cloud.count == 0 and not cloud.source_path and cloud.name in ("未命名点云", "点云"):
            base = "点云修改器"
        else:
            base = f"{cloud.display_name()} — 点云修改器"
        if self.session.dirty:
            base = "● " + base
        self.setWindowTitle(base)

    def _show_status(self, message: str, timeout: int = 5000) -> None:
        self.statusBar().showMessage(message, timeout)

    # ------------------------------------------------------------------
    # Drag & drop, closing, help
    # ------------------------------------------------------------------
    def _accepted_drop(self, urls) -> Optional[str]:
        for url in urls:
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if not path.exists():
                continue
            if path.is_dir():
                if is_bag_input(path):
                    return str(path)
                continue
            if (
                path.suffix.lower() in SUPPORTED_SUFFIXES
                or path.suffix.lower() in ROSBAG_EXTENSIONS
            ):
                return str(path)
        return None

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls() and self._accepted_drop(event.mimeData().urls()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802
        path = self._accepted_drop(event.mimeData().urls())
        if path:
            event.acceptProposedAction()
            self.open_path(path)
        else:
            event.ignore()

    def _open_dropped(self, path: str) -> None:
        self.open_path(path)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._load_worker is not None and self._load_worker.isRunning():
            QMessageBox.information(self, "正在读取", "点云文件仍在读取，请稍候再关闭。")
            event.ignore()
            return
        if self._confirm_discard():
            self._stop_bag_playback()
            if self.bag_source is not None:
                self.bag_source.close()
                self.bag_source = None
            event.accept()
        else:
            event.ignore()

    def show_shortcuts(self) -> None:
        text = """
        <table cellspacing="5">
        <tr><td><b>1 – 5</b></td><td>浏览 / 框选 / 套索 / 笔刷 / 裁剪盒</td></tr>
        <tr><td><b>左键拖动</b></td><td>旋转视图；选择工具中为框选 / 涂抹</td></tr>
        <tr><td><b>右键拖动</b></td><td>平移视图；笔刷工具中为擦除选择</td></tr>
        <tr><td><b>滚轮</b></td><td>缩放视图；Ctrl + 滚轮调整笔刷</td></tr>
        <tr><td><b>Shift / Alt</b></td><td>加选 / 减选（Ctrl 也可减选）</td></tr>
        <tr><td><b>Delete</b></td><td>删除选中点</td></tr>
        <tr><td><b>Ctrl+Z / Ctrl+Shift+Z</b></td><td>撤销 / 重做</td></tr>
        <tr><td><b>F / 双击</b></td><td>适应视图</td></tr>
        <tr><td><b>[ / ]</b></td><td>缩小 / 放大笔刷</td></tr>
        <tr><td><b>Esc</b></td><td>取消绘制或清除选择</td></tr>
        <tr><td><b>Ctrl+O / Ctrl+S</b></td><td>打开 / 保存</td></tr>
        <tr><td><b>Ctrl+Shift+O</b></td><td>打开 ROS Bag</td></tr>
        </table>
        """
        box = QMessageBox(self)
        box.setWindowTitle("快捷键参考")
        box.setTextFormat(Qt.RichText)
        box.setText(text)
        box.setStandardButtons(QMessageBox.Ok)
        box.exec_()

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            "关于点云修改器",
            "<h3>点云修改器 <span style='color:#58d6ba'>Point Cloud Studio</span></h3>"
            "<p>一个轻量的桌面点云查看与手动编辑工具。</p>"
            "<p>支持 PLY / PCD / XYZ / CSV / PTS / NPY，"
            "以及 ROS 1 / ROS 2 bag 点云话题。</p>"
            "<p style='color:#7b8da1'>框选、套索、笔刷选择 · 3D 裁剪盒 · "
            "撤销重做 · 变换 · 下采样 · 去噪 · bag 逐帧播放</p>",
        )
