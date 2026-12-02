"""Application entry point."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QApplication

from . import __version__
from .icons import app_icon
from .mainwindow import MainWindow
from .theme import APP_STYLESHEET


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pointps",
        description="点云修改器 — 手动选择、裁剪、清理点云",
    )
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        help="启动时打开的点云文件（PLY / PCD / XYZ / CSV / PTS / NPY）",
    )
    parser.add_argument(
        "--version", action="version", version=f"Point Cloud Studio {__version__}"
    )
    return parser


def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    parser = build_parser()
    args, qt_args = parser.parse_known_args(argv)

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName("点云修改器")
    app.setApplicationDisplayName("点云修改器")
    app.setOrganizationName("Point Cloud Studio")
    app.setWindowIcon(app_icon())
    app.setStyle("Fusion")
    font = QFont("Noto Sans CJK SC", 10)
    font.setStyleHint(QFont.SansSerif)
    app.setFont(font)
    app.setStyleSheet(APP_STYLESHEET)

    window = MainWindow()
    window.show()
    if args.file is not None:
        QTimer.singleShot(50, lambda: window.open_path(args.file))
    return app.exec_()
