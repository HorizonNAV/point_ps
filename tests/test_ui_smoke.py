from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from pointps.cloud import PointCloud


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    application.setStyle("Fusion")
    yield application


def test_window_load_select_delete_undo(app, tmp_path: Path):
    from pointps.mainwindow import MainWindow

    rng = np.random.default_rng(0)
    points = rng.uniform(-5, 5, size=(6000, 3))
    cloud = PointCloud(points=points, name="smoke")

    window = MainWindow()
    window.resize(1280, 800)
    window.show()
    app.processEvents()
    window._adopt_cloud(cloud, status_prefix="测试")
    app.processEvents()
    window.viewer.fit_view()
    app.processEvents()
    assert window.viewer._render_count == 6000
    assert not window.grab().isNull()

    window._select_tool("rect")
    viewer = window.viewer
    QTest.mousePress(viewer, Qt.LeftButton, Qt.NoModifier, QPoint(300, 180))
    QTest.mouseMove(viewer, QPoint(650, 460), 5)
    QTest.mouseRelease(viewer, Qt.LeftButton, Qt.NoModifier, QPoint(650, 460))
    app.processEvents()
    assert window.session.selection_count > 0

    selected = window.session.selection_count
    window.delete_selection()
    app.processEvents()
    assert window.session.cloud.count < 6000
    window.undo()
    app.processEvents()
    assert window.session.cloud.count == 6000
    assert not window.grab().isNull()

    target = tmp_path / "smoke.ply"
    assert window._save_to(target, mark_saved=True)
    assert target.exists()
    window.hide()
    window.deleteLater()
    app.processEvents()
    assert selected > 0
