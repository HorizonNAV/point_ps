from __future__ import annotations

import numpy as np

from pointps.cloud import PointCloud
from pointps.session import Session, make_transform_matrix


def make_cloud(n=10):
    points = np.column_stack(
        [np.arange(n), np.arange(n) * 2.0, np.arange(n) * 0.5]
    )
    colors = np.tile(np.array([[10, 20, 30]], dtype=np.uint8), (n, 1))
    intensity = np.arange(n, dtype=np.float32)
    return PointCloud(points=points, colors=colors, intensity=intensity)


def test_delete_selection_and_undo_redo():
    session = Session(make_cloud(10))
    session.selection[[1, 3, 5]] = True
    assert session.delete_selection()
    assert session.cloud.count == 7
    np.testing.assert_allclose(session.cloud.points[:, 0], [0, 2, 4, 6, 7, 8, 9])
    assert session.selection_count == 0

    label = session.undo()
    assert label is not None
    assert session.cloud.count == 10
    np.testing.assert_allclose(session.cloud.points[:, 0], np.arange(10))
    assert session.selection_count == 3
    assert session.selection[[1, 3, 5]].all()

    session.redo()
    assert session.cloud.count == 7


def test_remove_all_and_restore():
    session = Session(make_cloud(4))
    session.select_all()
    session.delete_selection()
    assert session.cloud.count == 0
    assert session.cloud.bounds is None
    session.undo()
    assert session.cloud.count == 4
    assert session.cloud.colors is not None
    assert session.cloud.intensity is not None


def test_keep_selection():
    session = Session(make_cloud(6))
    session.selection[[0, 4]] = True
    assert session.keep_selection()
    assert session.cloud.count == 2
    np.testing.assert_allclose(session.cloud.points[:, 0], [0, 4])
    assert session.selection_count == 2


def test_crop_box_inclusive_and_undo():
    session = Session(make_cloud(6))
    assert session.crop_box([1, 2, 0.5], [4, 8, 2], keep_inside=True)
    np.testing.assert_allclose(session.cloud.points[:, 0], [1, 2, 3, 4])
    session.undo()
    assert session.cloud.count == 6


def test_transform_and_undo():
    session = Session(make_cloud(5))
    matrix = make_transform_matrix(
        np.array([0.0, 0.0, 0.0]),
        translation=(1, 2, 3),
        rotation_deg=(0, 0, 90),
        scale=2.0,
    )
    original = session.cloud.points.copy()
    session.apply_transform(matrix)
    # (x,y,z) -> 2*(x,y,z) rotated 90 around Z -> (-2y, 2x, 2z) + translation
    np.testing.assert_allclose(
        session.cloud.points[1],
        [-2 * 2 + 1, 2 * 1 + 2, 2 * 0.5 + 3],
        atol=1e-10,
    )
    session.undo()
    np.testing.assert_allclose(session.cloud.points, original, atol=1e-10)


def test_selected_transform_only():
    session = Session(make_cloud(4))
    session.selection[[1, 2]] = True
    matrix = make_transform_matrix(
        np.array([1.5, 3.0, 0.75]), translation=(0, 0, 10)
    )
    session.apply_transform(matrix, use_selection=True)
    np.testing.assert_allclose(session.cloud.points[:, 2], [0, 10.5, 11.0, 1.5])
    assert session.selection_count == 2


def test_voxel_downsample():
    points = np.array(
        [[0.0, 0, 0], [0.1, 0, 0], [1.0, 0, 0], [1.1, 0, 0], [10, 0, 0]]
    )
    session = Session(PointCloud(points))
    assert session.voxel_downsample(0.5)
    assert session.cloud.count == 3
    session.undo()
    assert session.cloud.count == 5


def test_statistical_outlier_removal():
    rng = np.random.default_rng(2)
    points = rng.normal(0, 0.05, size=(300, 3))
    points = np.vstack([points, [[8.0, 8.0, 8.0]]])
    session = Session(PointCloud(points))
    changed = session.remove_statistical_outliers(neighbors=8, std_ratio=1.0)
    assert changed
    assert session.cloud.count < 301
    assert not np.allclose(session.cloud.points, [8.0, 8.0, 8.0])
