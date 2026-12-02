from __future__ import annotations

import numpy as np

from pointps.camera import Camera, build_depth_buffer, project_points


def test_projection_center_and_bounds():
    camera = Camera(np.array([0.0, 0.0, 0.0]), distance=10.0, yaw_deg=0, pitch_deg=0)
    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -10.0], [20.0, 0.0, 0.0]])
    projection = project_points(points, camera, 800, 600)
    # At yaw=0, eye is at +X. Target center projects to screen center.
    assert abs(projection.sx[0] - 400) < 1e-3
    assert abs(projection.sy[0] - 300) < 1e-3
    assert projection.valid[1]
    assert not projection.valid[2]


def test_visible_nearest_point():
    camera = Camera(np.array([0.0, 0.0, 0.0]), distance=10.0)
    eye, _, _, forward = camera.basis()
    points = np.vstack([eye + forward * 5.0, eye + forward * 20.0])
    projection = project_points(points, camera, 400, 300)
    _, _, visible = build_depth_buffer(projection)
    assert visible[0]
    assert not visible[1]  # farther point on the same ray is occluded


def test_fit_contains_bounds():
    camera = Camera(np.zeros(3))
    camera.fit((np.array([-1, -2, -3]), np.array([1, 2, 3])), aspect=1.5)
    assert camera.distance > 0
    assert np.allclose(camera.target, [0, 0, 0])


def test_polygon_mask():
    from PyQt5.QtCore import QPointF
    from pointps.viewer import _points_in_polygon

    x = np.array([0.0, 5.0, 9.0, 2.0, 8.0])
    y = np.array([0.0, 5.0, 9.0, 2.0, 8.0])
    polygon = [QPointF(1, 1), QPointF(6, 1), QPointF(6, 6), QPointF(1, 6)]
    result = _points_in_polygon(x, y, polygon)
    np.testing.assert_array_equal(result, [False, True, False, True, False])


def test_fit_places_bounding_box_inside_view():
    lo = np.array([-18.0, -12.0, -2.0])
    hi = np.array([22.0, 15.0, 6.0])
    camera = Camera(np.zeros(3))
    camera.fit((lo, hi), aspect=1.5)
    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    )
    projection = project_points(corners, camera, 900, 600)
    assert projection.valid.all()
    assert projection.sx.min() >= 0
    assert projection.sx.max() <= 900
    assert projection.sy.min() >= 0
    assert projection.sy.max() <= 600
