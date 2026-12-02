from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pointps.cloud import PointCloud
from pointps.io import load_point_cloud, save_point_cloud


@pytest.fixture()
def cloud():
    rng = np.random.default_rng(42)
    points = rng.normal(size=(120, 3)).astype(np.float64)
    colors = rng.integers(0, 256, size=(120, 3), dtype=np.uint8)
    intensity = rng.random(120).astype(np.float32)
    return PointCloud(points=points, colors=colors, intensity=intensity, name="test")


@pytest.mark.parametrize("suffix", [".ply", ".pcd", ".xyz", ".csv", ".pts", ".npy", ".npz"])
def test_roundtrip(tmp_path: Path, cloud: PointCloud, suffix: str):
    path = tmp_path / f"cloud{suffix}"
    save_point_cloud(cloud, path)
    loaded = load_point_cloud(path)
    assert loaded.count == cloud.count
    np.testing.assert_allclose(loaded.points, cloud.points, atol=2e-5)
    if suffix in (".ply", ".pcd", ".xyz", ".csv", ".pts", ".npz"):
        assert loaded.colors is not None
        np.testing.assert_array_equal(loaded.colors, cloud.colors)
    if suffix in (".ply", ".pcd", ".csv", ".pts", ".npz"):
        assert loaded.intensity is not None
        np.testing.assert_allclose(loaded.intensity, cloud.intensity, atol=1e-6)


def test_ascii_ply_with_properties(tmp_path: Path):
    path = tmp_path / "ascii.ply"
    path.write_text(
        """ply
format ascii 1.0
comment generated
element vertex 3
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property float intensity
end_header
0 0 0 255 0 0 0.5
1 2 3 0 255 0 1.0
-1 -2 -3 0 0 255 1.5
""",
        encoding="utf-8",
    )
    cloud = load_point_cloud(path)
    assert cloud.count == 3
    np.testing.assert_allclose(cloud.points[1], [1, 2, 3])
    np.testing.assert_array_equal(cloud.colors, [[255, 0, 0], [0, 255, 0], [0, 0, 255]])
    np.testing.assert_allclose(cloud.intensity, [0.5, 1.0, 1.5])


def test_ascii_pcd(tmp_path: Path):
    path = tmp_path / "ascii.pcd"
    path.write_text(
        """# .PCD v0.7
VERSION 0.7
FIELDS x y z intensity
SIZE 4 4 4 4
TYPE F F F F
COUNT 1 1 1 1
WIDTH 2
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS 2
DATA ascii
0 1 2 0.25
3 4 5 0.75
""",
        encoding="utf-8",
    )
    cloud = load_point_cloud(path)
    assert cloud.count == 2
    np.testing.assert_allclose(cloud.points, [[0, 1, 2], [3, 4, 5]])
    np.testing.assert_allclose(cloud.intensity, [0.25, 0.75])


def test_csv_header_with_named_columns(tmp_path: Path):
    path = tmp_path / "named.csv"
    path.write_text(
        "x,y,z,red,green,blue,intensity\n"
        "1,2,3,10,20,30,0.5\n"
        "4,5,6,40,50,60,0.8\n",
        encoding="utf-8",
    )
    cloud = load_point_cloud(path)
    np.testing.assert_allclose(cloud.points, [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(cloud.colors, [[10, 20, 30], [40, 50, 60]])
    np.testing.assert_allclose(cloud.intensity, [0.5, 0.8])


def test_packed_pcd_rgb_and_binary(tmp_path: Path):
    rng = np.random.default_rng(1)
    points = rng.normal(size=(20, 3))
    colors = rng.integers(0, 256, size=(20, 3), dtype=np.uint8)
    cloud = PointCloud(points=points, colors=colors)
    path = tmp_path / "packed.pcd"
    save_point_cloud(cloud, path)
    loaded = load_point_cloud(path)
    assert loaded.count == 20
    np.testing.assert_allclose(loaded.points, points, atol=1e-5)
    np.testing.assert_array_equal(loaded.colors, colors)


def test_big_endian_binary_ply(tmp_path: Path):
    dtype = np.dtype([("x", ">f4"), ("y", ">f4"), ("z", ">f4"), ("red", "u1")])
    values = np.array([(1.0, 2.0, 3.0, 200)], dtype=dtype)
    header = (
        "ply\nformat binary_big_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nend_header\n"
    ).encode("ascii")
    path = tmp_path / "big.ply"
    path.write_bytes(header + values.tobytes())
    cloud = load_point_cloud(path)
    np.testing.assert_allclose(cloud.points, [[1, 2, 3]])
    np.testing.assert_array_equal(cloud.colors, [[200, 0, 0]])


def test_nonfinite_points_are_removed(tmp_path: Path):
    path = tmp_path / "bad.xyz"
    path.write_text("1 2 3\nnan 0 0\n4 5 6\n", encoding="utf-8")
    cloud = load_point_cloud(path)
    assert cloud.count == 2
    assert np.isfinite(cloud.points).all()
