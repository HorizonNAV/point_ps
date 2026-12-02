from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

rosbags = pytest.importorskip("rosbags")

from rosbags.rosbag1 import Writer as Ros1Writer  # noqa: E402
from rosbags.rosbag2 import Writer as Ros2Writer  # noqa: E402
from rosbags.typesys import Stores, get_typestore  # noqa: E402

from pointps.rosbag import RosbagSource, format_bag_time, is_bag_input  # noqa: E402


def _make_pointcloud2(typestore, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    Header = typestore.types["std_msgs/msg/Header"]
    Time = typestore.types["builtin_interfaces/msg/Time"]
    PointField = typestore.types["sensor_msgs/msg/PointField"]
    PointCloud2 = typestore.types["sensor_msgs/msg/PointCloud2"]

    xyz = rng.normal(size=(n, 3)).astype(np.float32)
    intensity = rng.random(n).astype(np.float32)
    colors = rng.integers(0, 256, size=(n, 3), dtype=np.uint8)
    packed = (
        (colors[:, 0].astype(np.uint32) << 16)
        | (colors[:, 1].astype(np.uint32) << 8)
        | colors[:, 2].astype(np.uint32)
    )

    dtype = np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("rgb", "<f4")]
    )
    data = np.empty(n, dtype=dtype)
    data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    data["intensity"] = intensity
    data["rgb"] = packed.view(np.float32)
    fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
        PointField(name="rgb", offset=16, datatype=PointField.FLOAT32, count=1),
    ]
    header_kwargs = {"stamp": Time(sec=100, nanosec=0), "frame_id": "map"}
    if "seq" in Header.__init__.__code__.co_varnames:
        header_kwargs["seq"] = 0
    message = PointCloud2(
        header=Header(**header_kwargs),
        height=1,
        width=n,
        fields=fields,
        is_bigendian=False,
        point_step=20,
        row_step=20 * n,
        data=np.frombuffer(data.tobytes(), dtype=np.uint8),
        is_dense=True,
    )
    return message, xyz, colors, intensity


def _write_ros2(path: Path, frames: int = 5, topic: str = "/lidar/points") -> None:
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    with Ros2Writer(path, version=9) as writer:
        connection = writer.add_connection(
            topic, "sensor_msgs/msg/PointCloud2", typestore=typestore
        )
        for index in range(frames):
            message, _, _, _ = _make_pointcloud2(typestore, 6, index)
            message.header.stamp.sec = 100 + index
            writer.write(
                connection,
                (100 + index) * 1_000_000_000,
                typestore.serialize_cdr(message, "sensor_msgs/msg/PointCloud2"),
            )


def _write_ros1(path: Path, frames: int = 3) -> None:
    typestore = get_typestore(Stores.ROS1_NOETIC)
    with Ros1Writer(path) as writer:
        connection = writer.add_connection(
            "/velodyne_points", "sensor_msgs/msg/PointCloud2", typestore=typestore
        )
        for index in range(frames):
            message, _, _, _ = _make_pointcloud2(typestore, 4, index)
            message.header.stamp.sec = 200 + index
            writer.write(
                connection,
                (200 + index) * 1_000_000_000,
                typestore.serialize_ros1(message, "sensor_msgs/msg/PointCloud2"),
            )


def test_ros2_bag_topics_and_frames(tmp_path: Path):
    path = tmp_path / "ros2_bag"
    _write_ros2(path)
    assert is_bag_input(path)
    source = RosbagSource(path)
    try:
        assert source.kind == "ROS 2"
        assert source.frame_count == 0
        assert len(source.topics) == 1
        topic = source.topics[0]
        assert topic.topic == "/lidar/points"
        assert topic.count == 5
        assert topic.short_type == "sensor_msgs/PointCloud2"

        source.select_topic(topic.topic)
        assert source.frame_count == 5
        frame = source.load_frame(2)
        assert frame.total == 5
        assert frame.index == 2
        assert frame.cloud.count == 6
        assert frame.cloud.has_colors
        assert frame.cloud.has_intensity
        assert frame.bag_time_ns == 102_000_000_000
        assert frame.stamp_ns == 102_000_000_000
        assert source.frame_time_ns(2) == 102_000_000_000
        assert source.selected_topic is not None
    finally:
        source.close()


def test_ros2_single_db3_and_ros1_bag(tmp_path: Path):
    ros2 = tmp_path / "ros2"
    _write_ros2(ros2, frames=2)
    db3 = next(ros2.glob("*.db3"))
    assert is_bag_input(db3)
    source = RosbagSource(db3)
    try:
        assert source.kind == "ROS 2"
        source.select_topic(source.topics[0].topic)
        assert source.frame_count == 2
    finally:
        source.close()

    bag = tmp_path / "test.bag"
    _write_ros1(bag)
    assert is_bag_input(bag)
    source = RosbagSource(bag)
    try:
        assert source.kind == "ROS 1"
        assert len(source.topics) == 1
        source.select_topic("/velodyne_points")
        assert source.frame_count == 3
        frame = source.load_frame(0)
        assert frame.cloud.count == 4
        assert frame.cloud.has_colors
        assert frame.stamp_ns == 200_000_000_000
    finally:
        source.close()


def test_bag_without_point_topics(tmp_path: Path):
    path = tmp_path / "chatter"
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    String = typestore.types["std_msgs/msg/String"]
    with Ros2Writer(path, version=9) as writer:
        connection = writer.add_connection(
            "/chatter", "std_msgs/msg/String", typestore=typestore
        )
        message = String(data="hello")
        writer.write(
            connection,
            1_000_000_000,
            typestore.serialize_cdr(message, "std_msgs/msg/String"),
        )
    source = RosbagSource(path)
    try:
        assert source.topics == []
        assert "/chatter" in source.available_topic_summary()
    finally:
        source.close()


def test_ros1_directory_of_bags(tmp_path: Path):
    folder = tmp_path / "split_bags"
    folder.mkdir()
    _write_ros1(folder / "a.bag", frames=1)
    _write_ros1(folder / "b.bag", frames=2)
    assert is_bag_input(folder)
    source = RosbagSource(folder)
    try:
        assert source.kind == "ROS 1"
        assert len(source.topics) == 1
        assert source.topics[0].count == 3
        source.select_topic(source.topics[0].topic)
        assert source.frame_count == 3
    finally:
        source.close()


def test_format_bag_time():
    assert format_bag_time(0) == "00:00.000"
    assert format_bag_time(62.345) == "01:02.345"
    assert format_bag_time(3661.5) == "1:01:01.500"


def test_decode_ros1_pointcloud_and_livox_messages():
    from types import SimpleNamespace

    from pointps.rosbag import decode_point_message

    points = [
        SimpleNamespace(x=1.0, y=2.0, z=3.0),
        SimpleNamespace(x=-1.0, y=-2.0, z=-3.0),
    ]
    message = SimpleNamespace(
        points=points,
        channels=[SimpleNamespace(name="intensity", values=[0.25, 0.75])],
    )
    cloud = decode_point_message(message, "sensor_msgs/PointCloud")
    np.testing.assert_allclose(cloud.points, [[1, 2, 3], [-1, -2, -3]])
    np.testing.assert_allclose(cloud.intensity, [0.25, 0.75])

    livox_points = [
        SimpleNamespace(x=0.5, y=1.5, z=2.5, reflectivity=10.0),
        SimpleNamespace(x=-0.5, y=-1.5, z=-2.5, reflectivity=20.0),
    ]
    livox = decode_point_message(
        SimpleNamespace(points=livox_points), "livox_ros_driver/msg/CustomMsg"
    )
    np.testing.assert_allclose(livox.points, [[0.5, 1.5, 2.5], [-0.5, -1.5, -2.5]])
    np.testing.assert_allclose(livox.intensity, [10.0, 20.0])


def test_decode_big_endian_organized_pointcloud2():
    from types import SimpleNamespace

    from pointps.rosbag import decode_point_message

    dtype = np.dtype(
        [("x", ">f4"), ("y", ">f4"), ("z", ">f4"), ("padding", "u1", 4)]
    )
    data = np.zeros(4, dtype=dtype)
    data["x"] = [1, 2, 3, 4]
    data["y"] = [5, 6, 7, 8]
    data["z"] = [9, 10, 11, 12]
    fields = [
        SimpleNamespace(name="x", offset=0, datatype=7, count=1),
        SimpleNamespace(name="y", offset=4, datatype=7, count=1),
        SimpleNamespace(name="z", offset=8, datatype=7, count=1),
    ]
    message = SimpleNamespace(
        width=2,
        height=2,
        point_step=16,
        row_step=32,
        fields=fields,
        is_bigendian=True,
        data=np.frombuffer(data.tobytes(), dtype=np.uint8),
    )
    cloud = decode_point_message(message, "sensor_msgs/msg/PointCloud2")
    assert cloud.count == 4
    np.testing.assert_allclose(cloud.points[2], [3, 7, 11])
    assert cloud.colors is None


def test_ros2_mcap_bag(tmp_path: Path):
    from rosbags.rosbag2.enums import StoragePlugin

    path = tmp_path / "mcap_bag"
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    with Ros2Writer(path, version=9, storage_plugin=StoragePlugin.MCAP) as writer:
        connection = writer.add_connection(
            "/lidar/points", "sensor_msgs/msg/PointCloud2", typestore=typestore
        )
        message, _, _, _ = _make_pointcloud2(typestore, 5, 0)
        writer.write(
            connection,
            5_000_000_000,
            typestore.serialize_cdr(message, "sensor_msgs/msg/PointCloud2"),
        )
    assert is_bag_input(path)
    mcap = next(path.glob("*.mcap"))
    source = RosbagSource(mcap)
    try:
        source.select_topic("/lidar/points")
        assert source.frame_count == 1
        assert source.load_frame(0).cloud.count == 5
    finally:
        source.close()
