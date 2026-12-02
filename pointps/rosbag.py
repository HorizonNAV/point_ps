"""ROS 1 / ROS 2 bag access and PointCloud2 decoding.

The reader uses the pure-Python ``rosbags`` package so ROS does not need to
be sourced and both ROS 1 ``.bag`` files and ROS 2 bag directories can be
opened from the same application.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .cloud import PointCloud
from .io import _normalize_colors

ROSBAG_EXTENSIONS = (".bag", ".db3", ".mcap")

_POINT_TYPES = {
    "sensor_msgs/PointCloud2",
    "sensor_msgs/PointCloud",
    "livox_ros_driver/CustomMsg",
    "livox_ros_driver2/CustomMsg",
    "livox_ros_driver/msg/CustomMsg",
    "livox_ros_driver2/msg/CustomMsg",
}

_POINT_FIELD_TYPES = {
    1: "i1",  # INT8
    2: "u1",  # UINT8
    3: "i2",  # INT16
    4: "u2",  # UINT16
    5: "i4",  # INT32
    6: "u4",  # UINT32
    7: "f4",  # FLOAT32
    8: "f8",  # FLOAT64
}

_INTENSITY_NAMES = (
    "intensity",
    "i",
    "reflectivity",
    "reflectance",
    "scalar_intensity",
    "illumination",
)


class RosbagError(RuntimeError):
    pass


try:  # pragma: no cover - exercised through callers
    from rosbags.highlevel import AnyReader

    ROSBAGS_AVAILABLE = True
    ROSBAGS_IMPORT_ERROR: Optional[Exception] = None
except ImportError as _exc:  # pragma: no cover - depends on environment
    AnyReader = None  # type: ignore[assignment]
    ROSBAGS_AVAILABLE = False
    ROSBAGS_IMPORT_ERROR = _exc


def _normalize_type(msgtype: str) -> str:
    return msgtype.replace("/msg/", "/")


def is_point_type(msgtype: Optional[str]) -> bool:
    return bool(msgtype) and _normalize_type(msgtype) in _POINT_TYPES


def is_bag_input(path: str | Path) -> bool:
    path = Path(path)
    if path.is_dir():
        try:
            resolve_bag_paths(path)
        except (RosbagError, OSError):
            return False
        return True
    return path.suffix.lower() in ROSBAG_EXTENSIONS


def resolve_bag_paths(path: str | Path) -> tuple[list[Path], str]:
    """Resolve a bag file or directory to readable paths and a ROS label."""
    path = Path(path)
    if path.is_dir():
        children = list(path.iterdir())
        if (path / "metadata.yaml").exists() or any(
            child.suffix.lower() in (".db3", ".mcap") for child in children
        ):
            return [path], "ROS 2"
        bags = sorted(child for child in children if child.suffix.lower() == ".bag")
        if bags:
            return bags, "ROS 1"
        raise RosbagError(
            "该目录不是可识别的 ROS Bag：\n"
            "ROS 2 目录应包含 metadata.yaml 和 .db3/.mcap 文件；\n"
            "ROS 1 目录应包含 .bag 文件。"
        )
    suffix = path.suffix.lower()
    if suffix == ".bag":
        return [path], "ROS 1"
    if suffix in (".db3", ".mcap"):
        return [path], "ROS 2"
    raise RosbagError(f"不支持的文件：{path.name}（需要 .bag / .db3 / .mcap 或 ROS 2 Bag 目录）")


@dataclass
class BagTopic:
    topic: str
    msgtype: str
    count: int
    connections: list = field(repr=False)

    @property
    def short_type(self) -> str:
        return _normalize_type(self.msgtype)


@dataclass
class BagFrame:
    cloud: PointCloud
    index: int
    total: int
    bag_time_ns: int
    stamp_ns: int


@dataclass
class BagInfo:
    path: Path
    kind: str
    start_time_ns: int
    end_time_ns: int
    message_count: int

    @property
    def duration_s(self) -> float:
        return max(self.end_time_ns - self.start_time_ns, 0) / 1e9


class RosbagSource:
    """Open a bag, list point cloud topics, and load frames on demand."""

    def __init__(self, path: str | Path) -> None:
        if not ROSBAGS_AVAILABLE:
            raise RosbagError(
                "读取 ROS Bag 需要 rosbags：\n"
                "python3 -m pip install 'rosbags>=0.11,<0.12'"
            ) from ROSBAGS_IMPORT_ERROR
        self.path = Path(path)
        self.paths, self.kind = resolve_bag_paths(self.path)
        self._reader = AnyReader(self.paths)
        self._closed = False
        try:
            self._reader.open()
            start = int(self._reader.start_time or 0)
            end = int(self._reader.end_time or 0)
            self.info = BagInfo(
                path=self.path,
                kind=self.kind,
                start_time_ns=start,
                end_time_ns=end,
                message_count=int(self._reader.message_count),
            )
            self.topics: list[BagTopic] = []
            for name, info in self._reader.topics.items():
                if is_point_type(info.msgtype) and int(info.msgcount) > 0:
                    self.topics.append(
                        BagTopic(
                            topic=str(name),
                            msgtype=str(info.msgtype),
                            count=int(info.msgcount),
                            connections=list(info.connections),
                        )
                    )
            self.topics.sort(key=lambda item: item.topic)
        except Exception:
            self.close()
            raise
        self._selected: Optional[BagTopic] = None
        self._timestamps: Optional[np.ndarray] = None

    @property
    def display_name(self) -> str:
        return self.path.name

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        try:
            self._reader.close()
        except Exception:
            pass

    def available_topic_summary(self) -> str:
        if not self._reader.topics:
            return "（文件里没有话题）"
        lines = []
        for name, info in sorted(self._reader.topics.items()):
            lines.append(f"  {name}  ·  {_normalize_type(info.msgtype)}  ·  {info.msgcount} 条")
        return "\n".join(lines)

    def select_topic(self, topic: str) -> BagTopic:
        selected = next((item for item in self.topics if item.topic == topic), None)
        if selected is None:
            raise RosbagError(f"找不到点云话题：{topic}")
        timestamps: list[int] = []
        for _connection, timestamp, _raw in self._reader.messages(
            connections=selected.connections
        ):
            timestamps.append(int(timestamp))
        if not timestamps:
            raise RosbagError(f"话题 {topic} 中没有可读取的消息")
        self._selected = selected
        self._timestamps = np.asarray(timestamps, dtype=np.int64)
        return selected

    @property
    def selected_topic(self) -> Optional[BagTopic]:
        return self._selected

    @property
    def frame_count(self) -> int:
        return 0 if self._timestamps is None else int(len(self._timestamps))

    def frame_time_ns(self, index: int) -> int:
        if self._timestamps is None:
            raise RosbagError("尚未选择话题")
        return int(self._timestamps[int(index)])

    def load_frame(self, index: int) -> BagFrame:
        if self._selected is None or self._timestamps is None:
            raise RosbagError("尚未选择点云话题")
        index = int(index)
        total = len(self._timestamps)
        if index < 0 or index >= total:
            raise RosbagError(f"帧序号超出范围：{index + 1} / {total}")
        timestamp = int(self._timestamps[index])
        # Handle several messages sharing one timestamp by taking the correct
        # occurrence within that timestamp.
        first_same = int(np.searchsorted(self._timestamps, timestamp, side="left"))
        occurrence = index - first_same
        chosen = None
        for connection, stamp, rawdata in self._reader.messages(
            connections=self._selected.connections,
            start=timestamp,
            stop=timestamp + 1,
        ):
            if int(stamp) != timestamp:
                continue
            if occurrence > 0:
                occurrence -= 1
                continue
            chosen = (connection, stamp, rawdata)
            break
        if chosen is None:
            raise RosbagError(
                f"无法读取第 {index + 1} 帧（话题 {self._selected.topic}）"
            )
        connection, stamp, rawdata = chosen
        try:
            message = self._reader.deserialize(rawdata, connection.msgtype)
        except Exception as exc:
            raise RosbagError(
                f"无法反序列化 {_normalize_type(connection.msgtype)}：{exc}"
            ) from exc
        cloud = decode_point_message(message, connection.msgtype)
        cloud.name = self._selected.topic
        stamp_ns = _header_stamp_ns(message)
        if stamp_ns <= 0:
            stamp_ns = int(stamp)
        return BagFrame(
            cloud=cloud,
            index=index,
            total=total,
            bag_time_ns=int(stamp),
            stamp_ns=stamp_ns,
        )


def _header_stamp_ns(message) -> int:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None) if header is not None else None
    if stamp is None:
        return 0
    sec = getattr(stamp, "sec", getattr(stamp, "secs", 0)) or 0
    nsec = getattr(stamp, "nanosec", getattr(stamp, "nsecs", 0)) or 0
    try:
        return int(sec) * 1_000_000_000 + int(nsec)
    except (TypeError, ValueError):
        return 0


def decode_point_message(message, msgtype: str) -> PointCloud:
    normalized = _normalize_type(msgtype)
    if normalized == "sensor_msgs/PointCloud2":
        return _decode_pointcloud2(message)
    if normalized == "sensor_msgs/PointCloud":
        return _decode_pointcloud(message)
    if normalized in ("livox_ros_driver/CustomMsg", "livox_ros_driver2/CustomMsg"):
        return _decode_livox(message)
    raise RosbagError(f"暂不支持该消息类型的点云解码：{msgtype}")


def _cloud_from_fields(
    xyz: np.ndarray,
    colors: Optional[np.ndarray],
    intensity: Optional[np.ndarray],
) -> PointCloud:
    cloud = PointCloud(
        points=np.asarray(xyz, dtype=np.float64),
        colors=colors,
        intensity=None if intensity is None else np.asarray(intensity, dtype=np.float32),
    )
    cloud.dropped_invalid_points()
    return cloud


def _decode_pointcloud2(message) -> PointCloud:
    width = int(getattr(message, "width", 0))
    height = int(getattr(message, "height", 0))
    point_step = int(getattr(message, "point_step", 0))
    row_step = int(getattr(message, "row_step", 0)) or width * point_step
    if width <= 0 or height <= 0 or point_step <= 0:
        return _cloud_from_fields(np.zeros((0, 3)), None, None)

    raw = np.ascontiguousarray(
        np.asarray(message.data, dtype=np.uint8).reshape(-1)
    )
    required = (height - 1) * row_step + width * point_step
    if raw.size < required:
        raise RosbagError(
            f"PointCloud2 数据长度不足（需要 {required} 字节，实际 {raw.size} 字节）"
        )
    big = bool(getattr(message, "is_bigendian", False))
    byteorder = ">" if big else "<"
    fields = {str(field.name): field for field in getattr(message, "fields", [])}
    lower = {name.lower(): field for name, field in fields.items()}

    def field_array(field):
        dtype_code = _POINT_FIELD_TYPES.get(int(field.datatype))
        if dtype_code is None:
            raise RosbagError(f"不支持的 PointCloud2 字段类型：{field.datatype}")
        dtype = np.dtype(byteorder + dtype_code)
        count = max(int(field.count), 1)
        offset = int(field.offset)
        if offset + count * dtype.itemsize > point_step:
            raise RosbagError(f"PointCloud2 字段 {field.name} 超出 point_step")
        shape = (height, width) if count == 1 else (height, width, count)
        strides = (row_step, point_step) if count == 1 else (
            row_step,
            point_step,
            dtype.itemsize,
        )
        arr = np.ndarray(
            shape=shape,
            dtype=dtype,
            buffer=raw,
            offset=offset,
            strides=strides,
        )
        return arr.reshape(-1) if count == 1 else arr.reshape(-1, count)

    missing = [name for name in ("x", "y", "z") if name not in lower]
    if missing:
        raise RosbagError(f"PointCloud2 缺少字段：{', '.join(missing)}")
    x = field_array(lower["x"]).astype(np.float64, copy=False)
    y = field_array(lower["y"]).astype(np.float64, copy=False)
    z = field_array(lower["z"]).astype(np.float64, copy=False)
    xyz = np.column_stack([x, y, z])

    colors = None
    if all(name in lower for name in ("r", "g", "b")):
        colors = _normalize_colors(
            np.column_stack(
                [
                    field_array(lower["r"]).astype(np.float64, copy=False),
                    field_array(lower["g"]).astype(np.float64, copy=False),
                    field_array(lower["b"]).astype(np.float64, copy=False),
                ]
            )
        )
    else:
        packed_field = lower.get("rgb") or lower.get("rgba")
        if packed_field is not None:
            packed = field_array(packed_field)
            packed = _packed_uint32(packed, big)
            colors = np.column_stack(
                [
                    ((packed >> 16) & 0xFF),
                    ((packed >> 8) & 0xFF),
                    (packed & 0xFF),
                ]
            ).astype(np.uint8)

    intensity = None
    for name in _INTENSITY_NAMES:
        if name in lower:
            values = field_array(lower[name])
            if getattr(values, "ndim", 1) == 2:
                values = values[:, 0]
            intensity = np.asarray(values, dtype=np.float32).reshape(-1)
            break
    return _cloud_from_fields(xyz, colors, intensity)


def _packed_uint32(values: np.ndarray, big: bool) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim == 2:
        values = values[:, 0]
    if values.dtype.kind == "f":
        if values.dtype.itemsize != 4:
            raise RosbagError("Packed RGB 字段必须是 32 位")
        contiguous = np.ascontiguousarray(values)
        word_dtype = np.dtype(">u4" if big else "<u4")
        return contiguous.view(word_dtype).astype(np.uint32)
    if values.dtype.kind in "iu":
        if values.dtype.itemsize != 4:
            raise RosbagError("Packed RGB 字段必须是 32 位")
        return values.astype(np.uint32)
    raise RosbagError("Packed RGB 字段类型不受支持")


def _decode_pointcloud(message) -> PointCloud:
    points = list(getattr(message, "points", []))
    if not points:
        return _cloud_from_fields(np.zeros((0, 3)), None, None)
    xyz = np.empty((len(points), 3), dtype=np.float64)
    for i, point in enumerate(points):
        xyz[i, 0] = float(point.x)
        xyz[i, 1] = float(point.y)
        xyz[i, 2] = float(point.z)
    intensity = None
    for channel in getattr(message, "channels", []):
        name = str(getattr(channel, "name", "")).lower()
        if name in _INTENSITY_NAMES:
            values = np.asarray(getattr(channel, "values", []), dtype=np.float32)
            if len(values) == len(points):
                intensity = values
            break
    return _cloud_from_fields(xyz, None, intensity)


def _decode_livox(message) -> PointCloud:
    points = list(getattr(message, "points", []))
    if not points:
        return _cloud_from_fields(np.zeros((0, 3)), None, None)
    xyz = np.empty((len(points), 3), dtype=np.float64)
    intensity = np.empty(len(points), dtype=np.float32)
    for i, point in enumerate(points):
        xyz[i, 0] = float(point.x)
        xyz[i, 1] = float(point.y)
        xyz[i, 2] = float(point.z)
        intensity[i] = float(getattr(point, "reflectivity", 0.0))
    return _cloud_from_fields(xyz, None, intensity)


def format_bag_time(seconds: float) -> str:
    """Format seconds as mm:ss.mmm (or h:mm:ss.mmm for long bags)."""
    seconds = max(float(seconds), 0.0)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hours:
        return f"{hours}:{minutes:02d}:{secs:06.3f}"
    return f"{minutes:02d}:{secs:06.3f}"
