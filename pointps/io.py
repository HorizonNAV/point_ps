"""Point cloud file input/output.

Supported formats: PLY (ASCII / binary), PCD (ASCII / binary), XYZ / TXT /
CSV / PTS, NPY and NPZ.  The writer focuses on interoperable PLY, PCD and
CSV; selected points are exported through the same functions.
"""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Optional

import numpy as np

from .cloud import PointCloud


class PointCloudIOError(ValueError):
    """Raised when a point cloud file cannot be read or written."""


SUPPORTED_SUFFIXES = (".ply", ".pcd", ".xyz", ".txt", ".csv", ".pts", ".npy", ".npz")
FILE_FILTER = (
    "点云文件 (*.ply *.pcd *.xyz *.txt *.csv *.pts *.npy *.npz);;"
    "PLY (*.ply);;PCD (*.pcd);;文本点云 (*.xyz *.txt *.csv *.pts);;"
    "NumPy (*.npy *.npz);;所有文件 (*)"
)
OPEN_FILE_FILTER = (
    "点云与 ROS Bag (*.ply *.pcd *.xyz *.txt *.csv *.pts *.npy *.npz "
    "*.bag *.db3 *.mcap);;"
    "点云文件 (*.ply *.pcd *.xyz *.txt *.csv *.pts *.npy *.npz);;"
    "ROS Bag (*.bag *.db3 *.mcap);;"
    "PLY (*.ply);;PCD (*.pcd);;文本点云 (*.xyz *.txt *.csv *.pts);;"
    "NumPy (*.npy *.npz);;所有文件 (*)"
)
ROS_BAG_FILTER = "ROS Bag (*.bag *.db3 *.mcap);;所有文件 (*)"

_PLY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}

_COLOR_ALIASES = {
    "red": "r",
    "r": "r",
    "diffuse_red": "r",
    "col_red": "r",
    "green": "g",
    "g": "g",
    "diffuse_green": "g",
    "col_green": "g",
    "blue": "b",
    "b": "b",
    "diffuse_blue": "b",
    "col_blue": "b",
}

_INTENSITY_ALIASES = {
    "intensity",
    "scalar_intensity",
    "scalar",
    "quality",
    "reflectance",
    "i",
}


def load_point_cloud(path: str | Path) -> PointCloud:
    path = Path(path)
    if not path.exists():
        raise PointCloudIOError(f"文件不存在：{path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise PointCloudIOError(
            f"不支持的文件格式：{suffix or '无扩展名'}\n"
            f"支持：{', '.join(SUPPORTED_SUFFIXES)}"
        )
    try:
        if suffix == ".ply":
            cloud = _read_ply(path)
        elif suffix == ".pcd":
            cloud = _read_pcd(path)
        elif suffix in (".xyz", ".txt", ".csv", ".pts"):
            cloud = _read_text(path)
        elif suffix in (".npy", ".npz"):
            cloud = _read_numpy(path)
        else:  # pragma: no cover - guarded above
            raise PointCloudIOError("未知格式")
    except PointCloudIOError:
        raise
    except Exception as exc:
        raise PointCloudIOError(f"读取 {path.name} 失败：{exc}") from exc

    cloud.name = path.stem or "点云"
    cloud.source_path = str(path)
    cloud.dropped_invalid_points()
    return cloud


def save_point_cloud(cloud: PointCloud, path: str | Path) -> None:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise PointCloudIOError(
            f"无法按 {suffix or '无扩展名'} 保存。支持：{', '.join(SUPPORTED_SUFFIXES)}"
        )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if suffix == ".ply":
            _write_ply(path, cloud)
        elif suffix == ".pcd":
            _write_pcd(path, cloud)
        elif suffix in (".xyz", ".txt", ".csv", ".pts"):
            _write_text(path, cloud)
        elif suffix in (".npy", ".npz"):
            _write_numpy(path, cloud)
    except PointCloudIOError:
        raise
    except Exception as exc:
        raise PointCloudIOError(f"保存 {path.name} 失败：{exc}") from exc


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _normalize_colors(values) -> Optional[np.ndarray]:
    if values is None:
        return None
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    if values.ndim == 1:
        if values.size % 3:
            return None
        values = values.reshape(-1, 3)
    if values.shape[1] < 3:
        return None
    values = values[:, :3]
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros((values.shape[0], 3), dtype=np.uint8)
    vmax = float(np.nanmax(values))
    if vmax <= 1.001 and float(np.nanmin(values)) >= 0.0:
        values = values * 255.0
    elif vmax > 255.0:
        if vmax <= 65535.0:
            values = values / 257.0
        else:
            values = np.clip(values, 0, 255)
    values = np.nan_to_num(values, nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _looks_like_rgb(values) -> bool:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 3 or values.shape[0] == 0:
        return False
    sample = values[: min(len(values), 4096), :3]
    sample = sample[np.isfinite(sample).all(axis=1)]
    if sample.shape[0] == 0:
        return False
    return bool(sample.min() >= 0.0 and sample.max() <= 255.001)


def _cloud_from_arrays(
    points,
    colors=None,
    intensity=None,
    *,
    name: str = "点云",
    source_path: str | None = None,
) -> PointCloud:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim == 1:
        if points.size == 0:
            points = points.reshape(0, 3)
        else:
            points = points.reshape(1, -1)
    if points.ndim != 2 or points.shape[1] < 3:
        raise PointCloudIOError("文件中的坐标列数不足（至少需要 X Y Z）")
    points = points[:, :3]
    colors = _normalize_colors(colors)
    if intensity is not None:
        intensity = np.asarray(intensity, dtype=np.float64).reshape(-1)
        if len(intensity) != len(points):
            intensity = None
    if colors is not None and len(colors) != len(points):
        colors = None
    if intensity is not None and len(intensity) != len(points):
        intensity = None
    finite = np.isfinite(points).all(axis=1)
    if not finite.all():
        points = points[finite]
        colors = None if colors is None else colors[finite]
        intensity = None if intensity is None else intensity[finite]
    return PointCloud(
        points=points,
        colors=colors,
        intensity=None if intensity is None else intensity.astype(np.float32),
        name=name,
        source_path=source_path,
    )


def _canonical_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


# ---------------------------------------------------------------------------
# PLY
# ---------------------------------------------------------------------------


def _read_ply(path: Path) -> PointCloud:
    with path.open("rb") as fh:
        first = fh.readline()
        if not first.startswith(b"ply"):
            raise PointCloudIOError("不是有效的 PLY 文件（缺少 ply 文件头）")
        fmt = None
        elements: list[dict] = []
        current = None
        while True:
            raw = fh.readline()
            if not raw:
                raise PointCloudIOError("PLY 文件头不完整")
            try:
                line = raw.decode("ascii", errors="strict").strip()
            except UnicodeDecodeError as exc:
                raise PointCloudIOError("PLY 文件头不是 ASCII") from exc
            if not line or line.startswith("comment") or line.startswith("obj_info"):
                continue
            parts = line.split()
            key = parts[0].lower()
            if key == "format" and len(parts) >= 2:
                fmt = parts[1].lower()
            elif key == "element" and len(parts) >= 3:
                current = {"name": parts[1], "count": int(parts[2]), "properties": []}
                elements.append(current)
            elif key == "property" and current is not None:
                if len(parts) >= 2 and parts[1].lower() == "list":
                    current["properties"].append(
                        {"list": True, "count_type": parts[2], "item_type": parts[3], "name": parts[4]}
                    )
                elif len(parts) >= 3:
                    current["properties"].append(
                        {"list": False, "type": parts[1].lower(), "name": parts[2]}
                    )
            elif key == "end_header":
                break

        if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
            raise PointCloudIOError(f"不支持的 PLY 格式：{fmt}")
        vertex = next((e for e in elements if e["name"] == "vertex"), None)
        if vertex is None:
            raise PointCloudIOError("PLY 文件中没有 vertex 元素")
        if elements and elements[0] is not vertex:
            raise PointCloudIOError("仅支持 vertex 位于文件首个元素的 PLY")
        if any(prop.get("list") for prop in vertex["properties"]):
            raise PointCloudIOError("暂不支持带 list 属性的顶点 PLY")

        count = int(vertex["count"])
        props = vertex["properties"]
        names = [p["name"] for p in props]
        canonical = {_canonical_name(n): i for i, n in enumerate(names)}

        if fmt == "ascii":
            if count == 0:
                rows = np.zeros((0, len(props)), dtype=np.float64)
            else:
                rows = np.loadtxt(
                    fh,
                    dtype=np.float64,
                    comments="#",
                    max_rows=count,
                    ndmin=2,
                )
                if rows.shape[1] < len(props):
                    raise PointCloudIOError("PLY 顶点数据列数不足")
                rows = rows[:, : len(props)]
        else:
            endian = "<" if fmt == "binary_little_endian" else ">"
            dtype_fields = []
            try:
                for prop in props:
                    code = _PLY_TYPES[prop["type"]]
                    dtype_fields.append((prop["name"], endian + code))
            except KeyError as exc:
                raise PointCloudIOError(f"不支持 PLY 属性类型：{exc}") from exc
            dtype = np.dtype(dtype_fields)
            raw = fh.read(count * dtype.itemsize)
            if len(raw) < count * dtype.itemsize:
                raise PointCloudIOError("PLY 二进制顶点数据不完整")
            table = np.frombuffer(raw, dtype=dtype, count=count)
            rows = None

        def column(name_aliases):
            for alias in name_aliases:
                if alias in canonical:
                    idx = canonical[alias]
                    if rows is not None:
                        return rows[:, idx]
                    return table[names[idx]]
            return None

        xyz_columns = [column(["x"]), column(["y"]), column(["z"])]
        if any(v is None for v in xyz_columns):
            raise PointCloudIOError("PLY 顶点缺少 x/y/z 属性")
        xyz = np.column_stack(xyz_columns)

        color_columns = {}
        for canonical_name, channel in _COLOR_ALIASES.items():
            if canonical_name in canonical:
                idx = canonical[canonical_name]
                color_columns.setdefault(channel, rows[:, idx] if rows is not None else table[names[idx]])
        colors = None
        if color_columns:
            zeros = np.zeros(len(xyz), dtype=np.float64)
            colors = np.column_stack(
                [color_columns.get(ch, zeros) for ch in "rgb"]
            )

        intensity = None
        for alias in _INTENSITY_ALIASES:
            if alias in canonical:
                idx = canonical[alias]
                intensity = rows[:, idx] if rows is not None else table[names[idx]]
                break

        return _cloud_from_arrays(xyz, colors, intensity, name=path.stem)


def _write_ply(path: Path, cloud: PointCloud) -> None:
    n = cloud.count
    fields = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
    if cloud.colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if cloud.intensity is not None:
        fields += [("intensity", "<f4")]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header += [f"property {_numpy_to_ply_type(code)} {name}" for name, code in fields]
    header.append("end_header")
    data = np.empty(n, dtype=np.dtype(fields))
    data["x"] = cloud.points[:, 0]
    data["y"] = cloud.points[:, 1]
    data["z"] = cloud.points[:, 2]
    if cloud.colors is not None:
        data["red"] = cloud.colors[:, 0]
        data["green"] = cloud.colors[:, 1]
        data["blue"] = cloud.colors[:, 2]
    if cloud.intensity is not None:
        data["intensity"] = cloud.intensity
    with path.open("wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(data.tobytes(order="C"))


def _numpy_to_ply_type(code: str) -> str:
    code = code.lstrip("<>=|")
    return {
        "u1": "uchar",
        "i1": "char",
        "u2": "ushort",
        "i2": "short",
        "u4": "uint",
        "i4": "int",
        "f4": "float",
        "f8": "double",
    }[code]


# ---------------------------------------------------------------------------
# PCD
# ---------------------------------------------------------------------------


def _pcd_numpy_type(size: int, kind: str):
    kind = kind.upper()
    return {
        ("1", "I"): "i1",
        ("2", "I"): "i2",
        ("4", "I"): "i4",
        ("8", "I"): "i8",
        ("1", "U"): "u1",
        ("2", "U"): "u2",
        ("4", "U"): "u4",
        ("8", "U"): "u8",
        ("4", "F"): "f4",
        ("8", "F"): "f8",
    }.get((str(size), kind))


def _read_pcd(path: Path) -> PointCloud:
    header: dict[str, list[str]] = {}
    with path.open("rb") as fh:
        while True:
            raw = fh.readline()
            if not raw:
                raise PointCloudIOError("PCD 文件头不完整")
            line = raw.decode("ascii", errors="replace").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            key = parts[0].upper()
            header[key] = parts[1:]
            if key == "DATA":
                break
        fields = header.get("FIELDS", [])
        if not fields:
            raise PointCloudIOError("PCD 文件缺少 FIELDS")
        sizes = [int(v) for v in header.get("SIZE", ["4"] * len(fields))]
        types = [v.upper() for v in header.get("TYPE", ["F"] * len(fields))]
        counts = [int(v) for v in header.get("COUNT", ["1"] * len(fields))]
        if not (len(fields) == len(sizes) == len(types) == len(counts)):
            raise PointCloudIOError("PCD 文件头字段数量不一致")
        points_count = int(header.get("POINTS", ["0"])[0])
        if points_count == 0:
            width = int(header.get("WIDTH", ["0"])[0])
            height = int(header.get("HEIGHT", ["1"])[0])
            points_count = width * height
        data_kind = header["DATA"][0].lower()
        if data_kind == "binary_compressed":
            raise PointCloudIOError("暂不支持 binary_compressed PCD，请先转换为 binary 或 ascii")

        if data_kind == "ascii":
            if points_count:
                rows = np.loadtxt(fh, dtype=np.float64, comments="#", max_rows=points_count, ndmin=2)
            else:
                rows = np.zeros((0, sum(counts)), dtype=np.float64)
            columns = []
            offset = 0
            for count in counts:
                columns.append(rows[:, offset : offset + count])
                offset += count
            table = None
        elif data_kind == "binary":
            dtype_fields = []
            for name, size, kind, count in zip(fields, sizes, types, counts):
                code = _pcd_numpy_type(size, kind)
                if code is None:
                    raise PointCloudIOError(f"不支持的 PCD 字段类型：{name} {kind}{size}")
                if count == 1:
                    dtype_fields.append((name, "<" + code))
                else:
                    dtype_fields.append((name, "<" + code, (count,)))
            dtype = np.dtype(dtype_fields)
            raw = fh.read(points_count * dtype.itemsize)
            if len(raw) < points_count * dtype.itemsize:
                raise PointCloudIOError("PCD 二进制数据不完整")
            table = np.frombuffer(raw, dtype=dtype, count=points_count)
            rows = None
        else:
            raise PointCloudIOError(f"不支持的 PCD DATA 类型：{data_kind}")

        def get(name: str):
            if name not in fields:
                return None
            i = fields.index(name)
            if rows is not None:
                val = rows[:, sum(counts[:i]) : sum(counts[:i + 1])]
            else:
                val = np.asarray(table[name])  # type: ignore[index]
            if val.ndim == 2 and val.shape[1] == 1:
                val = val[:, 0]
            return val

        x, y, z = get("x"), get("y"), get("z")
        if x is None or y is None or z is None:
            raise PointCloudIOError("PCD 文件缺少 x/y/z 字段")
        xyz = np.column_stack([x, y, z])

        colors = None
        if all(get(ch) is not None for ch in ("r", "g", "b")):
            colors = np.column_stack([get("r"), get("g"), get("b")])
        else:
            packed = get("rgba") if get("rgba") is not None else get("rgb")
            if packed is not None:
                packed = np.asarray(packed).reshape(-1)
                if np.issubdtype(packed.dtype, np.floating):
                    packed = np.ascontiguousarray(packed.astype(np.float32)).view(np.uint32)
                else:
                    packed = packed.astype(np.uint32)
                colors = np.column_stack(
                    [
                        ((packed >> 16) & 0xFF),
                        ((packed >> 8) & 0xFF),
                        (packed & 0xFF),
                    ]
                )
        intensity = get("intensity")
        return _cloud_from_arrays(xyz, colors, intensity, name=path.stem)


def _write_pcd(path: Path, cloud: PointCloud) -> None:
    n = cloud.count
    fields = ["x", "y", "z"]
    if cloud.colors is not None:
        fields.append("rgb")
    if cloud.intensity is not None:
        fields.append("intensity")
    sizes = ["4"] * len(fields)
    types = ["F"] * len(fields)
    dtype_fields = [(name, "<f4") for name in fields]
    data = np.empty(n, dtype=np.dtype(dtype_fields))
    data["x"] = cloud.points[:, 0].astype(np.float32)
    data["y"] = cloud.points[:, 1].astype(np.float32)
    data["z"] = cloud.points[:, 2].astype(np.float32)
    if cloud.colors is not None:
        packed = (
            (cloud.colors[:, 0].astype(np.uint32) << 16)
            | (cloud.colors[:, 1].astype(np.uint32) << 8)
            | cloud.colors[:, 2].astype(np.uint32)
        )
        data["rgb"] = packed.view(np.float32)
    if cloud.intensity is not None:
        data["intensity"] = cloud.intensity.astype(np.float32)
    header = [
        "# .PCD v0.7 - Point Cloud Data file format",
        "VERSION 0.7",
        f"FIELDS {' '.join(fields)}",
        f"SIZE {' '.join(sizes)}",
        f"TYPE {' '.join(types)}",
        f"COUNT {' '.join(['1'] * len(fields))}",
        f"WIDTH {n}",
        "HEIGHT 1",
        "VIEWPOINT 0 0 0 1 0 0 0",
        f"POINTS {n}",
        "DATA binary",
    ]
    with path.open("wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(data.tobytes(order="C"))


# ---------------------------------------------------------------------------
# Text point clouds
# ---------------------------------------------------------------------------


def _split_fields(line: str, delimiter: Optional[str]) -> list[str]:
    if delimiter is None:
        return line.split()
    return [token.strip() for token in line.split(delimiter)]


def _read_text(path: Path) -> PointCloud:
    with path.open("rt", encoding="utf-8-sig", errors="replace") as fh:
        lines = fh.read().splitlines()

    # Remove blank and comment-only lines, but keep line positions simple.
    cleaned = [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    if not cleaned:
        return _cloud_from_arrays(np.zeros((0, 3)), name=path.stem)

    # PTS files commonly begin with a single vertex-count line.
    if path.suffix.lower() == ".pts":
        first_tokens = cleaned[0].split()
        if len(first_tokens) == 1:
            try:
                int(float(first_tokens[0]))
                cleaned = cleaned[1:]
            except ValueError:
                pass
    if not cleaned:
        return _cloud_from_arrays(np.zeros((0, 3)), name=path.stem)

    first = cleaned[0]
    delimiter: Optional[str]
    if "," in first:
        delimiter = ","
    elif ";" in first:
        delimiter = ";"
    elif "\t" in first:
        delimiter = "\t"
    else:
        delimiter = None

    tokens = _split_fields(first, delimiter)
    try:
        [float(token) for token in tokens]
        header_names = None
        data_lines = cleaned
    except ValueError:
        header_names = [_canonical_name(t) for t in tokens]
        data_lines = cleaned[1:]
    if not data_lines:
        return _cloud_from_arrays(np.zeros((0, 3)), name=path.stem)

    data_text = "\n".join(data_lines)
    try:
        data = np.loadtxt(io.StringIO(data_text), delimiter=delimiter, comments="#", ndmin=2)
    except ValueError as exc:
        raise PointCloudIOError(
            "文本点云格式无法解析。请确保每行至少包含 X Y Z 三个数字。"
        ) from exc
    if data.size == 0:
        return _cloud_from_arrays(np.zeros((0, 3)), name=path.stem)
    data = np.atleast_2d(data)
    if data.shape[1] < 3:
        raise PointCloudIOError("文本点云至少需要 X Y Z 三列")

    colors = None
    intensity = None
    if header_names:
        def col_for(aliases):
            for alias in aliases:
                if alias in header_names:
                    return header_names.index(alias)
            return None

        xi = col_for(["x", "coord_x", "easting"])
        yi = col_for(["y", "coord_y", "northing"])
        zi = col_for(["z", "coord_z", "elevation", "height"])
        if xi is None or yi is None or zi is None:
            xi, yi, zi = 0, 1, 2
        ri = col_for(["r", "red", "diffuse_red"])
        gi = col_for(["g", "green", "diffuse_green"])
        bi = col_for(["b", "blue", "diffuse_blue"])
        if None not in (ri, gi, bi):
            colors = data[:, [ri, gi, bi]]
        intensity = data[:, col_for(["intensity", "scalar_intensity", "scalar", "reflectance"])] \
            if col_for(["intensity", "scalar_intensity", "scalar", "reflectance"]) is not None else None
        xyz = data[:, [xi, yi, zi]]
    else:
        ncols = data.shape[1]
        xyz = data[:, :3]
        is_pts = path.suffix.lower() == ".pts"
        if ncols >= 7:
            if is_pts and _looks_like_rgb(data[:, 4:7]):
                # PTS convention: x y z intensity r g b
                intensity = data[:, 3]
                colors = data[:, 4:7]
            elif _looks_like_rgb(data[:, 3:6]):
                # XYZ / CSV convention written by this app:
                # x y z r g b intensity
                colors = data[:, 3:6]
                intensity = data[:, 6]
            elif _looks_like_rgb(data[:, 4:7]):
                intensity = data[:, 3]
                colors = data[:, 4:7]
            else:
                intensity = data[:, 3]
        elif ncols == 6:
            if _looks_like_rgb(data[:, 3:6]):
                colors = data[:, 3:6]
        elif ncols in (4, 5):
            intensity = data[:, 3]
    return _cloud_from_arrays(xyz, colors, intensity, name=path.stem)


def _write_text(path: Path, cloud: PointCloud) -> None:
    suffix = path.suffix.lower()
    points = cloud.points
    if suffix == ".pts":
        intensity = (
            cloud.intensity
            if cloud.intensity is not None
            else np.zeros(cloud.count, dtype=np.float32)
        )
        colors = (
            cloud.colors
            if cloud.colors is not None
            else np.full((cloud.count, 3), 255, dtype=np.uint8)
        )
        out = np.column_stack([points, intensity, colors])
        with path.open("wt", encoding="utf-8") as fh:
            fh.write(f"{len(out)}\n")
            np.savetxt(fh, out, fmt=["%.10g"] * 4 + ["%d"] * 3)
        return
    if suffix == ".csv":
        columns = ["x", "y", "z"]
        arrays = [points[:, 0], points[:, 1], points[:, 2]]
        if cloud.colors is not None:
            columns += ["r", "g", "b"]
            arrays += [cloud.colors[:, 0], cloud.colors[:, 1], cloud.colors[:, 2]]
        if cloud.intensity is not None:
            columns.append("intensity")
            arrays.append(cloud.intensity)
        out = np.column_stack(arrays)
        np.savetxt(
            path,
            out,
            delimiter=",",
            header=",".join(columns),
            comments="",
            fmt=["%.10g"] * (3 if cloud.colors is None else 6) + (["%.8g"] if cloud.intensity is not None else []),
        )
        return

    arrays = [points[:, 0], points[:, 1], points[:, 2]]
    fmt = ["%.10g", "%.10g", "%.10g"]
    if cloud.colors is not None:
        arrays += [cloud.colors[:, 0], cloud.colors[:, 1], cloud.colors[:, 2]]
        fmt += ["%d", "%d", "%d"]
    if cloud.intensity is not None:
        arrays.append(cloud.intensity)
        fmt.append("%.8g")
    out = np.column_stack(arrays)
    np.savetxt(path, out, fmt=fmt)


# ---------------------------------------------------------------------------
# NPY / NPZ
# ---------------------------------------------------------------------------


def _read_numpy(path: Path) -> PointCloud:
    data = np.load(path, allow_pickle=False)
    if isinstance(data, np.lib.npyio.NpzFile):
        keys = set(data.files)
        attr_key = next(
            (k for k in ("points", "xyz", "vertices", "coords") if k in keys),
            None,
        )
        if attr_key is None:
            if len(data.files) == 1:
                arr = data[data.files[0]]
            else:
                raise PointCloudIOError("NPZ 中找不到 points / xyz 数组")
        else:
            arr = data[attr_key]
        colors = None
        for key in ("colors", "colour", "rgb", "colours"):
            if key in keys:
                colors = data[key]
                break
        intensity = data["intensity"] if "intensity" in keys else None
        return _cloud_from_arrays(arr, colors, intensity, name=path.stem)

    arr = np.asarray(data)
    if arr.dtype.names:
        names = {n.lower(): n for n in arr.dtype.names}
        missing = [axis for axis in "xyz" if axis not in names]
        if missing:
            raise PointCloudIOError("结构化数组缺少 x/y/z 字段")
        xyz = np.column_stack([arr[names[c]] for c in "xyz"])
        colors = None
        if all(c in names for c in "rgb"):
            colors = np.column_stack([arr[names[c]] for c in "rgb"])
        intensity = arr[names["intensity"]] if "intensity" in names else None
        return _cloud_from_arrays(xyz, colors, intensity, name=path.stem)
    return _cloud_from_arrays(arr, name=path.stem)


def _write_numpy(path: Path, cloud: PointCloud) -> None:
    if path.suffix.lower() == ".npz":
        payload = {"points": cloud.points}
        if cloud.colors is not None:
            payload["colors"] = cloud.colors
        if cloud.intensity is not None:
            payload["intensity"] = cloud.intensity
        np.savez_compressed(path, **payload)
    else:
        np.save(path, cloud.points)
