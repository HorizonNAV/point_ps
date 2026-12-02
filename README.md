# 点云修改器 · Point Cloud Studio

一个轻量、可直接运行的桌面点云查看与编辑工具。适合快速清理、裁减和检查 PLY / PCD / XYZ 等点云文件，也可以直接浏览 ROS 1 / ROS 2 bag 中的点云话题。不依赖 PCL、Open3D，也无需 source ROS 环境。

![点云修改器界面](docs/screenshot.png)

## 功能

- **交互式视图**：轨道旋转、平移、缩放、适应视图，Z 轴向上，带地面网格和坐标轴指示器。
- **手动选择**
  - 矩形框选：在屏幕上拖出矩形，选择其中的点。
  - 套索选择：自由绘制多边形选区。
  - 笔刷选择：左键涂抹加选，右键擦除；笔刷半径可调。
  - `Shift` 加选、`Alt` / `Ctrl` 减选；默认只选可见点，可切换为穿透选择。
- **手动裁剪**
  - 轴对齐 3D 裁剪盒：分别设置 X / Y / Z 的最小、最大值，在视图中显示线框。
  - 可“保留盒内”或“删除盒内”，直接裁剪点云。
  - 矩形 / 套索选中后可以“仅保留选中”，实现任意形状的手动裁减。
- **编辑工具**：平移 / 旋转 / 缩放（可只作用于选中点）、体素下采样、统计滤波去噪。
- **完整撤销重做**：删除、裁剪、变换、下采样、去噪都可撤销（最多保留 50 步）。
- **ROS Bag 查看**：打开 ROS 1 `.bag`、ROS 2 `.db3` / `.mcap` 或 ROS 2 Bag 目录，选择点云话题后逐帧拖动、前后步进或按 bag 时间戳播放；支持 `PointCloud2`、`PointCloud` 和 Livox `CustomMsg`。
- **多格式读写**：PLY、PCD、XYZ、TXT、CSV、PTS、NPY、NPZ。
- **显示控制**：高度 / 原始 RGB / 强度 / 单色着色，Turbo、Viridis、Magma、灰阶色带，点大小和显示点数上限。
- **本地优先**：所有处理都在本机完成，不上传任何数据。

选择效果（橙色为已选点）：

![套索选择效果](docs/selection.png)

## 快速开始

环境要求：Python 3.10+、NumPy、PyQt5、rosbags。

```bash
cd point_ps
python3 -m pip install -r requirements.txt

python3 run.py
```

也可以作为包安装后使用命令行启动：

```bash
python3 -m pip install -e .
pointps
pointps path/to/cloud.ply
pointps path/to/recording.bag
```

启动后：

1. 点击 **打开**，或把点云文件拖入窗口；
2. 查看 bag 时点击 **打开 ROS Bag…**（`Ctrl+Shift+O`），或把 bag 文件 / ROS 2 bag 目录拖入窗口；
3. 也可以按 `Ctrl+D` 载入内置示例场景；
4. 用 `2` / `3` / `4` 切换框选、套索、笔刷，选择点后按 `Delete` 删除；
5. 或用 `5` 打开 3D 裁剪盒，在右侧设置范围并应用；
6. `Ctrl+S` 保存。

## 操作说明

### 视图

| 操作 | 效果 |
| --- | --- |
| 左键拖动 | 旋转视图 |
| 右键拖动 / 中键拖动 | 平移视图 |
| 滚轮 | 以视图中心缩放 |
| 双击 / `F` | 适应点云范围 |
| `1` | 浏览工具 |

### 选择

| 操作 | 效果 |
| --- | --- |
| `2` + 左键拖动 | 矩形框选 |
| `3` + 左键拖动 | 套索选择 |
| `4` + 左键拖动 | 笔刷加选 |
| `4` + 右键拖动 | 笔刷减选 |
| `Shift` + 释放 | 加选 |
| `Alt` / `Ctrl` + 释放 | 减选 |
| `[` / `]` | 缩小 / 放大笔刷 |
| `Ctrl` + 滚轮 | 调整笔刷半径 |
| `Delete` / `Backspace` | 删除选中点 |
| `Ctrl+Shift+K` | 仅保留选中点 |
| `Ctrl+I` | 反选 |
| `Ctrl+Shift+A` | 清除选择 |
| `Esc` | 取消绘制或清除选择 |

右侧“仅选择可见点”默认开启：被前景遮挡的点不会被屏幕框选。取消勾选后，选择会穿过点云。

### 裁剪盒

按 `5` 或点击工具栏“裁剪盒”，右侧会自动滚动到裁剪设置：

- **重置框**：在当前点云中心生成一个较小的裁剪盒。
- **全范围**：让裁剪盒与点云包围盒一致。
- **保留盒内 / 删除盒内**：应用裁剪，操作可撤销。
- 也可以直接在右侧输入六个边界值，3D 线框会实时更新。

### 编辑

- **变换**：按 `Ctrl+T`，可选择作用于整个点云或当前选中点；旋转和缩放围绕所选范围中心，最后再平移。
- **体素下采样**：按 `Ctrl+Shift+D`，每个体素保留一个点。
- **统计滤波去噪**：按 `Ctrl+Shift+N`，删除邻域平均距离明显偏大的离群点。去噪功能需要额外安装 SciPy：

  ```bash
  python3 -m pip install scipy
  ```

### 撤销与保存

- `Ctrl+Z` 撤销，`Ctrl+Shift+Z` / `Ctrl+Y` 重做。
- `Ctrl+S` 保存，`Ctrl+Shift+S` 另存为。
- `Ctrl+E` 将选中点导出为独立点云。
- 关闭窗口或打开新文件前，如果有未保存修改会提示保存。

### ROS Bag 查看

![ROS Bag 查看与时间轴](docs/rosbag.png)

- 点击工具栏 **打开 ROS Bag…** 或按 `Ctrl+Shift+O`，支持 ROS 1 `.bag`、ROS 2 `.db3` / `.mcap` 文件。
- ROS 2 Bag 目录可通过 **文件 → 打开 ROS 2 Bag 目录…** 选择，也可以直接把目录拖入窗口。
- 选择点云话题和起始帧后，底部会出现时间轴：
  - `|<` / `>|`：上一帧 / 下一帧；
  - 播放按钮：按消息时间戳播放点云帧；
  - 拖动时间轴：快速跳转；
  - `话题`：在不关闭 bag 的情况下切换点云话题；
  - `关闭`：关闭 bag，当前帧会保留为普通点云继续编辑。
- 支持的话题类型：`sensor_msgs/PointCloud2`、`sensor_msgs/PointCloud`、`livox_ros_driver/CustomMsg`、`livox_ros_driver2/CustomMsg`。
- 读取 bag 使用纯 Python 的 `rosbags` 库，不需要运行 `roscore`，也不需要 source ROS 环境。
- 当前只读取 bag 文件，不订阅实时 ROS 话题。打开超大 bag 时，首次索引所选话题的帧可能需要等待几秒。

## 支持的文件格式

| 格式 | 读取 | 写入 | 说明 |
| --- | --- | --- | --- |
| PLY | ASCII / binary（大小端） | binary little-endian | 坐标以 double 保存；支持 RGB、intensity |
| PCD | ASCII / binary | binary | 支持 packed rgb/rgba；不支持 binary_compressed |
| XYZ / TXT | 空白分隔文本 | 文本 | 支持 RGB、强度列 |
| CSV | 带/不带表头 | 带表头 | 自动识别 x/y/z、red/green/blue、intensity 列名 |
| PTS | 支持点数首行 | 支持 | 写入 `x y z intensity r g b` |
| NPY / NPZ | 支持 | 支持 | NPZ 使用 points / colors / intensity 键 |
| ROS Bag | 支持 | — | ROS 1 `.bag`、ROS 2 `.db3` / `.mcap` / Bag 目录；仅点云话题 |

PLY 读取器支持顶点属性包含颜色和强度；面片数据会被忽略，暂不支持 vertex 元素中的 list 属性。

## 项目结构

```text
pointps/
  app.py          启动入口与命令行参数
  mainwindow.py   主窗口、文件操作、编辑流程、撤销重做
  viewer.py       视角交互、框选 / 套索 / 笔刷、裁剪盒显示
  render.py       基于 NumPy 的软件点云光栅化
  camera.py       轨道相机、投影、深度缓冲
  session.py      编辑会话、选择、可撤销命令
  io.py           PLY / PCD / 文本 / NumPy 读写
  rosbag.py       ROS 1 / ROS 2 bag 读取与点云消息解码
  bagbar.py       底部 bag 时间轴与播放控制
  bagdialogs.py   bag 点云话题选择对话框
  sidebar.py      右侧属性与操作面板
  dialogs.py      变换、下采样、去噪对话框
  demo.py         内置示例场景
  theme.py        UI 配色与样式
  icons.py        程序化绘制的线性图标
tests/            数据、bag、会话、投影与界面冒烟测试
```

渲染使用 NumPy 软件光栅化，不依赖 OpenGL，兼容性较好。默认最多显示 200 万点；更大的点云可在右侧“显示上限”中调整（也可以选“全部点”）。旋转时临时降低显示点数以保持流畅，停止后恢复。

## 开发与测试

```bash
python3 -m pytest -q
```

界面冒烟测试使用 Qt 的 `offscreen` 平台，不需要显示器。
