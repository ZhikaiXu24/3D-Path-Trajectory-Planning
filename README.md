# 三维路径与轨迹规划

在有圆柱障碍物的三维空间内，先用 A* 搜索一条无碰撞折线，再用分段五次 Bézier 曲线生成平滑轨迹。轨迹按顺序经过所有路点，在每个连接处保持位置、速度和加速度连续。

## 快速运行

在有图形桌面的电脑上打开终端，使用 Python 3 和对应的 pip。以下命令适用于 macOS 和 Linux。

```bash
git clone https://github.com/ZhikaiXu24/3D-Path-Trajectory-Planning.git
cd 3D-Path-Trajectory-Planning
python3 -m pip install -r requirements.txt
python3 main.py
```

Windows 或已激活虚拟环境的终端可将 `python3` 换成 `python`。首次运行时 Matplotlib 可能需要几秒钟建立字体缓存。

**运行 `main.py` 后会直接打开两个独立窗口**，默认显示 50 根圆柱的场景。无需先关闭第一张图。点击窗口顶部的 **50 / 100 / 150 cylinders** 按钮可单独切换该窗口的场景。两个窗口共用计算结果，同一场景只求解一次。

| Path planning · 三维路径 | Trajectory planning · 位置随时间的变化 |
|:---:|:---:|
| [![50 根圆柱场景中的 A* 折线与平滑轨迹](results/trajectory/spatial_50.png)](results/trajectory/spatial_50.png) | [![沿 x、y、z 轴的位置曲线和原始路点](results/trajectory/trajectory_50.png)](results/trajectory/trajectory_50.png) |
| 浅蓝色为圆柱，橙色虚线为 A* 路径，深蓝色实线为优化轨迹。 | 横轴为时间（秒），纵轴为位置（米）。橙点标出到达各路点的时刻和坐标。 |

如果终端有计算结果却没有弹窗，请在本机图形桌面下运行，确认 Matplotlib 使用交互式后端，如 MacOSX、TkAgg 或 QtAgg。无图形界面时可按下文导出 PNG。

## 场景与算法

仿真空间为 20 m × 20 m × 5 m，起点为 `(1, 2, 0)`，终点为 `(18, 18, 3)`。地图使用固定随机种子 `42`，从 50 根增加到 100、150 根时保留已有圆柱。

1. **搜索路径。** 将圆柱半径增加 0.2 m 作为默认安全余量，沿每个膨胀圆的外接正多边形采样 24 个候选点。A* 在采样可见图上按欧氏距离搜索最短路，逐段检查碰撞。圆柱贯穿整个高度，因此先在水平面规划，再按水平累计路程分配高度变化。
2. **平滑轨迹。** 为每段折线构造凸安全走廊，将五次 Bézier 曲线的控制点限制在对应走廊内。相邻曲线共用路点处的速度和加速度，起终点速度和加速度为零。固定分段时长时最小化加加速度（jerk）的平方积分。若无约束解超出走廊，则用 Clarabel 求解带线性约束的凸二次规划。
3. **分配时间并验证。** 调整各段时长比例和总时长，权衡平滑度与飞行时间。利用控制点凸包检查整段曲线的净距、速度和加速度界限，并求多项式极值复核。绘图采样点仅用于显示。

A* 的最短路结论限于采样图，时间分配采用局部搜索。仿真按质点建模，未计入飞行器姿态、推力或控制器跟踪误差。

## 复现实验

```bash
# 两个窗口从 100 根圆柱的场景开始显示
python3 main.py --scene 100

# 无需图形桌面，重新计算三组场景并导出到新目录
python3 main.py --scene all --no-show --output-dir results/reproduction

# 运行自动化测试
python3 -m unittest discover -s tests -v
```

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--scene` | `50` | 选取初始场景，可选 `50`、`100`、`150`、`all` |
| `--max-speed` | 2 | 三维速度模长上限（m/s） |
| `--max-acceleration` | 2 | 三维加速度模长上限（m/s²） |
| `--clearance` | 0.2 | 路径和轨迹到圆柱表面的最小水平净距（m） |
| `--time-weight` | 1 | 飞行时间在优化目标中的权重（m²/s⁶），须为正值 |
| `--output-dir` | 不保存 | 导出两张 PNG、指标 JSON 和轨迹 NPZ 的目录 |
| `--no-show` | 关闭 | 跳过交互窗口，适合批量运行 |

### 默认参数下的结果

| 圆柱数 | 路点数 | 折线长度（m） | 轨迹长度（m） | 飞行时间（s） | 最小净距（m） | 结果 |
|---:|---:|---:|---:|---:|---:|---|
| 50 | 5 | 23.54646 | 23.55732 | 22.505 | 0.203079 | [空间图](results/trajectory/spatial_50.png) · [时间图](results/trajectory/trajectory_50.png) · [指标](results/trajectory/metrics_50.json) |
| 100 | 9 | 23.58807 | 23.69865 | 25.069 | 0.201049 | [空间图](results/trajectory/spatial_100.png) · [时间图](results/trajectory/trajectory_100.png) · [指标](results/trajectory/metrics_100.json) |
| 150 | 16 | 23.70633 | 23.75830 | 34.526 | 0.201042 | [空间图](results/trajectory/spatial_150.png) · [时间图](results/trajectory/trajectory_150.png) · [指标](results/trajectory/metrics_150.json) |

飞行时间指沿轨迹从起点运动到终点的仿真时长。计算耗时见 JSON 中的 `path_runtime_ms` 和 `trajectory_runtime_ms`。表中最小净距取自曲线的数值极值，保守下界另存于 `clearance_lower_bound_m`。

### 读取已保存的轨迹

每个 NPZ 保存地图、原始路点、各段控制点、时长和路点到达时刻。下面的例子可直接查询飞行到一半时间时的位置和速度。

```python
import numpy as np
from trajectory_generator import Trajectory

with np.load("results/trajectory/trajectory_100.npz", allow_pickle=False) as data:
    trajectory = Trajectory(data["controls"], data["durations"], {})
    t = trajectory.times[-1] / 2
    print(trajectory.evaluate(t))                # 三轴位置，单位 m
    print(trajectory.evaluate(t, derivative=1))  # 三轴速度，单位 m/s
```

## 代码与依赖

| 文件 | 内容 |
|---|---|
| [main.py](main.py) | 运行入口、场景缓存、双窗口交互和批量导出 |
| [flight_environment.py](flight_environment.py) | 随机圆柱地图、边界及碰撞判断、三维绘图 |
| [path_planner.py](path_planner.py) | 可见图采样、线段碰撞检测与 A* 搜索 |
| [trajectory_generator.py](trajectory_generator.py) | 安全走廊、最小 jerk 轨迹、时间分配和连续约束验证 |
| [tests/](tests/) | 窗口交互、轨迹复核、自定义运动上限和碰撞检测测试 |
| [results/](results/) | 用于复核的原始路径、地图和优化轨迹 |

[依赖清单](requirements.txt) 包含 NumPy、Matplotlib、SciPy 和 Clarabel。NumPy 负责数值运算，Matplotlib 负责绘图，SciPy 构造稀疏矩阵，Clarabel 求解凸二次规划。测试环境为 macOS arm64、Python 3.9.6、NumPy 2.0.2、Matplotlib 3.9.4、SciPy 1.13.1、Clarabel 0.11.1。

本项目基于《智能移动机器人》[课程代码模板](https://github.com/sli-zju/Intelligent_Mobile_Robotics_Project) 实现。安全走廊与轨迹优化方法可参考 [Sun 等人的研究](https://motion.cs.illinois.edu/papers/ACC2020-Sun-DroneBilevel.pdf)。
