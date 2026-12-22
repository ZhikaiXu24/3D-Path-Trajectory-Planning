"""在同一张圆柱地图上完成 A* 路径规划、轨迹优化和交互显示。"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.widgets import Button
import numpy as np

from flight_environment import FlightEnvironment
from path_planner import plan_path
from trajectory_generator import generate_trajectory


OBSTACLE_COUNTS = (50, 100, 150)
MAP_SEED = 42


def _samples(trajectory):
    # 将每个路点的实际到达时刻加入绘图采样，避免曲线在转弯处跳过路点。
    knots = trajectory.times
    times = np.unique(np.r_[knots, np.linspace(0, knots[-1], 1001)])
    return times, trajectory.evaluate(times)


def draw_spatial(ax, env, path, trajectory, count):
    ax.clear()
    # 复用已有三维坐标轴，切换场景时只重绘当前窗口。
    env.plot_cylinders(path, show=False, ax=ax)
    _, positions = _samples(trajectory)
    ax.lines[0].set(color="#c55a20", ls="--", lw=1.35, zorder=3.2, label="A* path")
    ax.plot(*positions.T, color="#20295a", lw=2.6, zorder=3.1, label="Optimized trajectory")
    ax.scatter(*path.T, color="#c55a20", s=16, depthshade=False, label="A* waypoints")
    ax.set(xlim=(0, env.space_size[0]), ylim=(0, env.space_size[1]), zlim=(0, env.space_size[2]),
           xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    ax.set_box_aspect(env.space_size)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(f"Path and trajectory in the {count}-cylinder scene")


def draw_histories(axes, path, trajectory):
    times, positions = _samples(trajectory)
    # 三个子图共用时间轴，橙点的横坐标取自优化后的到达时刻。
    for i, (axis, coordinate) in enumerate(zip(axes, "xyz")):
        axis.clear()
        axis.plot(times, positions[:, i], color="#20295a", lw=2, label="Trajectory")
        axis.scatter(trajectory.times, path[:, i], color="#c55a20", edgecolor="white",
                     linewidth=0.6, s=33, zorder=3, label="Original waypoints")
        axis.set_ylabel(f"{coordinate} (m)")
        axis.tick_params(labelbottom=(i == 2))
        axis.grid(alpha=0.22)
    axes[0].legend(loc="upper left", ncol=2)
    axes[-1].set_xlabel("Time (s)")


def plot_results(env, path, trajectory, count):
    """使用独立画布导出静态图片，避免保存时额外弹出窗口。"""
    spatial = Figure(figsize=(9, 6.4))
    FigureCanvasAgg(spatial)
    draw_spatial(spatial.add_subplot(projection="3d"), env, path, trajectory, count)
    histories = Figure(figsize=(8.6, 6.5), constrained_layout=True)
    FigureCanvasAgg(histories)
    histories.suptitle(f"Position over time | {count} cylinders")
    draw_histories(histories.subplots(3, 1, sharex=True), path, trajectory)
    return spatial, histories


def separate_macos_windows():
    """在 macOS 原生后端中保留两个独立窗口。"""
    if sys.platform != "darwin" or plt.get_backend().lower() != "macosx":
        return
    # macOS 可能把两个图合并成同一窗口的标签页。这里只关闭当前进程的自动合并。
    import ctypes
    from ctypes.util import find_library
    ctypes.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
    objc = ctypes.CDLL(find_library("objc"))
    for lookup in (objc.objc_getClass, objc.sel_registerName):
        lookup.argtypes = [ctypes.c_char_p]
        lookup.restype = ctypes.c_void_p
    send = objc.objc_msgSend
    send.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool]
    send.restype = None
    send(objc.objc_getClass(b"NSWindow"),
         objc.sel_registerName(b"setAllowsAutomaticWindowTabbing:"), False)


class SceneWindow:
    """每个窗口独立记录选中的场景，两个窗口共享计算结果。"""

    def __init__(self, get_scene, initial, *, spatial):
        self.get_scene = get_scene
        self.spatial = spatial
        self.selected = None
        self.figure = plt.figure(figsize=(9, 7), constrained_layout=True)
        title = "Path planning" if spatial else "Trajectory planning"
        self.figure.canvas.manager.set_window_title(title)
        layout = self.figure.add_gridspec(2, 1, height_ratios=(0.065, 1))
        top = layout[0].subgridspec(1, len(OBSTACLE_COUNTS))
        self.buttons = {}
        for i, count in enumerate(OBSTACLE_COUNTS):
            button = Button(self.figure.add_subplot(top[i]), f"{count} cylinders",
                            color="#eef1f5", hovercolor="#dce5f1")
            # 用默认实参绑定当前场景编号，避免所有按钮都指向循环的最后一个值。
            button.on_clicked(lambda event, count=count: self.select(count))
            self.buttons[count] = button
        if spatial:
            self.ax = self.figure.add_subplot(layout[1], projection="3d")
        else:
            self.axes = layout[1].subgridspec(3, 1).subplots(sharex=True)
        self.select(initial)

    def select(self, count):
        if count == self.selected:
            return
        env, path, trajectory = self.get_scene(count)
        if self.spatial:
            draw_spatial(self.ax, env, path, trajectory, count)
        else:
            draw_histories(self.axes, path, trajectory)
            self.axes[0].set_title(f"Position over time | {count} cylinders")
        self.selected = count
        for n, button in self.buttons.items():
            active = n == count
            button.color = "#243756" if active else "#eef1f5"
            button.hovercolor = "#243756" if active else "#dce5f1"
            button.label.set_color("white" if active else "#293747")
            button.ax.set_facecolor(button.color)
        self.figure.canvas.draw_idle()


def compute_scene(count, args):
    # 每次从相同种子开始生成地图，确保增加圆柱时已有障碍物的位置保持不变。
    np.random.seed(MAP_SEED)
    env = FlightEnvironment(count)
    start_time = perf_counter()
    path = plan_path(env, (1, 2, 0), (18, 18, 3), clearance=args.clearance)
    path_ms = 1000*(perf_counter()-start_time)
    # 路点来自同一次 A* 搜索。轨迹优化器自行求出各点的到达时刻及通过速度。
    start_time = perf_counter()
    trajectory = generate_trajectory(env, path, max_speed=args.max_speed,
                                     max_acceleration=args.max_acceleration,
                                     clearance=args.clearance, time_weight=args.time_weight)
    # 这里记录优化与连续验证的墙钟耗时。flight_time_s 表示仿真飞完全程的秒数。
    trajectory_ms = 1000*(perf_counter()-start_time)
    m = trajectory.metrics
    m.update({"cylinders": count, "waypoints": len(path), "map_seed": MAP_SEED,
              "path_runtime_ms": path_ms, "trajectory_runtime_ms": trajectory_ms})
    print(f"{count} cylinders | {len(path)} waypoints | A* {path_ms:.1f} ms | "
          f"trajectory and verification {trajectory_ms:.1f} ms")
    print(f"  flight {m['flight_time_s']:.3f} s | length {m['trajectory_length_m']:.5f} m | "
          f"jerk integral {m['jerk_integral_m2_s5']:.5f} | objective {m['objective']:.5f}")
    print(f"  clearance >= {m['clearance_lower_bound_m']:.8f} m | "
          f"speed <= {m['speed_upper_bound_mps']:.6f} m/s | "
          f"acceleration <= {m['acceleration_upper_bound_mps2']:.6f} m/s^2 | "
          f"waypoint error {m['waypoint_error_m']:.2e} m")

    return env, path, trajectory


def save_results(count, dest, env, path, trajectory):
    figures = plot_results(env, path, trajectory, count)
    dest.mkdir(parents=True, exist_ok=True)
    for figure, name in zip(figures, ("spatial", "trajectory")):
        extra = (figure.axes[0].zaxis.label,) if name == "spatial" else ()
        figure.savefig(dest / f"{name}_{count}.png", dpi=170, bbox_inches="tight",
                       bbox_extra_artists=extra)
    np.savez_compressed(dest / f"trajectory_{count}.npz", path=path, cylinders=env.cylinders,
                        space_size=env.space_size, controls=trajectory.controls,
                        durations=trajectory.durations, waypoint_times=trajectory.times)
    (dest / f"metrics_{count}.json").write_text(
        json.dumps(trajectory.metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("50", "100", "150", "all"), default="50",
                        help="initial interactive scene or batch selection (default: 50)")
    parser.add_argument("--max-speed", type=float, default=2.0, help="3D speed limit in m/s")
    parser.add_argument("--max-acceleration", type=float, default=2.0, help="3D limit in m/s^2")
    parser.add_argument("--clearance", type=float, default=0.2, help="obstacle clearance in m")
    parser.add_argument("--time-weight", type=float, default=1.0, help="weight of flight duration")
    parser.add_argument("--output-dir", type=Path, help="save both figures, solution and metrics")
    parser.add_argument("--no-show", action="store_true", help="batch execution without GUI windows")
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend("Agg")
    counts = OBSTACLE_COUNTS if args.scene == "all" else (int(args.scene),)

    # 两个窗口共用这份缓存。首次选中某个场景时计算，切换回来直接复用。
    @lru_cache(maxsize=len(OBSTACLE_COUNTS))
    def get_scene(count):
        return compute_scene(count, args)

    for count in counts:
        result = get_scene(count)
        if args.output_dir is not None:
            save_results(count, args.output_dir, *result)
    if args.no_show:
        return

    separate_macos_windows()
    # 两次 figure.show() 都立即返回，最后由 plt.show() 统一处理两个窗口的事件。
    # 保留两个 SceneWindow 对象，防止按钮及其回调被提前回收。
    initial = counts[0]
    path_window = SceneWindow(get_scene, initial, spatial=True)
    path_window.figure.show()
    trajectory_window = SceneWindow(get_scene, initial, spatial=False)
    trajectory_window.figure.show()
    plt.show()


if __name__ == "__main__":
    main()
