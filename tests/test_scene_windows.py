"""验证默认启动时生成两张图，并通过 Matplotlib 按钮回调检查两个窗口能否独立切换。"""
from functools import lru_cache
from pathlib import Path
import unittest
from unittest.mock import call, patch

import matplotlib
matplotlib.use("Agg")
from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np

from flight_environment import FlightEnvironment
from main import SceneWindow, main
from trajectory_generator import Trajectory


class SceneWindowTests(unittest.TestCase):
    def test_default_startup_opens_both_figures(self):
        """进入主事件循环前，两张图应已同时就绪，且默认展示 50 根圆柱。"""
        self.addCleanup(plt.close, "all")

        def check_figures():
            figures = [plt.figure(number) for number in plt.get_fignums()]
            self.assertEqual(len(figures), 2)
            self.assertEqual(display.call_args_list, [call(fig) for fig in figures])
            spatial = [ax for ax in figures[0].axes if ax.name == "3d"]
            self.assertEqual(len(spatial), 1)
            self.assertIn("50-cylinder", spatial[0].get_title())
            self.assertEqual(len(spatial[0].lines), 2)
            axes = [ax for ax in figures[1].axes if ax.lines]
            self.assertEqual([ax.get_ylabel() for ax in axes], ["x (m)", "y (m)", "z (m)"])
            self.assertIn("50 cylinders", axes[0].get_title())
            self.assertEqual(axes[-1].get_xlabel(), "Time (s)")
            for ax in axes:
                self.assertEqual(len(ax.collections[0].get_offsets()), 5)

        # 保留真实的求解与绘图流程，在无图形界面的测试中拦截阻塞式事件循环。
        with patch("sys.argv", ["main.py"]), patch.object(Figure, "show", autospec=True) as display:
            with patch.object(plt, "show", side_effect=check_figures) as show:
                main()
                show.assert_called_once()

    def test_two_windows_switch_independently(self):
        @lru_cache(maxsize=3)
        def get_scene(n):
            file = Path(__file__).resolve().parents[1] / "results" / "trajectory" / f"trajectory_{n}.npz"
            with np.load(file) as data:
                env = FlightEnvironment(n)
                env.cylinders = data["cylinders"]
                return env, data["path"], Trajectory(data["controls"], data["durations"], {})

        def click(window, n):
            canvas = window.figure.canvas
            canvas.draw()
            x, y = window.buttons[n].ax.transAxes.transform((0.5, 0.5))
            for name in ("button_press_event", "button_release_event"):
                event = MouseEvent(name, canvas, x, y, button=1)
                canvas.callbacks.process(name, event)

        path = SceneWindow(get_scene, 50, spatial=True)
        self.addCleanup(plt.close, path.figure)
        history = SceneWindow(get_scene, 50, spatial=False)
        self.addCleanup(plt.close, history.figure)
        for window, n, expected in [(history, 150, (50, 150)), (path, 100, (100, 150)),
                                    (history, 50, (100, 50)), (path, 150, (150, 50))]:
            click(window, n)
            self.assertEqual((path.selected, history.selected), expected)
            env, waypoints, _ = get_scene(path.selected)
            self.assertEqual(len(path.ax.collections), 2*len(env.cylinders)+3)
            np.testing.assert_allclose(np.array(path.ax.lines[0].get_data_3d()).T, waypoints)
            _, waypoints, trajectory = get_scene(history.selected)
            for i, ax in enumerate(history.axes):
                np.testing.assert_allclose(ax.collections[0].get_offsets(),
                                           np.c_[trajectory.times, waypoints[:, i]])
            self.assertEqual(len(plt.get_fignums()), 2)
        self.assertEqual(get_scene.cache_info().misses, 3)
