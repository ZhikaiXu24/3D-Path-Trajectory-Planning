"""使用 SciPy 独立转换多项式，复核归档轨迹的连续性、极值和 jerk 积分。"""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.polynomial import Polynomial
from scipy.interpolate import BPoly, PPoly

from trajectory_generator import generate_trajectory


RESULTS = Path(__file__).resolve().parents[1] / "results"


def extreme_values(polynomial):
    roots = polynomial.deriv().roots()
    inside = (abs(roots.imag) < 1e-7) & (roots.real > 0) & (roots.real < 1)
    return polynomial(np.r_[0.0, roots.real[inside], 1.0])


def audit_scene(data, metrics):
    controls, durations = data["controls"], data["durations"]
    endpoints = data["waypoint_times"]
    whole = BPoly(controls.transpose(1, 0, 2), endpoints)
    np.testing.assert_allclose(whole(endpoints), data["path"], rtol=0, atol=1e-10)
    peaks = np.zeros(2)
    nearest, jerk = np.inf, 0.0
    previous = None
    for segment, h in zip(controls, durations):
        axes = []
        for axis, upper in enumerate(data["space_size"]):
            bernstein = BPoly(segment[:, None, axis], [0, 1])
            coeffs = PPoly.from_bernstein_basis(bernstein).c[::-1, 0]
            p = Polynomial(coeffs)
            values = extreme_values(p)
            if values.min() < -1e-10 or values.max() > upper + 1e-10:
                raise AssertionError("Curve left the flight volume")
            axes.append(p)
        start, end = [np.array([[p.deriv(k)(u)/h**k for p in axes] for k in range(3)])
                      for u in (0, 1)]
        if previous is None:
            np.testing.assert_allclose(start[1:], 0.0, atol=1e-8)
        else:
            np.testing.assert_allclose(start, previous, atol=1e-8, rtol=0)
        previous = end
        for cx, cy, _, radius in data["cylinders"]:
            squared = (axes[0]-cx)**2 + (axes[1]-cy)**2
            nearest = min(nearest, np.sqrt(max(0.0, extreme_values(squared).min()))-radius)
        for order in (1, 2):
            squared = sum((p.deriv(order)/h**order)**2 for p in axes)
            peaks[order-1] = max(peaks[order-1], np.sqrt(extreme_values(squared).max()))
        primitive = sum((p.deriv(3)/h**3)**2 for p in axes).integ()
        jerk += h*(primitive(1)-primitive(0))
    np.testing.assert_allclose(previous[1:], 0.0, atol=1e-8)
    np.testing.assert_allclose([nearest, *peaks, jerk],
                               [metrics["min_clearance_m"], metrics["peak_speed_mps"],
                                metrics["peak_acceleration_mps2"], metrics["jerk_integral_m2_s5"]],
                               rtol=0, atol=1e-7)
    return nearest, peaks


class TrajectoryTests(unittest.TestCase):
    def test_archived_scenes(self):
        folder = RESULTS / "trajectory"
        for count in (50, 100, 150):
            with self.subTest(cylinders=count):
                metrics = json.loads((folder/f"metrics_{count}.json").read_text())
                with np.load(folder/f"trajectory_{count}.npz") as data, np.load(RESULTS/f"scene_{count}.npz") as reference:
                    for key in ("path", "cylinders"):
                        np.testing.assert_allclose(data[key], reference[key], rtol=0, atol=1e-12)
                    nearest, peaks = audit_scene(data, metrics)
                self.assertGreater(metrics["clearance_lower_bound_m"], 0.2)
                self.assertGreaterEqual(nearest + 1e-10, metrics["clearance_lower_bound_m"])
                bounds = np.array([metrics["speed_upper_bound_mps"], metrics["acceleration_upper_bound_mps2"]])
                self.assertTrue(np.all(peaks <= bounds+1e-10) and np.all(bounds <= 2))
                self.assertTrue(np.all(np.diff(metrics["outer_objectives"]) <= 0))
                self.assertLess(metrics["objective"], metrics["initial_optimized_objective"])

    def test_custom_limits_and_clock(self):
        env = SimpleNamespace(space_size=(20, 20, 5), cylinders=np.empty((0, 4)))
        path = np.array([[0, 0, 0], [1, 0.5, 1], [2, 1, 1]])
        trajectory = generate_trajectory(env, path, max_speed=0.8, max_acceleration=0.35,
                                         clearance=0.22, time_weight=3)
        np.testing.assert_allclose(trajectory.evaluate(trajectory.times), path, atol=1e-10)
        self.assertLessEqual(trajectory.metrics["speed_upper_bound_mps"], 0.8)
        self.assertLessEqual(trajectory.metrics["acceleration_upper_bound_mps2"], 0.35)

    def test_unsafe_chord(self):
        env = SimpleNamespace(space_size=(20, 20, 5), cylinders=np.array([[2, 1, 5, 0.3]]))
        with self.assertRaisesRegex(ValueError, "insufficient clearance"):
            generate_trajectory(env, [[1, 1, 1], [3, 1, 1]])
