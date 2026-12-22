"""在凸安全走廊内生成分段五次最小 jerk 轨迹。

内层固定每段时长，求解中间路点的速度和加速度。外层搜索各段的时长比例，
再统一缩放时间，在满足速度、加速度限制的前提下平衡平滑度和飞行时间。
"""
from dataclasses import dataclass
from math import comb

import clarabel
import numpy as np
from scipy import sparse


# 五次 Bézier 曲线的三阶导数由控制点三阶差分乘以 60/T³ 得到。
# GRAM2 给出二次 Bernstein 基函数两两乘积在单位区间上的积分。
DIFF3 = np.diff(np.eye(6), n=3, axis=0)
GRAM2 = np.array([[6, 3, 1], [3, 4, 3], [1, 3, 6]], dtype=float) / 30
JERK_FORM = 3600 * DIFF3.T @ GRAM2 @ DIFF3


def _subdivision_matrix(degree, depth=3):
    """用 de Casteljau 算法二分曲线，得到映射到各子段控制点的矩阵。"""
    pieces = [np.eye(degree + 1)]
    for _ in range(depth):
        children = []
        for piece in pieces:
            levels = [piece]
            for _ in range(degree):
                last = levels[-1]
                levels.append((last[:-1] + last[1:]) / 2)
            children.extend(([row[0] for row in levels],
                             [row[-1] for row in reversed(levels)]))
        pieces = [np.asarray(child) for child in children]
    return np.vstack(pieces)


VELOCITY_SUBDIVISION = _subdivision_matrix(4)
ACCELERATION_SUBDIVISION = _subdivision_matrix(3)


@dataclass
class Trajectory:
    controls: np.ndarray       # 每段 6 个三维控制点，形状为 (段数, 6, 3)
    durations: np.ndarray      # 每段的飞行时间，单位为秒
    metrics: dict

    @property
    def times(self):
        return np.r_[0.0, np.cumsum(self.durations)]

    def evaluate(self, t, derivative=0):
        """按秒查询一个或多个时刻的位置、速度或加速度，分别对应 0、1、2 阶导数。"""
        if derivative not in (0, 1, 2):
            raise ValueError("derivative must be 0, 1 or 2")
        knots = self.times
        t = np.asarray(t, dtype=float)
        if not np.all(np.isfinite(t)) or np.any((t < 0) | (t > knots[-1] + 1e-12)):
            raise ValueError("Requested time is outside the trajectory")
        # 找到时刻所属的曲线段，再把段内时间归一化到 [0, 1]。
        i = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, len(knots) - 2)
        u = np.clip((t - knots[i]) / self.durations[i], 0.0, 1.0)
        controls = self.controls[i]
        for k in range(derivative):
            controls = np.diff(controls, axis=-2) * ((5-k) / self.durations[i])[..., None, None]
        degree = 5 - derivative
        weights = np.stack([comb(degree, j) * u**j * (1-u)**(degree-j)
                            for j in range(degree+1)], axis=-1)
        return np.einsum("...j,...jd->...d", weights, controls)


def _clip_polygon(polygon, normal, offset):
    """用半平面 normal · xy ≤ offset 裁剪凸多边形。"""
    signed = polygon @ normal - offset
    if np.all(signed <= 0):
        return polygon
    vertices = []
    for i, end in enumerate(polygon):
        start = polygon[i-1]
        a, b = signed[i-1], signed[i]
        if (a <= 0) != (b <= 0):
            vertices.append(start + (a / (a-b)) * (end-start))
        if b <= 0:
            vertices.append(end)
    if not vertices:
        raise ValueError("Empty safety corridor")
    return np.asarray(vertices)


def _make_corridors(path, cylinders, size, clearance):
    """为每段路径构建凸安全走廊，边界由场景边界和膨胀圆柱的切平面组成。"""
    box = np.vstack((np.eye(3), -np.eye(3)))
    box_limits = np.r_[size, np.zeros(3)]
    centers, radii = cylinders[:, :2], cylinders[:, 3]
    faces, limits, witnesses = [], [], []
    for i, (start, end) in enumerate(zip(path, path[1:])):
        delta = end[:2] - start[:2]
        fraction = np.zeros(len(centers))
        if delta @ delta > 0:
            fraction = np.clip(((centers-start[:2]) @ delta) / (delta @ delta), 0, 1)
        closest = start[:2] + fraction[:, None] * delta
        toward = centers - closest
        distance = np.linalg.norm(toward, axis=1)
        slack = distance - radii - clearance
        if np.any(slack <= 1e-9):
            raise ValueError(f"Input path segment {i} has insufficient clearance")
        # 法向量从路径最近点指向圆心，保留切平面靠路径一侧的半空间。
        normals = toward / distance[:, None]
        surface = np.einsum("ij,ij->i", normals, centers) - radii
        # 额外留出至多 0.1 mm，且不超过该段剩余净距的四分之一。
        offsets = surface - clearance - np.minimum(1e-4, slack / 4)
        polygon = np.array([[0, 0], [size[0], 0], size[:2], [0, size[1]]])
        for normal, offset in zip(normals, offsets):
            polygon = _clip_polygon(polygon, normal, offset)
        # 求解时只保留构成走廊边界的平面，最终验证仍覆盖所有圆柱。
        active = offsets - np.max(polygon @ normals.T, axis=0) < 1e-8
        obstacle_faces = np.column_stack((normals[active], np.zeros(active.sum())))
        faces.append(np.vstack((box, obstacle_faces)))
        limits.append(np.r_[box_limits, offsets[active]])
        witnesses.append((normals, surface))
    return faces, limits, witnesses


def _endpoint_map(durations):
    """相邻段共用同一组路点速度和加速度，以保证物理时间上的二阶连续性。"""
    count = len(durations)
    matrix = np.zeros((count, 6, 2*(count-1)))
    for i in range(1, count):
        v, a = 2*(i-1), 2*i-1
        left, right = durations[i-1], durations[i]
        matrix[i-1, 3, [v, a]] = [-2*left/5, left**2/20]
        matrix[i-1, 4, v] = -left/5
        matrix[i, 1, v] = right/5
        matrix[i, 2, [v, a]] = [2*right/5, right**2/20]
    return matrix


class _FixedTimeProblem:
    """固定分段时长，以中间路点的速度和加速度为变量，最小化 jerk 平方积分。"""

    def __init__(self, path, faces, limits):
        self.base = np.stack((path[:-1],)*3 + (path[1:],)*3, axis=1)
        # 第 0、5 号控制点固定在路点上，只需约束第 1 至 4 号控制点。
        self.planes = sparse.block_diag([f for f in faces for _ in range(4)], format="csc")
        self.rhs = np.concatenate([np.tile(b, 4) for b in limits])
        self.rhs -= self.planes @ self.base[:, 1:5].ravel()
        self.settings = clarabel.DefaultSettings()
        self.settings.verbose = False
        self.settings.tol_feas = 1e-10
        self.settings.tol_gap_abs = 1e-9
        self.settings.tol_gap_rel = 1e-9

    def solve(self, times):
        if len(times) == 1:
            return self.base.copy()
        mapping = _endpoint_map(times)
        weighted = (JERK_FORM @ mapping) / times[:, None, None]**5
        hessian = np.einsum("nki,nkj->ij", mapping, weighted)
        # 先减去每段起点，再求差分，减小浮点相消误差。
        linear = np.einsum("nki,nkd->id", weighted, self.base-self.base[:, :1])
        scaling = 1 / np.sqrt(np.diag(hessian))
        hessian *= scaling[:, None] * scaling[None, :]
        linear *= scaling[:, None]
        mapping *= scaling
        ctrl_map = sparse.kron(mapping[:, 1:5].reshape(-1, len(scaling)), sparse.eye(3),
                               format="csc")
        inequalities = self.planes @ ctrl_map
        # 若无约束最优解已在走廊内，便可直接采用，省去一次约束求解。
        free = np.linalg.solve(hessian, -linear)
        if np.any(inequalities @ free.ravel() > self.rhs + 1e-11):
            # 起终点导数固定，去掉对应的已满足且不含自由变量的约束。
            row_mask = np.asarray(inequalities.getnnz(axis=1)).ravel() > 0
            A = inequalities[row_mask].tocsc()
            b = self.rhs[row_mask]
            P = sparse.triu(sparse.kron(hessian, sparse.eye(3)), format="csc")
            cones = [clarabel.NonnegativeConeT(len(b))]
            solver = clarabel.DefaultSolver(P, linear.ravel(), A, b, cones, self.settings)
            sol = solver.solve()
            if sol.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
                raise RuntimeError(f"Fixed-time QP failed: {sol.status}")
            free = np.asarray(sol.x).reshape(-1, 3)
            if np.max(A @ free.ravel() - b) > 1e-8:
                raise RuntimeError("Fixed-time QP violated a corridor face")
        return self.base + mapping @ free


def _derivatives(controls, times):
    velocity = 5 * np.diff(controls, axis=1) / times[:, None, None]
    acceleration = 4 * np.diff(velocity, axis=1) / times[:, None, None]
    return velocity, acceleration


def _jerk_cost(controls, times):
    # 三阶导数平方带来 T⁻⁶，积分换元再乘 T，因此每段代价按 T⁻⁵ 缩放。
    third = 60 * np.diff(controls, n=3, axis=1)
    return float(np.sum(np.einsum("nid,ij,njd->n", third, GRAM2, third) / times**5))


def _norm_bound(controls, subdivision):
    # 细分后曲线仍位于各子段控制点的凸包中，可用最大控制点模长给出全程上界。
    refined = np.einsum("ij,njd->nid", subdivision, controls)
    return float(np.max(np.linalg.norm(refined, axis=2)))


def _time_candidate(problem, shape, vmax, amax, time_weight):
    """固定各段时长比例求解曲线，再解析计算统一的时间缩放系数。"""
    shape = shape / np.mean(shape)
    controls = problem.solve(shape)
    velocity, acceleration = _derivatives(controls, shape)
    jerk = _jerk_cost(controls, shape)
    speed_ratio = _norm_bound(velocity, VELOCITY_SUBDIVISION) / vmax
    accel_ratio = _norm_bound(acceleration, ACCELERATION_SUBDIVISION) / amax
    # 时间放大 k 倍后，目标为 J/k⁵ + λkT，速度和加速度分别降至 1/k 和 1/k²。
    cost_scale = (5 * jerk / (time_weight * shape.sum()))**(1/6)
    scale = max(cost_scale, (1+1e-8)*speed_ratio, (1+1e-8)*np.sqrt(accel_ratio))
    times = scale * shape
    objective = jerk/scale**5 + time_weight * times.sum()
    return float(objective), times, controls


def _time_search(problem, lengths, vmax, amax, time_weight):
    # 用逐点启停的五次轨迹初始化时长，分别计算满足速度和加速度上限的最短时间。
    seed = np.maximum(1.875*lengths/vmax, np.sqrt((10/np.sqrt(3))*lengths/amax))
    best = _time_candidate(problem, seed, vmax, amax, time_weight)
    history = [best[0]]
    evaluations = 1
    if len(seed) > 1:
        # 改变一段时长也会影响相邻段的导数，因此每个步长下允许多轮双向搜索。
        for step in (0.40, 0.20, 0.10, 0.05, 0.025):
            for _ in range(3):
                before = best[0]
                for i in range(len(seed)):
                    reference = best[1].copy()
                    for direction in (-1, 1):
                        trial = reference.copy()
                        trial[i] *= np.exp(direction*step)
                        candidate = _time_candidate(problem, trial, vmax, amax, time_weight)
                        evaluations += 1
                        if candidate[0] < best[0] - 1e-9:
                            best = candidate
                history.append(best[0])
                if before-best[0] < 1e-4*before:
                    break
    return best, history, evaluations, seed


def _power_coefficients(controls):
    """将曲线转换为按归一化时间 u 升幂排列的多项式系数。"""
    degree = len(controls)-1
    return np.asarray([comb(degree, k) * np.diff(controls, n=k, axis=0)[0]
                       for k in range(degree+1)])


def _norm_extrema(coeff):
    """在端点及模长平方的内部驻点处求向量多项式的模长极值。"""
    poly = np.polynomial.polynomial
    derivative = poly.polyder(coeff)
    stationarity = np.zeros(2*len(coeff)-2)
    for axis in range(coeff.shape[1]):
        terms = poly.polymul(coeff[:, axis], derivative[:, axis])
        stationarity[:len(terms)] += terms
    roots = poly.polyroots(stationarity)
    real = roots.real[(np.abs(roots.imag) < 1e-7) & (roots.real > 0) & (roots.real < 1)]
    lengths = np.linalg.norm(poly.polyval(np.r_[0.0, 1.0, real], coeff), axis=0)
    return float(lengths.min()), float(lengths.max())


def _verify(path, cylinders, size, witnesses, controls, times, clearance, vmax, amax):
    velocity, accel = _derivatives(controls, times)
    v_bound = _norm_bound(velocity, VELOCITY_SUBDIVISION)
    a_bound = _norm_bound(accel, ACCELERATION_SUBDIVISION)
    waypoint_error = max(np.linalg.norm(controls[:, 0]-path[:-1], axis=1).max(),
                         np.linalg.norm(controls[:, -1]-path[1:], axis=1).max())
    joins = [float(np.linalg.norm(c[:-1, -1]-c[1:, 0], axis=1).max(initial=0))
             for c in (controls, velocity, accel)]
    rest_errors = [float(np.linalg.norm(c[[0, -1], [0, -1]], axis=1).max())
                   for c in (velocity, accel)]
    box_violation = float(max(0, np.max(-controls), np.max(controls-size)))

    # 先用所有圆柱的分离平面给出净距下界，再用水平距离的极值求实际最小净距。
    certified = np.inf
    actual = np.inf
    for segment, (normals, surface) in zip(controls, witnesses):
        if not len(cylinders):
            continue
        lower = surface - np.max(segment[:, :2] @ normals.T, axis=0)
        certified = min(certified, lower.min())
        coeff = _power_coefficients(segment[:, :2])
        for j in np.argsort(lower):
            # 已按下界排序，后续圆柱不可能再降低当前最小值。
            if lower[j] > actual + 1e-9:
                break
            relative = coeff.copy()
            relative[0] -= cylinders[j, :2]
            distance, _ = _norm_extrema(relative)
            actual = min(actual, distance-cylinders[j, 3])
    if not (np.all(np.isfinite(controls)) and np.all(np.isfinite(times)) and np.all(times > 0)
            and certified > clearance and actual > clearance and waypoint_error <= 1e-8
            and max(joins + rest_errors) <= 1e-7 and box_violation <= 1e-9
            and v_bound <= vmax and a_bound <= amax):
        raise RuntimeError(f"Trajectory verification failed: clearance {certified}, "
                           f"v/a bounds {v_bound}/{a_bound}, joins {joins}, box {box_violation}")
    return {
        "waypoint_error_m": float(waypoint_error), "c2_join_errors": joins,
        "rest_errors": rest_errors, "box_violation_m": box_violation,
        "clearance_lower_bound_m": float(certified) if len(cylinders) else None,
        "min_clearance_m": float(actual) if len(cylinders) else None,
        "speed_upper_bound_mps": v_bound, "acceleration_upper_bound_mps2": a_bound,
        "peak_speed_mps": max(_norm_extrema(_power_coefficients(v))[1] for v in velocity),
        "peak_acceleration_mps2": max(_norm_extrema(_power_coefficients(a))[1] for a in accel),
        "interior_waypoint_speeds_mps": np.linalg.norm(velocity[1:, 0], axis=1).tolist(),
    }


def _stop_comparison(lengths, seed, durations, jerk):
    """在相同飞行时长下比较优化轨迹与逐个路点停车的基线。

    取两者所需时长的较大值，使两条轨迹均满足运动限制。
    用二分法求 c，使各段时间 max(seed_i, c × length_i^(1/3)) 之和等于总时长。
    """
    total = max(float(seed.sum()), float(durations.sum()))
    weights = lengths**(1/3)
    low, high = 0.0, total / weights.sum()
    for _ in range(50):
        mid = (low + high) / 2
        if np.maximum(seed, mid*weights).sum() > total:
            high = mid
        else:
            low = mid
    stop_times = np.maximum(seed, low*weights)
    return {"comparison_flight_time_s": total,
            "stop_jerk_at_common_time": float(np.sum(720*lengths**2 / stop_times**5)),
            "optimized_jerk_at_common_time": float(jerk*(durations.sum()/total)**5)}


def generate_trajectory(env, path, *, max_speed=2.0, max_acceleration=2.0,
                        clearance=0.2, time_weight=1.0):
    """按顺序经过给定路点，返回经过连续约束验证的 Trajectory 对象。

    速度、加速度和净距均使用国际单位制。time_weight 越大，目标函数中
    飞行时间的权重越高。返回的净距下界与导数上界也覆盖绘图采样点之间的曲线。
    """
    params = np.array([max_speed, max_acceleration, clearance, time_weight])
    if (not np.isfinite(params).all() or min(max_speed, max_acceleration, time_weight) <= 0
            or clearance < 0):
        raise ValueError("Use positive finite motion limits/weight and nonnegative clearance")
    path = np.asarray(path, dtype=float)
    size = np.asarray(env.space_size, dtype=float)
    cylinders = np.asarray(env.cylinders, dtype=float).reshape(-1, 4)
    if (path.ndim != 2 or path.shape[1] != 3 or len(path) < 2
            or not np.all(np.isfinite(path)) or np.any(path < 0) or np.any(path > size)):
        raise ValueError("Expected at least two finite 3D waypoints inside the environment")
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if np.any(lengths <= 1e-9):
        raise ValueError("Consecutive waypoints must be distinct")
    faces, limits, witnesses = _make_corridors(path, cylinders, size, clearance)
    problem = _FixedTimeProblem(path, faces, limits)
    best, history, evaluations, seed = _time_search(problem, lengths, max_speed,
                                                    max_acceleration, time_weight)
    objective, durations, controls = best
    metrics = _verify(path, cylinders, size, witnesses, controls, durations, clearance,
                      max_speed, max_acceleration)
    trajectory = Trajectory(controls, durations, metrics)
    # 用 Gauss–Legendre 求积对速度模长积分得到弧长。安全性由上面的连续约束验证。
    u, weights = np.polynomial.legendre.leggauss(40)
    samples = trajectory.times[:-1, None] + durations[:, None]*(u+1)/2
    sample_speed = np.linalg.norm(trajectory.evaluate(samples, derivative=1), axis=-1)
    baseline_jerk = _jerk_cost(problem.base, seed)
    metrics.update({
        "max_speed_mps": max_speed, "max_acceleration_mps2": max_acceleration,
        "required_clearance_m": clearance, "time_weight": time_weight,
        "path_length_m": float(lengths.sum()),
        "trajectory_length_m": float(np.dot(durations, sample_speed @ weights)/2),
        "flight_time_s": float(durations.sum()), "durations_s": durations.tolist(),
        "jerk_integral_m2_s5": _jerk_cost(controls, durations), "objective": objective,
        "initial_optimized_objective": history[0], "outer_objectives": history,
        "inner_solves": evaluations, "initial_durations_s": seed.tolist(),
        "stop_baseline_flight_time_s": float(seed.sum()),
        "stop_baseline_objective": float(baseline_jerk + time_weight*seed.sum()),
    })
    metrics.update(_stop_comparison(lengths, seed, durations, metrics["jerk_integral_m2_s5"]))
    return trajectory
