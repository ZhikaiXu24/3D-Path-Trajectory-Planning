"""在圆柱障碍物周围采样，构建可见图并用 A* 搜索最短路径。"""

from heapq import heappop, heappush

import numpy as np


_CLEARANCE = 0.2
_RING_SAMPLES = 24
_WAYPOINT_GAP = 0.001  # 在膨胀圆外额外留出 1 mm，减少相切处的数值误差。


def plan_path(env, start, goal, *, clearance=_CLEARANCE) -> np.ndarray:
    """返回从起点到终点的 N×3 路点数组。

    圆柱贯穿整个高度时，先求水平路径，再按累计水平路程分配高度变化。
    端点无效时抛出 ValueError，采样图内无法到达终点时抛出 RuntimeError。
    """
    if not np.isfinite(clearance) or clearance < 0:
        raise ValueError("Clearance must be finite and nonnegative")
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    for name, point in (("Start", start), ("Goal", goal)):
        if point.shape != (3,) or env.is_outside(point):
            raise ValueError(f"{name} must be a 3D point inside the flight space.")
        if env.is_collide(point, epsilon=clearance):
            raise ValueError(f"{name} is inside an obstacle or its safety margin.")

    if np.array_equal(start, goal):
        return start.reshape(1, 3).copy()

    limits = np.asarray(env.space_size, dtype=float)
    cylinders = np.asarray(env.cylinders, dtype=float).reshape(-1, 4)
    safe_radii = cylinders[:, 3] + clearance
    safe_radii_sq = safe_radii**2 + 1e-12
    # 直线可行时已达到长度下界，无需构造可见图。
    if _clear_segments(start, goal[None, :], cylinders, safe_radii_sq)[0]:
        return np.vstack((start, goal))

    # 全高圆柱只限制水平位置。给定水平折线后，保持恒定爬升坡度可使三维路径最短。
    planar = np.all(cylinders[:, 2] >= limits[2])
    search_goal = goal.copy()
    if planar:
        search_goal[2] = start[2]
        levels = [np.full(len(cylinders), start[2])]
    else:
        levels = [
            np.full(len(cylinders), height)
            for height in np.unique([start[2], goal[2], limits[2]])
        ]
        levels.append(cylinders[:, 2] + _WAYPOINT_GAP)

    waypoints = _ring_waypoints(cylinders, safe_radii, levels)
    inside = np.all((waypoints >= 0) & (waypoints <= limits), axis=1)
    waypoints = waypoints[inside]
    free = _clear_segments(waypoints, waypoints, cylinders, safe_radii_sq)
    nodes = np.vstack((start, search_goal, waypoints[free]))

    # 先将搜索长度限制在直线距离的 1.01 倍以内。若无解，再取消上限重新搜索。
    length_limit = 1.01 * np.linalg.norm(search_goal - start)
    path = _search(nodes, cylinders, safe_radii_sq, length_limit)
    if path is None:
        path = _search(nodes, cylinders, safe_radii_sq)
    if path is None:
        raise RuntimeError("No collision-free path was found in the visibility graph.")

    if planar:
        segment_lengths = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
        traveled = np.concatenate(([0.0], np.cumsum(segment_lengths)))
        path[:, 2] = start[2] + (goal[2] - start[2]) * (traveled / traveled[-1])
        path[-1] = goal
    return path


def _ring_waypoints(cylinders, safe_radii, levels):
    angles = np.arange(_RING_SAMPLES) * (2 * np.pi / _RING_SAMPLES)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    # 采样点取外接正多边形的顶点，使相邻点间的弦也落在安全圆外。
    ring_radii = safe_radii / np.cos(np.pi / _RING_SAMPLES) + _WAYPOINT_GAP
    ring_xy = cylinders[:, None, :2] + ring_radii[:, None, None] * directions
    return np.vstack([
        np.column_stack((ring_xy.reshape(-1, 2), np.repeat(level, _RING_SAMPLES)))
        for level in levels
    ])


def _clear_segments(origins, targets, cylinders, safe_radii_sq):
    """检查整条线段。起点可由所有目标共用，也可与每个目标一一配对。"""
    dx, dy, dz = (targets - origins).T[:, :, None]
    center_x, center_y, top, _ = cylinders.T
    offset_x = center_x - origins[..., 0, None]
    offset_y = center_y - origins[..., 1, None]
    origin_z = origins[..., 2, None]

    # 在水平面上将圆心投影到线段所在的直线，求最近点对应的参数。
    horizontal_sq = dx**2 + dy**2
    dot = dx * offset_x + dy * offset_y
    closest = np.divide(dot, horizontal_sq, out=np.zeros_like(dot), where=horizontal_sq > 0)

    # 只检查线段位于柱顶及以下的部分，将投影参数截断到这段区间。
    below_top = np.minimum(origin_z, targets[:, 2, None]) <= top
    if np.any(dz):
        cap_delta = np.clip(top - origin_z, np.minimum(dz, 0), np.maximum(dz, 0))
        cap_fraction = np.divide(cap_delta, dz, out=np.zeros_like(dot), where=dz != 0)
        lower = np.where(dz < 0, cap_fraction, 0.0)
        upper = np.where(dz > 0, cap_fraction, 1.0)
        closest = np.clip(closest, lower, upper)
    else:
        closest = np.clip(closest, 0.0, 1.0)

    distance_sq = (offset_x - closest * dx)**2 + (offset_y - closest * dy)**2
    return ~np.any(below_top & (distance_sq <= safe_radii_sq), axis=1)


def _search(nodes, cylinders, safe_radii_sq, length_limit=np.inf):
    goal_index = 1
    # 节点 0 是起点，节点 1 是终点。到终点的欧氏距离是剩余路程的下界。
    remaining = np.linalg.norm(nodes - nodes[goal_index], axis=1)
    cost = np.full(len(nodes), np.inf)
    cost[0] = 0.0
    parent = np.full(len(nodes), -1, dtype=int)
    closed = np.zeros(len(nodes), dtype=bool)
    queue = [(remaining[0], remaining[0], 0)]

    while queue:
        _, _, current = heappop(queue)
        if closed[current]:
            continue
        if current == goal_index:
            break
        closed[current] = True

        candidates = np.flatnonzero(~closed)
        edge_lengths = np.linalg.norm(nodes[candidates] - nodes[current], axis=1)
        tentative = cost[current] + edge_lengths
        # 先按代价筛选，再对可能改进路径的边做碰撞检测。
        promising = (tentative < cost[candidates]) & (
            tentative + remaining[candidates] <= length_limit
        )
        candidates, tentative = candidates[promising], tentative[promising]
        visible = _clear_segments(nodes[current], nodes[candidates], cylinders, safe_radii_sq)
        neighbors, new_costs = candidates[visible], tentative[visible]
        cost[neighbors] = new_costs
        parent[neighbors] = current
        for neighbor, length in zip(neighbors, new_costs):
            heuristic = remaining[neighbor]
            heappush(queue, (length + heuristic, heuristic, neighbor))
    else:
        return None

    # 从终点沿父节点回溯，最后反转为飞行顺序。
    route = [goal_index]
    while route[-1] != 0:
        route.append(parent[route[-1]])
    return nodes[route[::-1]]
