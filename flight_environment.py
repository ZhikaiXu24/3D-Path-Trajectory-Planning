"""生成圆柱障碍物，检查飞行空间边界与碰撞，并绘制三维场景。"""

import numpy as np
import matplotlib.pyplot as plt


class FlightEnvironment:
    def __init__(self, obs_num):
        self.env_width = 20.0
        self.env_length = 20.0
        self.env_height = 5
        self.space_size = (self.env_width, self.env_length, self.env_height)
        self._obs_num = obs_num

        # 半径在 0.1 至 0.3 m 之间，所有圆柱都从地面延伸到场景顶部。
        self.cylinders = self.generate_random_cylinders(
            self.space_size, self._obs_num, 0.1, 0.3, 5, 5
        )

    def generate_random_cylinders(self, space_size, N, min_radius, max_radius,
                                  min_height, max_height, max_tries=100000):
        """生成互不重叠的圆柱，每行依次为圆心 x、圆心 y、高度和半径。"""
        X, Y, Z = space_size
        cylinders = []
        tries = 0

        while len(cylinders) < N and tries < max_tries:
            tries += 1

            r = np.random.uniform(min_radius, max_radius)
            h = np.random.uniform(min_height, min(max_height, Z))

            x = np.random.uniform(r, X - r)
            y = np.random.uniform(r, Y - r)

            candidate = np.array([x, y, h, r])

            # 地图只排除实体重叠。规划时另外考虑飞行所需的安全净距。
            no_overlapping = True
            for c in cylinders:
                dx = x - c[0]
                dy = y - c[1]
                dist = np.hypot(dx, dy)
                if dist < (r + c[3]):
                    no_overlapping = False
                    break

            if no_overlapping:
                cylinders.append(candidate)

        if len(cylinders) < N:
            raise RuntimeError("Unable to generate a sufficient number of non-overlapping cylinders with the given parameters. Please reduce N or decrease the radius range.")

        return np.vstack(cylinders)

    def is_outside(self, point):
        """判断点是否越界，允许点落在场景边界上。"""
        x, y, z = point
        return not (0 <= x <= self.env_width and
                    0 <= y <= self.env_length and
                    0 <= z <= self.env_height)

    def is_collide(self, point, epsilon=0.2):
        """判断点是否落在圆柱或水平安全余量内，接触膨胀边界也视为碰撞。"""
        px, py, pz = point
        for cx, cy, h, r in self.cylinders:
            if not (0 <= pz <= h):
                continue
            dist_xy = np.sqrt((px - cx)**2 + (py - cy)**2)
            if dist_xy <= (r + epsilon):
                return True
        return False

    def plot_cylinders(self, path=None, *, show=True, ax=None):
        """绘制圆柱和可选的折线路径，传入 ax 时复用已有坐标轴。"""
        if ax is None:
            ax = plt.figure().add_subplot(111, projection='3d')
        fig = ax.figure
        # 使用固定视角，方便比较不同障碍物密度下的路径。
        ax.view_init(elev=41, azim=-61)

        # 依次绘制柱面和顶盖，半透明表面便于观察被遮挡的路径。
        for cx, cy, h, r in self.cylinders:
            z = np.linspace(0, h, 30)
            theta = np.linspace(0, 2 * np.pi, 30)
            theta, z = np.meshgrid(theta, z)

            x = cx + r * np.cos(theta)
            y = cy + r * np.sin(theta)

            ax.plot_surface(x, y, z, color='skyblue', alpha=0.62, shade=False)
            theta2 = np.linspace(0, 2*np.pi, 30, endpoint=False)
            x_top = cx + r * np.cos(theta2)
            y_top = cy + r * np.sin(theta2)
            z_top = np.ones_like(theta2) * h
            ax.plot_trisurf(x_top, y_top, z_top, color='steelblue', alpha=0.62, shade=False)

        ax.set_xlim(0, self.env_width)
        ax.set_ylim(0, self.env_length)
        ax.set_zlim(0, self.env_height)

        if path is not None:
            path = np.array(path)
            xs, ys, zs = path[:, 0], path[:, 1], path[:, 2]
            ax.plot(xs, ys, zs, color='tab:red', linewidth=2.8)
            ax.scatter(xs[0], ys[0], zs[0], s=40)
            ax.scatter(xs[-1], ys[-1], zs[-1], s=40)
        self.set_axes_equal(ax)
        if show:
            plt.show()
        return fig

    def set_axes_equal(self, ax):
        """以各轴中点为中心，将三个坐标轴的显示范围调成相同长度。"""
        x_limits = ax.get_xlim3d()
        y_limits = ax.get_ylim3d()
        z_limits = ax.get_zlim3d()

        x_range = abs(x_limits[1] - x_limits[0])
        y_range = abs(y_limits[1] - y_limits[0])
        z_range = abs(z_limits[1] - z_limits[0])

        max_range = max([x_range, y_range, z_range]) / 2.0

        mid_x = (x_limits[0] + x_limits[1]) * 0.5
        mid_y = (y_limits[0] + y_limits[1]) * 0.5
        mid_z = (z_limits[0] + z_limits[1]) * 0.5

        ax.set_xlim3d([mid_x - max_range, mid_x + max_range])
        ax.set_ylim3d([mid_y - max_range, mid_y + max_range])
        ax.set_zlim3d([mid_z - max_range, mid_z + max_range])
