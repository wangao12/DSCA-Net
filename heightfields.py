"""Original relief generators with isolated per-scenario random state."""

import numpy as np
from scipy import ndimage


def sine(trench_start_x, rng):
    """The supplied terrain generator with the western endpoint exposed."""
    nrow, ncol = 257, 257
    size_x, size_y = 12.0, 12.0
    base_height = 0.6

    x = np.linspace(-size_x, size_x, ncol)
    y = np.linspace(-size_y, size_y, nrow)
    X, Y = np.meshgrid(x, y)

    terrain = np.ones((nrow, ncol)) * base_height

    trench_end_x = 6.0

    trench_depth = rng.uniform(0.8, 1.0)
    trench_width = rng.uniform(9.0, 12.0)
    amplitude = rng.uniform(1.5, 2.2)
    wavelength = rng.uniform(8.0, 10.0)

    trench_params = {
        "trench_start_x": trench_start_x,
        "trench_end_x": trench_end_x,
        "trench_depth": trench_depth,
        "trench_width": trench_width,
        "amplitude": amplitude,
        "wavelength": wavelength,
    }

    for i in range(ncol):
        if trench_start_x <= x[i] <= trench_end_x:
            center_y = amplitude * np.sin(2 * np.pi * x[i] / wavelength)

            for j in range(nrow):
                distance_to_center = abs(y[j] - center_y)

                if distance_to_center < trench_width / 2:
                    trench_factor = np.exp(
                        -(distance_to_center**2) / (trench_width / 6) ** 2
                    )
                    terrain[j, i] = base_height - trench_depth * trench_factor
        else:
            terrain[:, i] = base_height - trench_depth

    trench_region = np.zeros((nrow, ncol), dtype=bool)
    for i in range(ncol):
        if trench_start_x <= x[i] <= trench_end_x:
            center_y = amplitude * np.sin(2 * np.pi * x[i] / wavelength)
            for j in range(nrow):
                distance_to_center = abs(y[j] - center_y)
                if distance_to_center < trench_width * 1.5:
                    trench_region[j, i] = True

    hills = []

    hill1_center_x, hill1_center_y = -8.0, 8.0
    hill1_radius = 3.0
    hill1_height = 0.8
    hills.append((hill1_center_x, hill1_center_y, hill1_radius, hill1_height))

    hill2_center_x, hill2_center_y = 8.0, 8.0
    hill2_radius = 2.5
    hill2_height = 0.7
    hills.append((hill2_center_x, hill2_center_y, hill2_radius, hill2_height))

    hill3_center_x, hill3_center_y = -8.0, -8.0
    hill3_radius = 3.0
    hill3_height = 0.6
    hills.append((hill3_center_x, hill3_center_y, hill3_radius, hill3_height))

    hill4_center_x, hill4_center_y = 8.0, -8.0
    hill4_radius = 2.8
    hill4_height = 0.7
    hills.append((hill4_center_x, hill4_center_y, hill4_radius, hill4_height))

    for hill_center_x, hill_center_y, hill_radius, hill_height in hills:
        distance_to_hill = np.sqrt((X - hill_center_x) ** 2 + (Y - hill_center_y) ** 2)

        in_trench_range = (trench_start_x <= X) & (X <= trench_end_x)
        hill_mask = (
            (distance_to_hill < hill_radius) & (~trench_region) & in_trench_range
        )
        hill_factor = np.exp(-(distance_to_hill**2) / (hill_radius**2))

        terrain[hill_mask] += hill_height * hill_factor[hill_mask]

    num_random_hills = 3
    for _ in range(num_random_hills):
        attempts = 0
        while attempts < 10:
            center_x = rng.uniform(trench_start_x, trench_end_x)
            center_y = rng.uniform(-size_y * 0.6, size_y * 0.6)

            distance_to_trench = np.min(
                np.abs(center_y - amplitude * np.sin(2 * np.pi * x / wavelength))
            )
            if distance_to_trench > trench_width * 1.2:
                break
            attempts += 1

        if attempts < 10:
            radius = rng.uniform(1.5, 2.0)
            height = rng.uniform(0.8, 1.6)

            distance = np.sqrt((X - center_x) ** 2 + (Y - center_y) ** 2)
            mask = (distance < radius) & (~trench_region)
            factor = np.exp(-(distance**2) / (radius**2))

            terrain[mask] += height * factor[mask]

    num_small_hills = 6
    for _ in range(num_small_hills):
        center_x = rng.uniform(trench_start_x, trench_end_x)
        center_y = rng.uniform(-size_y * 0.8, size_y * 0.8)
        radius = rng.uniform(0.5, 1.5)
        height = rng.uniform(0.1, 0.3)

        distance = np.sqrt((X - center_x) ** 2 + (Y - center_y) ** 2)
        mask = distance < radius
        factor = np.exp(-(distance**2) / (radius**2))
        terrain[mask] += height * factor[mask]

    terrain = ndimage.gaussian_filter(terrain, sigma=1.0)

    noise = rng.rand(nrow, ncol) * 0.05
    trench_range_mask = (trench_start_x <= X) & (X <= trench_end_x)
    terrain[trench_range_mask] += noise[trench_range_mask]

    terrain = ndimage.gaussian_filter(terrain, sigma=0.5)

    terrain = np.maximum(terrain, 0)

    return terrain.ravel(), trench_params


def parabola(rng):
    """
    生成抛物线沟壑地形环境
    使用抛物线方程: y = a*(x - h)^2 + k
    """
    nrow, ncol = 257, 257
    size_x, size_y = 12.0, 12.0
    base_height = 0.6

    # 创建网格
    x = np.linspace(-size_x, size_x, ncol)
    y = np.linspace(-size_y, size_y, nrow)
    X, Y = np.meshgrid(x, y)

    # 初始化平坦地形
    terrain = np.ones((nrow, ncol)) * base_height

    # 定义沟壑的x轴范围
    trench_start_x = -10.0
    trench_end_x = 10.0

    # 随机生成抛物线参数
    trench_depth = rng.uniform(0.9, 1.1)  # 抛物线沟壑深度
    trench_width = rng.uniform(10.0, 10.0)  # 抛物线沟壑宽度
    parabola_a = rng.uniform(-0.05, -0.05)  # 抛物线开口向下，a为负
    parabola_h = rng.uniform(2.0, 2.0)  # 抛物线顶点x坐标偏移
    parabola_k = rng.uniform(2.0, 2.0)  # 抛物线顶点y坐标

    # 保存抛物线参数
    trench_params = {
        "trench_start_x": trench_end_x,
        "trench_end_x": trench_start_x,
        "trench_depth": trench_depth,
        "trench_width": trench_width,
        "parabola_a": parabola_a,
        "parabola_h": parabola_h,
        "parabola_k": parabola_k,
    }

    # 创建抛物线沟壑
    for i in range(ncol):
        # 检查当前x坐标是否在沟壑范围内
        if trench_start_x <= x[i] <= trench_end_x:
            # 计算抛物线沟壑中心线
            center_y = parabola_a * (x[i] - parabola_h) ** 2 + parabola_k

            for j in range(nrow):
                # 计算当前点到抛物线中心的距离
                distance_to_center = abs(y[j] - center_y)

                # 如果点在沟壑宽度内，降低高度
                if distance_to_center < trench_width / 2:
                    # 使用平滑的过渡（高斯函数）
                    trench_factor = np.exp(
                        -(distance_to_center**2) / (trench_width / 6) ** 2
                    )
                    terrain[j, i] = base_height - trench_depth * trench_factor
        else:
            # 在沟壑范围外，保持平坦地形，高度设为沟壑底部高度
            terrain[:, i] = base_height - trench_depth

    # 2. 添加丘陵地形（只添加在沟壑范围内）
    trench_region = np.zeros((nrow, ncol), dtype=bool)
    for i in range(ncol):
        if trench_start_x <= x[i] <= trench_end_x:
            center_y = parabola_a * (x[i] - parabola_h) ** 2 + parabola_k
            for j in range(nrow):
                distance_to_center = abs(y[j] - center_y)
                if distance_to_center < trench_width * 1.5:
                    trench_region[j, i] = True

    # 添加主要丘陵
    hills = []

    # 左上角丘陵
    hill1_center_x, hill1_center_y = -8.0, 8.0
    hill1_radius = 3.0
    hill1_height = 0.8
    hills.append((hill1_center_x, hill1_center_y, hill1_radius, hill1_height))

    # 右上角丘陵
    hill2_center_x, hill2_center_y = 8.0, 8.0
    hill2_radius = 2.5
    hill2_height = 0.7
    hills.append((hill2_center_x, hill2_center_y, hill2_radius, hill2_height))

    # 左下角丘陵
    hill3_center_x, hill3_center_y = -8.0, -8.0
    hill3_radius = 3.0
    hill3_height = 0.6
    hills.append((hill3_center_x, hill3_center_y, hill3_radius, hill3_height))

    # 右下角丘陵
    hill4_center_x, hill4_center_y = 8.0, -8.0
    hill4_radius = 2.8
    hill4_height = 0.7
    hills.append((hill4_center_x, hill4_center_y, hill4_radius, hill4_height))

    for hill_center_x, hill_center_y, hill_radius, hill_height in hills:
        distance_to_hill = np.sqrt((X - hill_center_x) ** 2 + (Y - hill_center_y) ** 2)
        in_trench_range = (trench_start_x <= X) & (X <= trench_end_x)
        hill_mask = (
            (distance_to_hill < hill_radius) & (~trench_region) & in_trench_range
        )
        hill_factor = np.exp(-(distance_to_hill**2) / (hill_radius**2))
        terrain[hill_mask] += hill_height * hill_factor[hill_mask]

    # 3. 添加随机丘陵
    num_random_hills = 3
    for _ in range(num_random_hills):
        attempts = 0
        while attempts < 10:
            center_x = rng.uniform(trench_start_x, trench_end_x)
            center_y = rng.uniform(-size_y * 0.6, size_y * 0.6)

            # 检查是否远离沟壑
            distance_to_trench = np.min(
                np.abs(
                    center_y - (parabola_a * (center_x - parabola_h) ** 2 + parabola_k)
                )
            )
            if distance_to_trench > trench_width * 1.2:
                break
            attempts += 1

        if attempts < 10:
            radius = rng.uniform(1.5, 2.0)
            height = rng.uniform(0.8, 1.6)

            distance = np.sqrt((X - center_x) ** 2 + (Y - center_y) ** 2)
            mask = (distance < radius) & (~trench_region)
            factor = np.exp(-(distance**2) / (radius**2))
            terrain[mask] += height * factor[mask]

    # 4. 添加小山丘
    num_small_hills = 6
    for _ in range(num_small_hills):
        center_x = rng.uniform(trench_start_x, trench_end_x)
        center_y = rng.uniform(-size_y * 0.8, size_y * 0.8)
        radius = rng.uniform(0.5, 1.5)
        height = rng.uniform(0.1, 0.3)

        distance = np.sqrt((X - center_x) ** 2 + (Y - center_y) ** 2)
        mask = distance < radius
        factor = np.exp(-(distance**2) / (radius**2))
        terrain[mask] += height * factor[mask]

    # 5. 轻量平滑处理
    terrain = ndimage.gaussian_filter(terrain, sigma=1.0)

    # 6. 添加小尺度噪声
    noise = rng.rand(nrow, ncol) * 0.05
    trench_range_mask = (trench_start_x <= X) & (X <= trench_end_x)
    terrain[trench_range_mask] += noise[trench_range_mask]

    # 7. 最终轻量平滑
    terrain = ndimage.gaussian_filter(terrain, sigma=0.5)

    # 确保没有负高度
    terrain = np.maximum(terrain, 0)

    return terrain.ravel(), trench_params
