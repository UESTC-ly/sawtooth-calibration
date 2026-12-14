"""Measure two-edge vertices in raw pixels and estimate missing ones for display."""
import numpy as np


def line(points):
    if len(points) < 2:
        return None
    x, y = np.asarray(points).T
    dx = x - x.mean()
    if dx @ dx < 1e-8:
        return None
    slope = dx @ (y - y.mean()) / (dx @ dx)
    return slope, y.mean() - slope * x.mean()


def intersection(first, second):
    if first is None or second is None:
        return None
    a, b = first
    c, d = second
    # A shallow crossing amplifies small line fitting errors.
    if abs(a - c) < 0.1 * np.hypot(1, a) * np.hypot(1, c):
        return None
    x = (d - b) / (a - c)
    return np.array([x, a*x + b])


def sensor_point(point, k1, k2):
    """Invert the radial polynomial on the sensor's monotonic radius interval."""
    if point is None:
        return None
    low, high = 0., np.hypot(1.28, .416)
    radius = np.linalg.norm(point)
    if high * (1 + k1*high**2 + k2*high**4) < radius:
        return None
    for _ in range(48):
        mid = (low + high) / 2
        if mid * (1 + k1*mid**2 + k2*mid**4) < radius:
            low = mid
        else:
            high = mid
    uv = point * (1000 / (1 + k1*high**2 + k2*high**4)) + [1280, 416]
    if 0 <= uv[0] < 2560 and 0 <= uv[1] < 832:
        return uv
    return None


def measured_vertices(group):
    """Fit disjoint end windows before calibration, independent of H and lens parameters."""
    edges = {i: group[group[:, 1] == i, 2:] for i in np.unique(group[:, 1]).astype(int)}
    direct = {}
    for index, right in edges.items():
        left = edges.get(index - 1)
        if left is None or min(len(left), len(right)) < 16:
            continue
        windows = [left[-min(64, len(left)//2):], right[:min(64, len(right)//2)]]
        fits = [line(points) for points in windows]
        uv = intersection(*fits)
        if uv is None or not (0 <= uv[0] < 2560 and 0 <= uv[1] < 832):
            continue
        if not windows[0][-1, 0] <= uv[0] <= windows[1][0, 0]:
            continue
        weights = []
        for points, (slope, intercept), endpoint in zip(windows, fits, (-1, 0)):
            x, y = points.T
            distance = np.linalg.norm(uv - points[endpoint])
            scatter = np.sqrt(np.mean((y - slope*x - intercept)**2)) / np.hypot(1, slope)
            if distance > 0.5 * np.linalg.norm(points[-1] - points[0]) or scatter > 1:
                break
            # Inverse prediction variance, discounted for sharing the underlying pixels.
            leverage = 1/len(x) + (uv[0] - x.mean())**2 / np.sum((x - x.mean())**2)
            weights.append(0.5 / leverage)
        if len(weights) == 2:
            direct[index] = dict(sensor_uv=uv.tolist(), side_weights=weights,
                                 window_sizes=[len(points) for points in windows])
    return direct


def joint_constraints(samples):
    """Use the two incident line normals as the two coordinates of a vertex constraint."""
    weights = np.ones(len(samples))
    rows, extra_weights = [], []
    for frame in np.unique(samples[:, 0]):
        mask = samples[:, 0] == frame
        for index, vertex in measured_vertices(samples[mask]).items():
            for side, edge in enumerate((index-1, index)):
                indices = np.flatnonzero(mask & (samples[:, 1] == edge))
                size = vertex['window_sizes'][side]
                window = indices[-size:] if side == 0 else indices[:size]
                weight = vertex['side_weights'][side]
                weights[window] -= weight / size
                rows.append([frame, edge, *vertex['sensor_uv']])
                extra_weights.append(weight)
    if not rows:
        return samples, weights
    return np.vstack((samples, rows)), np.r_[weights, extra_weights]


def locate(group, params):
    k1, k2 = params[-4:-2]
    lines = {}
    ends = {}
    for edge in np.unique(group[:, 1]).astype(int):
        pixels = group[group[:, 1] == edge, 2:]
        uv = (pixels - [1280, 416]) / 1000
        r = (uv**2).sum(axis=1)
        lines[edge] = line(uv * (1 + k1*r + k2*r*r)[:, None])
        ends[edge] = pixels[[0, -1]]

    def supported(uv, index, sides):
        if uv is None:
            return False
        for edge in sides:
            start, end = ends[edge]
            endpoint = start if index == edge else end
            if np.linalg.norm(uv - endpoint) > 0.5 * np.linalg.norm(end - start):
                return False
        return True

    direct = measured_vertices(group)
    corrected = {}
    for i, vertex in direct.items():
        uv = (np.array(vertex['sensor_uv']) - [1280, 416]) / 1000
        r = uv @ uv
        corrected[i] = uv * (1 + k1*r + k2*r*r)
    baselines = {}
    for parity in (0, 1):
        points = [point for i, point in corrected.items() if i % 2 == parity]
        if len(points) >= 3:
            baselines[parity] = line(points)

    vertices = []
    for index in range(min(lines), max(lines)+2):
        sides = [i for i in (index-1, index) if i in lines]
        vertex = dict(index=index, kind='peak' if index % 2 else 'valley',
                      method='unresolved', edges=sides, sensor_uv=None)
        if index in direct:
            vertex.update(method='two_edges', **direct[index])
        elif len(sides) == 1:
            point = intersection(lines[sides[0]], baselines.get(index % 2))
            candidate = sensor_point(point, k1, k2)
            if supported(candidate, index, sides):
                vertex.update(method='one_edge', sensor_uv=candidate.tolist())
        vertices.append(vertex)
    return vertices
