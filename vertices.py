"""Locate peaks and valleys from fitted edges in the undistorted sensor plane."""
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

    direct = {}
    for index in lines:
        if index - 1 in lines:
            point = intersection(lines[index-1], lines[index])
            uv = sensor_point(point, k1, k2)
            if supported(uv, index, [index-1, index]):
                direct[index] = (point, uv)

    # Only directly intersected vertices can define the peak and valley lines.
    baselines = {}
    for parity in (0, 1):
        points = [point for i, (point, _) in direct.items() if i % 2 == parity]
        if len(points) >= 3:
            baselines[parity] = line(points)

    vertices = []
    for index in range(min(lines), max(lines)+2):
        sides = [i for i in (index-1, index) if i in lines]
        uv = None
        method = 'unresolved'
        if index in direct:
            uv = direct[index][1]
            method = 'two_edges'
        elif len(sides) == 1:
            point = intersection(lines[sides[0]], baselines.get(index % 2))
            candidate = sensor_point(point, k1, k2)
            if supported(candidate, index, sides):
                uv = candidate
                method = 'one_edge'
        vertices.append(dict(index=index, kind='peak' if index % 2 else 'valley',
                             method=method, edges=sides,
                             sensor_uv=uv.tolist() if uv is not None else None))
    return vertices
