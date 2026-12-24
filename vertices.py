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


def sensor_point(point, k1, k2, cx=0., cy=0.):
    """Invert the radial polynomial on the sensor's monotonic radius interval."""
    if point is None:
        return None
    low, high = 0., np.hypot(1.28 + abs(cx), .416 + abs(cy))
    radius = np.linalg.norm(point)
    if high * (1 + k1*high**2 + k2*high**4) < radius:
        return None
    for _ in range(48):
        mid = (low + high) / 2
        if mid * (1 + k1*mid**2 + k2*mid**4) < radius:
            low = mid
        else:
            high = mid
    uv = point * (1000 / (1 + k1*high**2 + k2*high**4)) + [1280+1000*cx, 416+1000*cy]
    if 0 <= uv[0] < 2560 and 0 <= uv[1] < 832:
        return uv
    return None


def projected_vertex(index, frame, params):
    """Project an indexed, known sawtooth corner back into sensor pixels."""
    matrix = np.append(params[:8], 1.).reshape(3, 3)
    shift = np.zeros(2) if frame == 0 else params[8 + 2*(frame-1):10 + 2*(frame-1)]
    target = np.array([index + shift[0], index % 2 + shift[1], 1.])
    try:
        distorted = np.linalg.solve(matrix, target)
    except np.linalg.LinAlgError:
        return None
    if abs(distorted[2]) < 1e-12:
        return None
    distorted = distorted[:2] / distorted[2]
    return sensor_point(distorted - params[-2:], *params[-4:])


def visible_peak(image, edge, x, y):
    """Pick a supported stripe center on the untrimmed, peak-facing end."""
    step = 1 if edge % 2 else -1
    x, y = x[::step][:12], y[::step][:12]
    if (len(x) < 12 or x[0] in (0, 2559) or np.any(abs(np.diff(x)) != 1)
            or np.min(y) < 5):
        return None
    light = image[:, x].max(axis=0)
    bright = light >= 0.5 * np.median(light[5:])
    # Require neighboring support towards the body of the tooth.
    choices = np.flatnonzero(bright[:6] & bright[1:7] & bright[2:8])
    if not len(choices):
        return None
    i = choices[np.argmin(y[choices])]
    if np.median(y[8:]) - y[i] < 1 or y[i+1]-y[i] > 2 + abs(y[i+2]-y[i+1]):
        return None
    return np.array([x[i], y[i]])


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


def locate(group, params, peaks=None):
    k1, k2 = params[-4:-2]
    lines = {}
    ends = {}
    line_scatter = {}
    for edge in np.unique(group[:, 1]).astype(int):
        pixels = group[group[:, 1] == edge, 2:]
        uv = (pixels - [1280, 416]) / 1000 - params[-2:]
        r = (uv**2).sum(axis=1)
        corrected = uv * (1 + k1*r + k2*r*r)[:, None]
        lines[edge] = line(corrected)
        if lines[edge] is not None:
            slope, intercept = lines[edge]
            residual = corrected[:, 1] - slope*corrected[:, 0] - intercept
            line_scatter[edge] = np.sqrt(np.mean(residual**2)) / np.hypot(1, slope) * 1000
        ends[edge] = pixels[[0, -1]]

    def supported(uv, index, edge):
        if uv is None or lines[edge] is None:
            return False
        start, end = ends[edge]
        endpoint = start if index == edge else end
        if np.linalg.norm(uv - endpoint) > 0.5 * np.linalg.norm(end - start):
            return False
        point = (uv - [1280, 416]) / 1000 - params[-2:]
        r = point @ point
        u, v = point * (1 + k1*r + k2*r*r)
        slope, intercept = lines[edge]
        distance = 1000 * abs(v - slope*u - intercept) / np.hypot(1, slope)
        return distance <= max(2., 3*line_scatter[edge])

    direct = measured_vertices(group)
    vertices = []
    for index in range(min(lines), max(lines)+2):
        sides = [i for i in (index-1, index) if i in lines]
        vertex = dict(index=index, kind='peak' if index % 2 else 'valley',
                      method='unresolved', edges=sides, sensor_uv=None)
        if index in direct:
            vertex.update(method='two_edges', **direct[index])
        elif index % 2 and peaks is not None:
            # One fragment can stop short of the tip even when both IDs exist.
            candidate = projected_vertex(index, int(group[0, 0]), params)
            matches = []
            for edge in sides:
                peak = peaks.get(edge)
                if candidate is None or not supported(peak, index, edge):
                    continue
                distance = float(np.linalg.norm(peak - candidate))
                start, end = ends[edge]
                if distance <= max(5., 0.06 * np.linalg.norm(end-start)):
                    matches.append((edge, peak, distance))
            if len(matches) == 1:
                edge, peak, distance = matches[0]
                vertex.update(method='one_edge', edges=[edge], sensor_uv=peak.tolist(),
                              estimate='visible_peak', model_uv=candidate.tolist(),
                              model_distance_px=distance)
        elif index % 2 == 0 and len(sides) == 1:
            candidate = projected_vertex(index, int(group[0, 0]), params)
            if supported(candidate, index, sides[0]):
                vertex.update(method='one_edge', sensor_uv=candidate.tolist(),
                              estimate='calibration_model_projection')
        vertices.append(vertex)
    return vertices
