"""Coverage of measurements in full sensor pixel coordinates."""
import base64

import numpy as np


def hull(points):
    """Convex envelope of subpixel samples, counterclockwise in numeric (u,v)."""
    def chain(ordered):
        result = []
        for x, y in ordered:
            while len(result) >= 2:
                a, b = result[-2]
                c, d = result[-1]
                if (c-a)*(y-b) > (d-b)*(x-a):
                    break
                result.pop()
            result.append((float(x), float(y)))
        return result[:-1]

    ordered = sorted(map(tuple, points))
    polygon = chain(ordered) + chain(reversed(ordered))
    if len(polygon) < 3:
        raise ValueError("No 2D calibration coverage")
    return polygon


def coverage(samples):
    points = samples[:, 2:4]
    origin = points.min(axis=0)
    step = np.ptp(points, axis=0) / 5
    if np.any(step <= 0):
        raise ValueError("Degenerate calibration region")
    cells = np.clip(np.floor((points-origin)/step).astype(int), 0, 4)
    indices = cells[:, 1]*5 + cells[:, 0]
    region = {
        'origin_uv': origin.tolist(),
        'step_uv': step.tolist(),
        'counts': np.bincount(indices, minlength=25).reshape(5, 5).tolist(),
        'hull_uv': hull(points),
    }
    return region, indices


def region_summary(samples, params=None):
    """Report measured, extrapolated, and mathematical sensor domains."""
    region, _ = coverage(samples)
    columns = [int(samples[:, 2].min()), int(samples[:, 2].max())]
    rows = [int(samples[:, 3].min()), int(samples[:, 3].max())]
    measured = [columns[0], rows[0], columns[1] - columns[0] + 1, rows[1] - rows[0] + 1]
    extrapolated = {
        'left_columns': [0, columns[0] - 1] if columns[0] else None,
        'right_columns': [columns[1] + 1, 2559] if columns[1] < 2559 else None,
    }
    result = {
        'sensor_size': [2560, 832],
        'measured_column_span': columns,
        'measured_row_span': rows,
        'measured_bbox': measured,
        'measured_hull_uv': region['hull_uv'],
        'extrapolated': extrapolated,
        'mathematical_sensor_roi': [0, 0, 2560, 832],
        'point_count_grid': region['counts'],
    }
    if params is not None:
        result['model_domain'] = 'full_sensor_after_projection_checks'
    return result


def accepts_roi(region, roi):
    """Require the whole sensor rectangle inside the hull and occupied cells."""
    x, y, width, height = roi
    if any(not isinstance(n, (int, np.integer)) for n in roi) or min(width, height) < 1:
        return False
    right, bottom = x + width - 1, y + height - 1
    if x < 0 or y < 0 or right >= 2560 or bottom >= 832:
        return False
    corners = np.array([[x, y], [right, y], [x, bottom], [right, bottom]])
    polygon = np.array(region['hull_uv'])
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        dx, dy = end - start
        if np.any(dx*(corners[:, 1]-start[1]) - dy*(corners[:, 0]-start[0]) < -1e-8):
            return False
    cells = np.floor((corners-region['origin_uv'])/region['step_uv']).astype(int)
    (left, top), (right, bottom) = np.clip(cells[[0, 3]], 0, 4)
    return bool(np.all(np.array(region['counts'])[top:bottom+1, left:right+1] > 0))


def grid_image(region, grid, kind):
    values = np.asarray(grid, dtype='<i4' if kind == 'int32' else '<f4')
    if values.shape != (5, 5) or not np.isfinite(values).all():
        raise ValueError("Invalid region grid")
    pixels = {
        'numOfElems': values.size, 'elemSz': values.itemsize,
        'endian': 'little', 'elemTypes': [kind],
        'data': base64.b64encode(values.tobytes()).decode('ascii'),
    }
    u, v = region['origin_uv']
    du, dv = region['step_uv']
    return {'class': 'Image', 'data': {
        'PixelSize': {'x': du, 'y': dv, 'z': 1},
        'Origin': {'x': u, 'y': v, 'z': 0},
        'HandleZeroPixels': 'Default',
        'Data': {'ImageType': kind, 'Width': 5, 'Height': 5, 'Pixels': pixels},
    }}


def vertex_offsets(params, samples, pitch, height):
    """XZ displacement from the indexed vertex, i.e. the start of edge i."""
    matrix = np.append(params[:8], 1).reshape(3, 3)
    matrix[0] *= pitch / 2
    matrix[1] *= height
    frame, edge, x, y = samples.T
    uv = (np.column_stack((x, y)) - [1280, 416])/1000 - params[-2:]
    r2 = np.sum(uv**2, axis=1)
    uv *= (1 + params[-4]*r2 + params[-3]*r2**2)[:, None]
    uv += params[-2:]
    projected = np.column_stack((uv, np.ones(len(uv)))) @ matrix.T
    world = projected[:, :2]/projected[:, 2:]
    shifts = np.vstack(([0, 0], params[8:-4].reshape(-1, 2)))
    start = (np.column_stack((edge, edge % 2)) + shifts[frame.astype(int)]) * [pitch/2, height]
    return world - start


def segment_residuals(params, samples, pitch, height):
    """World displacement from the nearest point on the assigned tooth segment."""
    edge = samples[:, 1]
    direction = np.column_stack((np.full(len(edge), pitch/2), (1-2*(edge % 2))*height))
    delta = vertex_offsets(params, samples, pitch, height)
    fraction = np.sum(delta*direction, axis=1)/np.sum(direction**2, axis=1)
    return delta - np.clip(fraction, 0, 1)[:, None]*direction


def calibrated_region(params, samples, pitch, height):
    region, indices = coverage(samples)
    residual = segment_residuals(params, samples, pitch, height)
    result = {'PointCount': grid_image(region, region['counts'], 'int32')}
    for axis, values in zip('XZ', residual.T):
        averages = np.zeros(25)
        maxima = np.zeros(25)
        for index in np.unique(indices):
            subset = values[indices == index]
            averages[index] = subset.mean()
            maxima[index] = np.max(np.abs(subset))
        result['AverageResidual'+axis] = grid_image(region, averages.reshape(5, 5), 'float32')
        result['MaximumResidual'+axis] = grid_image(region, maxima.reshape(5, 5), 'float32')
    return result
