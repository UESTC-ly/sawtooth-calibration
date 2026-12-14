import numpy as np
from calibration_region import calibrated_region
from vertices import joint_constraints


def make_model(width, height, lens_center, focal_length, homography):
    return {
        "class": "Image.SheetOfLight.Model",
        "data": {
            "FileVersion": 2,
            "CurrentState": "CALIBRATED",
            "SkewMode": "XZ_IN_LIGHT_PLANE",
            "FocalLength": focal_length,
            "SensorSize": {"x": width, "y": height},
            "LensCenter": {"x": lens_center[0], "y": lens_center[1]},
            "Skew": {"x": 0, "y": 1, "z": 0},
            "Homography": [homography[0:3], homography[3:6], homography[6:9]],
            "Pose": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            "LensCoefficients": [0, 0, 0, 0, 0, 0, 0],
            "SheetCurve": [0, 0, 0, 0, 0, 0],
        },
    }


def evaluate(params, samples):
    frame, edge, x, y = samples.T
    u, v = (x - 1280) / 1000, (y - 416) / 1000
    h = np.append(params[:8], 1).reshape(3, 3)
    dx, dz = np.vstack(([0, 0], params[8:-4].reshape(-1, 2)))[frame.astype(int)].T
    k1, k2, p1, p2 = params[-4:]
    r = u*u + v*v
    scale = 1 + k1*r + k2*r*r
    a = u*scale + 2*p1*u*v + p2*(r + 2*u*u)
    b = v*scale + 2*p2*u*v + p1*(r + 2*v*v)
    # X in half-pitches, Z in tooth heights. Each edge obeys Z = m X + c.
    m = 1 - 2*(edge % 2)
    c = edge % 2 + dz - m*(edge + dx)
    l, n, t = h[1,:,None] - h[0,:,None]*m - h[2,:,None]*c
    radial = 2*k1 + 4*k2*r
    cross = u*v*radial + 2*p1*u + 2*p2*v
    gu = l*(scale + u*u*radial + 2*p1*v + 6*p2*u) + n*cross
    gv = n*(scale + v*v*radial + 6*p1*v + 2*p2*u) + l*cross
    # First-order normal distance to the projected line, in sensor pixels.
    return 1000*(l*a + n*b + t)/np.hypot(gu, gv)


def fit(samples, count=None):
    # Initialize H from the reference frame, then estimate board translations.
    frames = samples[:, 0].astype(int)
    params = np.zeros(12 + 2*frames.max())
    reference = samples[frames == 0]
    uv = np.column_stack(((reference[:, 2:]-[1280,416])/1000, np.ones(len(reference))))
    edge = reference[:, 1]
    slope = 1 - 2*(edge % 2)
    intercept = edge % 2 - slope*edge
    rows = np.column_stack((-slope[:, None]*uv, uv, -intercept[:, None]*uv[:, :2]))
    params[:8], _, rank, _ = np.linalg.lstsq(rows, intercept, rcond=None)
    if rank < 8:
        raise ValueError('首帧齿边约束不足')
    samples, base_weights = joint_constraints(samples)
    if count is None:
        count = len(params)-2
    for iteration in range(35):
        error = evaluate(params, samples)
        robust = np.minimum(1, (5 if iteration < 4 else 1)/np.maximum(abs(error), 1e-9))
        weights = np.sqrt(base_weights * robust)
        jac = np.column_stack([(evaluate(params + step, samples) - error)/1e-6
                               for step in np.eye(len(params))[:count]*1e-6])
        update, _, rank, _ = np.linalg.lstsq(jac*weights[:, None], -error*weights, rcond=None)
        if rank < count:
            raise ValueError('Insufficient constraints')
        if np.linalg.norm(update) < 1e-8:
            break
        for fraction in (1, .5, .25, .125, .0625):
            trial = params.copy()
            trial[:count] += fraction*update
            if np.linalg.norm(evaluate(trial, samples)*weights) < np.linalg.norm(error*weights):
                params = trial
                break
        else:
            break
    return params


def rms(values):
    return float(np.sqrt(np.mean(values**2)))


def maximum(samples, values, names=None):
    index = np.argmax(np.abs(values))
    frame, edge, u, v = samples[index]
    return {'absolute': float(abs(values[index])), 'frame': names[int(frame)] if names else int(frame),
            'edge': int(edge), 'sensor_uv': [float(u), float(v)]}


def segment_errors(samples, residuals, names=None):
    distance = np.linalg.norm(residuals, axis=1)
    return {
        'rmse_mm': rms(distance),
        'max_distance_mm': maximum(samples, distance, names),
        'max_abs_x_mm': maximum(samples, residuals[:, 0], names),
        'max_abs_z_mm': maximum(samples, residuals[:, 1], names),
    }


def model(params, pitch, height, samples=None):
    matrix = np.append(params[:8], 1).reshape(3, 3)
    matrix[0] *= pitch / 2
    matrix[1] *= height
    result = make_model(2560, 832, (1280, 416), 1000, matrix.ravel().tolist())
    result['data']['LensCoefficients'] = [*params[-4:-2], 0, 0, 0, 0, 0]
    if samples is not None:
        result['data']['CalibratedRegion'] = calibrated_region(params, samples, pitch, height)
    return result
