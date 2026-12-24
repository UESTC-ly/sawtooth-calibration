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
    k1, k2, cx, cy = params[-4:]
    u, v = (x - 1280) / 1000 - cx, (y - 416) / 1000 - cy
    h = np.append(params[:8], 1).reshape(3, 3)
    dx, dz = np.vstack(([0, 0], params[8:-4].reshape(-1, 2)))[frame.astype(int)].T
    r = u*u + v*v
    scale = 1 + k1*r + k2*r*r
    # H uses sensor-centered coordinates throughout optimization.
    a, b = u*scale + cx, v*scale + cy
    # X in half-pitches, Z in tooth heights. Each edge obeys Z = m X + c.
    m = 1 - 2*(edge % 2)
    c = edge % 2 + dz - m*(edge + dx)
    l, n, t = h[1,:,None] - h[0,:,None]*m - h[2,:,None]*c
    radial = 2*k1 + 4*k2*r
    cross = u*v*radial
    gu = l*(scale + u*u*radial) + n*cross
    gv = n*(scale + v*v*radial) + l*cross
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
    rows, weights = joint_constraints(samples)
    fixed = optimize(params, rows, weights, len(params)-2 if count is None else count)
    # Center derivatives vanish at zero distortion. Refine only after fitting k1,k2.
    if count is not None or len(np.unique(edge)) < 6:
        return fixed
    try:
        refined = optimize(fixed, rows, weights, len(params))
    except np.linalg.LinAlgError:
        return fixed
    if (np.all(abs(refined[-2:]) < [1.28, .416]) and valid_projection(refined)
            and rms(evaluate(refined, samples)) < 0.95*rms(evaluate(fixed, samples))):
        return refined
    return fixed


def valid_projection(params):
    extent = np.array([1.28, .416])
    k1, k2, cx, cy = params[-4:]
    far = extent + np.abs([cx, cy])
    rmax = far @ far
    # The radial derivative and the displacement bound are quadratic in r².
    radii = [0., rmax]
    if k2:
        radii.extend(np.clip([-3*k1/(10*k2), -k1/(2*k2)], 0, rmax))
    r = np.array(radii)
    bound = abs(params[6:8])
    shift = np.max(abs(k1*r + k2*r*r))
    return (np.min(1 + 3*k1*r + 5*k2*r*r) > 0
            and bound @ extent + shift*(bound @ far) < 1)


def optimize(params, samples, base_weights, count):
    for iteration in range(35):
        error = evaluate(params, samples)
        robust = np.minimum(1, (5 if iteration < 4 else 1)/np.maximum(abs(error), 1e-9))
        weights = np.sqrt(base_weights * robust)
        jac = np.column_stack([(evaluate(params + step, samples) - error)/1e-6
                               for step in np.eye(len(params))[:count]*1e-6])
        update, _, rank, _ = np.linalg.lstsq(jac*weights[:, None], -error*weights, rcond=None)
        if rank < count:
            raise np.linalg.LinAlgError('Insufficient constraints')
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
    # V2 applies H relative to LensCenter. Absorb the coordinate shift into H.
    center = params[-2:]
    matrix[:, 2] += matrix[:, :2] @ center
    matrix /= matrix[2, 2]
    matrix[0] *= pitch / 2
    matrix[1] *= height
    result = make_model(2560, 832, [1280, 416] + 1000*center, 1000, matrix.ravel().tolist())
    result['data']['LensCoefficients'] = [*params[-4:-2], 0, 0, 0, 0, 0]
    if samples is not None:
        result['data']['CalibratedRegion'] = calibrated_region(params, samples, pitch, height)
    return result
