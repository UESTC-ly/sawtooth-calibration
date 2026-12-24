importScripts('fit.js')
importScripts('vertices.js')

function coverageSummary(samples) {
  const xs = samples.map(p => p.x)
  const ys = samples.map(p => p.y)
  const region = coverage(samples).region
  const left = Math.min(...xs), right = Math.max(...xs)
  const top = Math.floor(Math.min(...ys)), bottom = Math.floor(Math.max(...ys))
  return {
    sensor_size: [2560, 832],
    measured_column_span: [left, right],
    measured_row_span: [top, bottom],
    measured_bbox: [left, top, right - left + 1, bottom - top + 1],
    extrapolated: {
      left_columns: left ? [0, left - 1] : null,
      right_columns: right < 2559 ? [right + 1, 2559] : null
    },
    mathematical_sensor_roi: [0, 0, 2560, 832],
    measured_hull_uv: region.hull_uv,
    point_count_grid: region.counts,
    model_domain: 'full_sensor_after_projection_checks'
  }
}

function statistics(points, field, names) {
  const distances = []
  let sum = 0, sum2 = 0
  const stats = {}
  function record(key, value, p) {
    const absolute = Math.abs(value)
    if (!Number.isFinite(absolute)) throw Error('计算结果无效，请检查尺寸和齿边。')
    if (!stats[key] || absolute > stats[key].absolute)
      stats[key] = {absolute, frame: names[p.frame], edge: p.edge, sensor_uv: [p.x, p.y]}
  }
  for (const p of points) {
    const [dx, dz] = p[field]
    const distance = Math.hypot(dx, dz)
    sum += distance
    sum2 += distance ** 2
    distances.push(distance)
    record('max_distance_mm', distance, p)
    record('max_abs_x_mm', dx, p)
    record('max_abs_z_mm', dz, p)
  }
  distances.sort((a, b) => a - b)
  const index = (points.length - 1) * 0.95
  const lower = distances[Math.floor(index)]
  stats.p95_mm = lower + (distances[Math.ceil(index)] - lower) * (index % 1)
  stats.mean_mm = sum / points.length
  stats.rmse_mm = Math.sqrt(sum2 / points.length)
  return stats
}

function hull(points) {
  function chain(ordered) {
    const result = []
    for (const [x, y] of ordered) {
      while (result.length >= 2) {
        const [a, b] = result.at(-2), [c, d] = result.at(-1)
        if ((c-a)*(y-b) > (d-b)*(x-a)) break
        result.pop()
      }
      result.push([x, y])
    }
    return result.slice(0, -1)
  }
  const sorted = points.map(p => [p.x, p.y]).sort((a, b) => a[0] - b[0] || a[1] - b[1])
  return chain(sorted).concat(chain(sorted.reverse()))
}

function gridImage(region, values, kind) {
  const bytes = new Uint8Array(100)
  const view = new DataView(bytes.buffer)
  values.forEach((value, index) => {
    if (kind === 'int32') view.setInt32(4 * index, value, true)
    else {
      if (!Number.isFinite(Math.fround(value))) throw Error('残差越界，请检查尺寸。')
      view.setFloat32(4 * index, value, true)
    }
  })
  const Pixels = {
    numOfElems: 25, elemSz: 4, endian: 'little', elemTypes: [kind],
    data: btoa(String.fromCharCode(...bytes))
  }
  const [x, y] = region.origin_uv, [du, dv] = region.step_uv
  return {class: 'Image', data: {
    PixelSize: {x: du, y: dv, z: 1}, Origin: {x, y, z: 0},
    HandleZeroPixels: 'Default', Data: {ImageType: kind, Width: 5, Height: 5, Pixels}
  }}
}

function coverage(points) {
  const polygon = hull(points)
  const xs = polygon.map(p => p[0]), ys = polygon.map(p => p[1])
  const left = Math.min(...xs), right = Math.max(...xs), top = Math.min(...ys)
  const du = (right - left) / 5, dv = (Math.max(...ys) - top) / 5
  const cells = Array.from({length: 25}, () => [])
  for (const {x, y, error} of points) {
    const col = Math.min(4, Math.floor((x - left) / du))
    const row = Math.min(4, Math.floor((y - top) / dv))
    cells[row * 5 + col].push(error)
  }
  const counts = cells.map(cell => cell.length)
  const region = {
    origin_uv: [left, top], step_uv: [du, dv], hull_uv: polygon,
    counts: Array.from({length: 5}, (_, i) => counts.slice(5*i, 5*i + 5))
  }
  const grids = {PointCount: gridImage(region, counts, 'int32')}
  for (const [i, axis] of ['X', 'Z'].entries()) {
    const mean = cells.map(cell => cell.reduce((sum, e) => sum + e[i], 0) / (cell.length || 1))
    const max = cells.map(cell => cell.reduce((v, e) => Math.max(v, Math.abs(e[i])), 0))
    grids['AverageResidual' + axis] = gridImage(region, mean, 'float32')
    grids['MaximumResidual' + axis] = gridImage(region, max, 'float32')
  }
  return {region, grids, columns: [left, right]}
}

function model(params, grids, report) {
  const cx = params.at(-2), cy = params.at(-1)
  // The exported homography acts on coordinates relative to LensCenter.
  const denom = 1 + params[6]*cx + params[7]*cy
  function row(i, scale, offset) {
    const a = params[i], b = params[i+1]
    return [a, b, offset + a*cx + b*cy].map(value => value * scale / denom)
  }
  return {class: 'Image.SheetOfLight.Model', data: {
    FileVersion: 2, CurrentState: 'CALIBRATED', SkewMode: 'XZ_IN_LIGHT_PLANE',
    FocalLength: 1000, SensorSize: {x: 2560, y: 832},
    LensCenter: {x: 1280 + 1000*cx, y: 416 + 1000*cy},
    Skew: {x: 0, y: 1, z: 0},
    Homography: [row(0, report.pitch_mm / 2, params[2]), row(3, report.height_mm, params[5]), row(6, 1, 1)],
    Pose: [[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]],
    LensCoefficients: [params.at(-4), params.at(-3), 0, 0, 0, 0, 0],
    SheetCurve: [0,0,0,0,0,0], CalibratedRegion: grids,
    CalibrationError: report.fit.mean_mm, CalibrationErrorMax: report.fit.max_distance_mm.absolute
  }}
}

function checkedNormal(params, samples) {
  const normal = Math.sqrt(squaredNorm(evaluate(params, samples)) / samples.length)
  if (!(normal <= 5)) throw Error('齿边匹配不稳定，请核对图像、阈值和齿号。')
  checkProjection(params)
  return normal
}

function vertexStatistics(references, samples, params, pitch, height, names) {
  const points = references.flatMap((group, frame) => group.map(vertex => {
    const [x, y] = vertex.sensor_uv
    const u = (x - 1280) / 1000, v = (y - 416) / 1000
    const point = {frame, edge: vertex.index, x, y, u, v, vertex}
    point.error = vertexOffset(params, point, pitch, height)
    vertex.fit_xz_mm = point.error
    vertex.held_xz_mm = null
    return point
  }))
  function summarize(group, field) {
    if (!group.length) return null
    const stats = statistics(group, field, names)
    for (const key of ['max_distance_mm', 'max_abs_x_mm', 'max_abs_z_mm']) {
      stats[key].index = stats[key].edge
      delete stats[key].edge
    }
    return stats
  }
  const ids = [...new Set(points.map(p => p.edge))]
  for (const [step, id] of ids.entries()) {
    postMessage({progress: '正在留出尖点两侧整边　' + (step + 1) + ' / ' + ids.length})
    const remaining = samples.filter(p => p.edge !== id && p.edge !== id - 1)
    if (new Set(remaining.map(p => p.frame)).size < names.length) continue
    let trial
    try {
      trial = fit(remaining, names.length)
      checkedNormal(trial, remaining)
    } catch (error) {
      // A reduced data set may lack enough constraints for a valid projection.
      if (error.constructor !== Error) throw error
      continue
    }
    for (const point of points) {
      if (point.edge !== id) continue
      const offset = vertexOffset(trial, point, pitch, height)
      if (!offset.every(Number.isFinite)) continue
      point.held = offset
      point.vertex.held_xz_mm = offset
    }
  }
  const valid = points.filter(p => p.held)
  return {count: points.length, validated: valid.length,
          fit: summarize(points, 'error'), validation: summarize(valid, 'held')}
}

function calibrate({images, names, pitch, height, threshold}) {
  if (![pitch, height].every(v => Number.isFinite(v) && v > 0) ||
      !Number.isInteger(threshold) || threshold < 5 || threshold > 255)
    throw Error('请检查尺寸和灰度阈值。')
  const peaks = images.map(() => new Map())
  const groups = images.map((image, i) => detect(image, threshold, i, names[i], peaks[i]))
  const samples = groups.flat()
  const params = fit(samples, names.length)
  const normal = checkedNormal(params, samples)
  for (const point of samples) point.error = residual(params, point, pitch, height)
  const vertices = groups.map((group, i) => locateVertices(group, params, peaks[i]))
  const references = vertices.map(frame => frame.filter(v => v.method === 'two_edges'))
  const checks = []
  const edges = [...new Set(samples.map(p => p.edge))]
  for (const [index, edge] of edges.entries()) {
    postMessage({progress: '正在整边留出验证　' + (index + 1) + ' / ' + edges.length})
    const trial = fit(samples.filter(p => p.edge !== edge), names.length)
    for (const point of samples) {
      if (point.edge === edge) point.held = residual(trial, point, pitch, height)
    }
    references.forEach((frame, i) => {
      const targets = frame.filter(v => v.edges.includes(edge))
      if (!targets.length) return
      const remaining = groups[i].filter(p => p.edge !== edge)
      const estimates = locateVertices(remaining, trial, peaks[i])
      for (const {index, sensor_uv} of targets) {
        const estimate = estimates.find(v => v.index === index && v.method === 'one_edge')
        let distance = null
        if (estimate) {
          const [x, y] = estimate.sensor_uv
          distance = Math.hypot(x - sensor_uv[0], y - sensor_uv[1])
        }
        checks.push({frame: names[i], hidden_edge: edge, index, distance_px: distance})
      }
    })
  }
  function summarizeChecks(items) {
    const distances = items.map(c => c.distance_px).filter(Number.isFinite)
    return {
      attempts: items.length, resolved: distances.length,
      mean_px: distances.length ? distances.reduce((sum, d) => sum + d, 0) / distances.length : null,
      max_px: distances.length ? Math.max(...distances) : null
    }
  }
  const vertexValidation = {...summarizeChecks(checks), checks,
                            peaks: summarizeChecks(checks.filter(c => c.index % 2))}
  const {region, grids, columns} = coverage(samples)
  const summarize = points => ({
    points: points.length,
    fit: statistics(points, 'error', names),
    validation: statistics(points, 'held', names)
  })
  const report = {
    pitch_mm: pitch, height_mm: height, threshold, columns, normal_rmse_px: normal,
    ...summarize(samples), sensor_roi: region, coverage: coverageSummary(samples),
    vertex_validation: vertexValidation,
    vertex_errors: vertexStatistics(references, samples, params, pitch, height, names),
    frames: groups.map((group, i) => ({
      name: names[i], ...summarize(group), vertices: vertices[i]
    }))
  }
  const lines = groups.map(group => group.map(({edge, x, y}) => ({edge, x, y})))
  return {model: model(params, grids, report), report, lines}
}

self.onmessage = ({data}) => {
  try {
    postMessage(calibrate(data))
  } catch (error) {
    postMessage({error: error.message})
  }
}
