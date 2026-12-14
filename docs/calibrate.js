importScripts('fit.js')
importScripts('vertices.js')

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
  const rowX = Array.from(params.slice(0, 3), x => x * report.pitch_mm / 2)
  const rowZ = Array.from(params.slice(3, 6), z => z * report.height_mm)
  return {class: 'Image.SheetOfLight.Model', data: {
    FileVersion: 2, CurrentState: 'CALIBRATED', SkewMode: 'XZ_IN_LIGHT_PLANE',
    FocalLength: 1000, SensorSize: {x: 2560, y: 832}, LensCenter: {x: 1280, y: 416},
    Skew: {x: 0, y: 1, z: 0},
    Homography: [rowX, rowZ, [params[6], params[7], 1]],
    Pose: [[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]],
    LensCoefficients: [params.at(-2), params.at(-1), 0, 0, 0, 0, 0],
    SheetCurve: [0,0,0,0,0,0], CalibratedRegion: grids,
    CalibrationError: report.fit.mean_mm, CalibrationErrorMax: report.fit.max_distance_mm.absolute
  }}
}

function calibrate({images, names, pitch, height, threshold}) {
  if (![pitch, height].every(v => Number.isFinite(v) && v > 0) ||
      !Number.isInteger(threshold) || threshold < 5 || threshold > 255)
    throw Error('请检查尺寸和灰度阈值。')
  const groups = images.map((image, i) => detect(image, threshold, i, names[i]))
  const samples = groups.flat()
  const params = fit(samples, names.length)
  const normal = Math.sqrt(squaredNorm(evaluate(params, samples)) / samples.length)
  if (!(normal <= 5)) throw Error('齿边匹配不稳定，请核对图像、阈值和齿号。')
  checkProjection(params)
  for (const point of samples) point.error = residual(params, point, pitch, height)
  const vertices = groups.map(group => locateVertices(group, params))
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
      const estimates = locateVertices(remaining, trial)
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
  const distances = checks.map(c => c.distance_px).filter(Number.isFinite)
  const vertexValidation = {
    attempts: checks.length, resolved: distances.length, checks,
    mean_px: distances.length ? distances.reduce((sum, d) => sum + d, 0) / distances.length : null,
    max_px: distances.length ? Math.max(...distances) : null
  }
  const {region, grids, columns} = coverage(samples)
  const summarize = points => ({
    points: points.length,
    fit: statistics(points, 'error', names),
    validation: statistics(points, 'held', names)
  })
  const report = {
    pitch_mm: pitch, height_mm: height, threshold, columns, normal_rmse_px: normal,
    ...summarize(samples), sensor_roi: region, vertex_validation: vertexValidation,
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
