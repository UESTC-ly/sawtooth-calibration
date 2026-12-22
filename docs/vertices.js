// Direct intersections use raw pixels. Only display estimates use the fitted lens.
function fitLine(points) {
  if (points.length < 2) return null
  const mx = points.reduce((sum, p) => sum + p[0], 0) / points.length
  const my = points.reduce((sum, p) => sum + p[1], 0) / points.length
  let xx = 0, xy = 0
  for (const [x, y] of points) {
    xx += (x - mx) ** 2
    xy += (x - mx) * (y - my)
  }
  if (xx < 1e-8) return null
  return [xy / xx, my - mx * xy / xx]
}

function intersectLines(first, second) {
  if (!first || !second) return null
  const [a, b] = first, [c, d] = second
  if (Math.abs(a - c) < 0.1 * Math.hypot(1, a) * Math.hypot(1, c)) return null
  const x = (d - b) / (a - c)
  return [x, a*x + b]
}

function sensorPoint(point, k1, k2) {
  if (!point) return null
  const scale = r => 1 + k1 * r**2 + k2 * r**4
  const radius = Math.hypot(...point)
  let low = 0, high = Math.hypot(1.28, 0.416)
  if (high * scale(high) < radius) return null
  for (let step = 0; step < 48; step++) {
    const mid = (low + high) / 2
    if (mid * scale(mid) < radius) low = mid
    else high = mid
  }
  const x = point[0] * 1000 / scale(high) + 1280
  const y = point[1] * 1000 / scale(high) + 416
  return x >= 0 && x < 2560 && y >= 0 && y < 832 ? [x, y] : null
}

function projectedVertex(index, frame, params) {
  const [h0, h1, h2, h3, h4, h5, h6, h7] = params
  const dx = frame ? params[8 + 2 * (frame - 1)] : 0
  const dz = frame ? params[9 + 2 * (frame - 1)] : 0
  const targetX = index + dx, targetZ = (index & 1) + dz
  const a = h0 - targetX * h6, b = h1 - targetX * h7
  const c = h3 - targetZ * h6, d = h4 - targetZ * h7
  const e = targetX - h2, f = targetZ - h5
  const determinant = a * d - b * c
  if (Math.abs(determinant) < 1e-12) return null
  const u = (e * d - b * f) / determinant
  const v = (a * f - e * c) / determinant
  return sensorPoint([u, v], params.at(-2), params.at(-1))
}

function measuredVertices(group) {
  const edges = new Map()
  for (const point of group) {
    if (!edges.has(point.edge)) edges.set(point.edge, [])
    edges.get(point.edge).push(point)
  }
  const direct = new Map()
  for (const [index, right] of edges) {
    const left = edges.get(index - 1)
    if (!left || Math.min(left.length, right.length) < 16) continue
    const windows = [left.slice(-Math.min(64, Math.floor(left.length / 2))),
                     right.slice(0, Math.min(64, Math.floor(right.length / 2)))]
    const fits = windows.map(points => fitLine(points.map(p => [p.x, p.y])))
    const uv = intersectLines(...fits)
    if (!uv || uv[0] < 0 || uv[0] >= 2560 || uv[1] < 0 || uv[1] >= 832) continue
    if (uv[0] < left.at(-1).x || uv[0] > right[0].x) continue
    const weights = []
    for (const [side, points] of windows.entries()) {
      const [slope, intercept] = fits[side]
      const start = points[0], end = points.at(-1)
      const endpoint = side === 0 ? end : start
      const distance = Math.hypot(uv[0] - endpoint.x, uv[1] - endpoint.y)
      const length = Math.hypot(end.x - start.x, end.y - start.y)
      const sum2 = points.reduce((sum, p) => sum + (p.y - slope*p.x - intercept)**2, 0)
      const scatter = Math.sqrt(sum2 / points.length) / Math.hypot(1, slope)
      if (distance > length / 2 || scatter > 1) break
      const mean = points.reduce((sum, p) => sum + p.x, 0) / points.length
      const spread = points.reduce((sum, p) => sum + (p.x - mean)**2, 0)
      const leverage = 1 / points.length + (uv[0] - mean)**2 / spread
      weights.push(0.5 / leverage)
    }
    if (weights.length === 2) direct.set(index, {uv, weights, windows})
  }
  return direct
}

function jointConstraints(samples, frameCount) {
  const rows = samples.slice()
  const positions = new Map(samples.map((point, i) => [point, i]))
  const weights = new Array(samples.length).fill(1)
  for (let frame = 0; frame < frameCount; frame++) {
    const group = samples.filter(point => point.frame === frame)
    for (const {uv, windows, weights: sideWeights} of measuredVertices(group).values()) {
      const u = (uv[0] - 1280) / 1000, v = (uv[1] - 416) / 1000
      // The two incident normals constrain both coordinates at the same pixel.
      for (const [side, points] of windows.entries()) {
        const weight = sideWeights[side]
        for (const point of points) weights[positions.get(point)] -= weight / points.length
        const {m, c} = points[0]
        rows.push({frame, m, c, u, v, r: u*u + v*v})
        weights.push(weight)
      }
    }
  }
  return {rows, weights}
}

function locateVertices(group, params) {
  const k1 = params.at(-2), k2 = params.at(-1)
  const lines = new Map(), ends = new Map(), lineScatter = new Map()
  const ids = [...new Set(group.map(p => p.edge))]
  for (const id of ids) {
    const edge = group.filter(p => p.edge === id)
    ends.set(id, [edge[0], edge.at(-1)])
    const corrected = edge.map(({u, v, r}) => {
      const scale = 1 + k1*r + k2*r*r
      return [u * scale, v * scale]
    })
    const fitted = fitLine(corrected)
    lines.set(id, fitted)
    if (!fitted) {
      lineScatter.set(id, Infinity)
      continue
    }
    const [slope, intercept] = fitted
    const scatter = Math.sqrt(corrected.reduce((sum, [u, v]) =>
      sum + (v - slope*u - intercept)**2, 0) / corrected.length) /
      Math.hypot(1, slope) * 1000
    lineScatter.set(id, scatter)
  }

  function supported(uv, index, sides) {
    return uv && sides.every(edge => {
      const [start, end] = ends.get(edge)
      const endpoint = index === edge ? start : end
      const length = Math.hypot(end.x - start.x, end.y - start.y)
      if (Math.hypot(uv[0] - endpoint.x, uv[1] - endpoint.y) > length / 2) return false
      const u = (uv[0] - 1280) / 1000, v = (uv[1] - 416) / 1000
      const r = u*u + v*v, scale = 1 + k1*r + k2*r*r
      const fitted = lines.get(edge)
      if (!fitted) return false
      const [slope, intercept] = fitted
      const distance = Math.abs(v*scale - slope*u*scale - intercept) /
        Math.hypot(1, slope) * 1000
      return distance <= Math.max(2, 3 * lineScatter.get(edge))
    })
  }

  const direct = measuredVertices(group)
  const vertices = []
  for (let index = ids[0]; index <= ids.at(-1) + 1; index++) {
    const edges = [index - 1, index].filter(edge => lines.has(edge))
    const kind = index & 1 ? 'peak' : 'valley'
    const vertex = {index, kind, edges, method: 'unresolved', sensor_uv: null}
    if (direct.has(index)) {
      const {uv, weights, windows} = direct.get(index)
      vertex.method = 'two_edges'
      vertex.sensor_uv = uv
      vertex.side_weights = weights
      vertex.window_sizes = windows.map(points => points.length)
    } else if (edges.length === 1) {
      const uv = projectedVertex(index, group[0].frame, params)
      if (supported(uv, index, edges)) {
        vertex.method = 'one_edge'
        vertex.sensor_uv = uv
        vertex.estimate = 'calibration_model_projection'
      }
    }
    vertices.push(vertex)
  }
  return vertices
}
