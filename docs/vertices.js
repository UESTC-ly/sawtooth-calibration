// All fitted lines use undistorted normalized coordinates.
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

function locateVertices(group, params) {
  const k1 = params.at(-2), k2 = params.at(-1)
  const lines = new Map(), ends = new Map()
  const ids = [...new Set(group.map(p => p.edge))]
  for (const id of ids) {
    const edge = group.filter(p => p.edge === id)
    ends.set(id, [edge[0], edge.at(-1)])
    lines.set(id, fitLine(edge.map(({u, v, r}) => {
      const scale = 1 + k1*r + k2*r*r
      return [u * scale, v * scale]
    })))
  }

  function supported(uv, index, sides) {
    return uv && sides.every(edge => {
      const [start, end] = ends.get(edge)
      const endpoint = index === edge ? start : end
      const length = Math.hypot(end.x - start.x, end.y - start.y)
      return Math.hypot(uv[0] - endpoint.x, uv[1] - endpoint.y) <= length / 2
    })
  }

  const direct = new Map()
  const rows = [[], []]
  for (const id of ids) {
    if (!lines.has(id - 1)) continue
    const point = intersectLines(lines.get(id - 1), lines.get(id))
    const uv = sensorPoint(point, k1, k2)
    if (supported(uv, id, [id - 1, id])) {
      rows[id & 1].push(point)
      direct.set(id, uv)
    }
  }
  // Never use an estimated vertex to support another estimate.
  const baselines = rows.map(row => row.length >= 3 ? fitLine(row) : null)
  const vertices = []
  for (let index = ids[0]; index <= ids.at(-1) + 1; index++) {
    const edges = [index - 1, index].filter(edge => lines.has(edge))
    const kind = index & 1 ? 'peak' : 'valley'
    const vertex = {index, kind, edges, method: 'unresolved', sensor_uv: null}
    if (direct.has(index)) {
      vertex.method = 'two_edges'
      vertex.sensor_uv = direct.get(index)
    } else if (edges.length === 1) {
      const point = intersectLines(lines.get(edges[0]), baselines[index & 1])
      const uv = sensorPoint(point, k1, k2)
      if (supported(uv, index, edges)) {
        vertex.method = 'one_edge'
        vertex.sensor_uv = uv
      }
    }
    vertices.push(vertex)
  }
  return vertices
}
