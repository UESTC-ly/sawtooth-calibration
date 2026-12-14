// Symmetric triangle edges in half-pitches (X) and tooth heights (Z).
// Each sample supplies one normal constraint, not two known world coordinates.
function splitEdges(points, edges) {
  const first = points[0], last = points.at(-1)
  const dx = last.x - first.x, dy = last.y - first.y
  let peak = 0, split = 0
  for (let i = 1; i < points.length - 1; i++) {
    const distance = Math.abs(dx * (points[i].y - first.y) - dy * (points[i].x - first.x))
    if (distance > peak) {
      peak = distance
      split = i
    }
  }
  if (peak > 7 * Math.hypot(dx, dy) && split > 5 && split < points.length - 6) {
    splitEdges(points.slice(0, split + 1), edges)
    splitEdges(points.slice(split), edges)
  } else if (dx >= 28 && Math.abs(dy) >= 35) {
    edges.push({points, rising: dy < 0, start: first.x, end: last.x})
  }
}

function detect(pixels, threshold, frame, name) {
  const edges = []
  let run = []
  for (let x = 0; x < 2560; x++) {
    let peak = 0, row = 0
    for (let y = 0; y < 832; y++) {
      const intensity = pixels[y * 2560 + x]
      if (intensity > peak) {
        row = y
        peak = intensity
      }
    }
    if (peak < threshold) continue
    let sum = 0, moment = 0
    for (let d = -5; d <= 5; d++) {
      const j = 2560 * Math.min(831, Math.max(0, row + d)) + x
      const weight = Math.max(0, pixels[j] - threshold + 5)
      sum += weight
      moment += d * weight
    }
    const y = row + moment / sum
    const prev = run.at(-1)
    if (prev && (x - prev.x > 4 || Math.abs(y - prev.y) > 10)) {
      if (run.length >= 28) splitEdges(run, edges)
      run = []
    }
    run.push({x, y})
  }
  if (run.length >= 28) splitEdges(run, edges)
  const rising = edges.filter(edge => edge.rising).length
  if (Math.min(rising, edges.length - rising) < 3)
    throw Error(name + ' 需要至少三条上升边和三条下降边，请检查灰度阈值。')

  let origin
  edges[0].id = 0
  for (let i = 1; i < edges.length; i++) {
    const prev = edges[i - 1], current = edges[i]
    current.id = prev.id + (prev.rising === current.rising ? 2 : 1)
    if (current.rising && !prev.rising && current.start - prev.end < 8)
      origin ??= current.id
  }
  if (origin === undefined) throw Error(name + ' 缺少可定位的齿谷。')
  const samples = []
  for (const {points, start, end, id} of edges) {
    const edge = id - origin
    const m = 1 - 2 * (edge & 1)
    for (const {x, y} of points) {
      if (x < start + 6 || x > end - 6) continue
      const u = (x - 1280) / 1000, v = (y - 416) / 1000
      samples.push({frame, edge, x, y, u, v, m, r: u*u + v*v, c: (edge & 1) - m*edge})
    }
  }
  return samples
}

// Householder QR on column-major storage. Both the columns and RHS are scratch space.
function leastSquares(columns, rhs) {
  const n = columns.length
  const solution = new Float64Array(n)
  for (let j = 0; j < n; j++) {
    const column = columns[j]
    let length2 = 0
    for (let i = j; i < rhs.length; i++) length2 += column[i] ** 2
    const diagonal = (column[j] >= 0 ? -1 : 1) * Math.sqrt(length2)
    if (!(Math.abs(diagonal) > 1e-10)) throw Error('齿边约束不足，请检查图像和齿号。')
    column[j] -= diagonal
    const factor = -1 / (diagonal * column[j])
    for (let k = j + 1; k <= n; k++) {
      const target = k === n ? rhs : columns[k]
      let dot = 0
      for (let i = j; i < rhs.length; i++) dot += target[i] * column[i]
      dot *= factor
      for (let i = j; i < rhs.length; i++) target[i] -= dot * column[i]
    }
    column[j] = diagonal
  }
  for (let j = n - 1; j >= 0; j--) {
    let value = rhs[j]
    for (let k = j + 1; k < n; k++) value -= columns[k][j] * solution[k]
    solution[j] = value / columns[j][j]
  }
  return solution
}

// First eight entries specify H with H33 = 1. Later frames each add a
// translation in board units. The final two entries are radial coefficients.
function initialParameters(samples, frameCount) {
  const ref = samples.filter(p => p.frame === 0)
  const rows = ref.map(({u, v, m, c}) => [-m*u, -m*v, -m, u, v, 1, -c*u, -c*v])
  const columns = Array.from({length: 8}, (_, j) => Float64Array.from(rows, row => row[j]))
  const params = new Float64Array(8 + 2 * frameCount)
  params.set(leastSquares(columns, Float64Array.from(ref, p => p.c)))
  return params
}

function evaluate(params, samples) {
  const errors = new Float64Array(samples.length)
  const k1 = params.at(-2), k2 = params.at(-1)
  for (let i = 0; i < samples.length; i++) {
    const {frame, u, v, r, m, c} = samples[i]
    const shift = 6 + 2 * frame
    const intercept = frame ? c + params[shift + 1] - m * params[shift] : c
    const l = params[3] - m * params[0] - intercept * params[6]
    const n = params[4] - m * params[1] - intercept * params[7]
    const t = params[5] - m * params[2] - intercept
    const scale = 1 + k1*r + k2*r*r
    const radial = 2*k1 + 4*k2*r
    const gu = l*(scale + u*u*radial) + n*u*v*radial
    const gv = n*(scale + v*v*radial) + l*u*v*radial
    errors[i] = 1000 * (l*u*scale + n*v*scale + t) / Math.sqrt(gu*gu + gv*gv)
  }
  return errors
}

function squaredNorm(values, weights) {
  let sum = 0
  for (let i = 0; i < values.length; i++) {
    const value = weights ? values[i] * weights[i] : values[i]
    sum += value * value
  }
  return sum
}

function fit(points, frameCount) {
  let params = initialParameters(points, frameCount)
  const {rows: samples, weights: baseWeights} = jointConstraints(points, frameCount)
  for (let iteration = 0; iteration < 35; iteration++) {
    const errors = evaluate(params, samples)
    const cutoff = iteration < 4 ? 5 : 1
    const weights = errors.map((e, i) => {
      const robust = Math.min(1, cutoff / Math.max(Math.abs(e), 1e-9))
      return Math.sqrt(baseWeights[i] * robust)
    })
    const jacobian = []
    for (let j = 0; j < params.length; j++) {
      const shifted = params.slice()
      shifted[j] += 1e-6
      const column = evaluate(shifted, samples)
      for (let i = 0; i < samples.length; i++)
        column[i] = (column[i] - errors[i]) * weights[i] / 1e-6
      jacobian.push(column)
    }
    const update = leastSquares(jacobian, errors.map((e, i) => -e * weights[i]))
    if (squaredNorm(update) < 1e-16) break
    const previous = squaredNorm(errors, weights)
    let improved = false
    for (let fraction = 1; fraction >= 1/16; fraction /= 2) {
      const trial = params.map((p, j) => p + fraction * update[j])
      if (squaredNorm(evaluate(trial, samples), weights) < previous) {
        params = trial
        improved = true
        break
      }
    }
    if (!improved) break
  }
  return params
}

function checkProjection(params) {
  for (let i = 0; i <= 200; i++) {
    const r = (1.28**2 + 0.416**2) * i / 200
    const k1 = params.at(-2), k2 = params.at(-1)
    const bound = 1.28 * Math.abs(params[6]) + 0.416 * Math.abs(params[7])
    if (1 + 3*k1*r + 5*k2*r*r <= 0 || bound * (1 + k1*r + k2*r*r) >= 1)
      throw Error('视野内出现投影奇点或折返风险，请核对齿边识别。')
  }
}

function vertexOffset(params, point, pitch, height) {
  const {frame, edge, u, v, r} = point
  const scale = 1 + params.at(-2)*r + params.at(-1)*r*r
  const denominator = (params[6]*u + params[7]*v)*scale + 1
  const x = ((params[0]*u + params[1]*v)*scale + params[2]) / denominator
  const z = ((params[3]*u + params[4]*v)*scale + params[5]) / denominator
  const half = pitch / 2
  const dx = (x - edge - (frame ? params[6 + 2*frame] : 0)) * half
  const dz = (z - (edge & 1) - (frame ? params[7 + 2*frame] : 0)) * height
  return [dx, dz]
}

function residual(params, point, pitch, height) {
  const [dx, dz] = vertexOffset(params, point, pitch, height)
  const half = pitch / 2, m = point.m
  const fraction = (dx*half + dz*m*height) / (half*half + height*height)
  const t = Math.min(1, Math.max(0, fraction))
  return [dx - t*half, dz - t*m*height]
}
