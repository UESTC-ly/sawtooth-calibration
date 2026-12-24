const el = id => document.getElementById(id)
const files = []
const urls = []
let panels = []
let revision = 0
let busy = false
let demo = false

function demoImage() {
  const pixels = new Uint8Array(2560 * 832)
  for (let x = 96; x <= 2464; x++) {
    const phase = ((x - 96) % 296) / 148
    const y = 283 + 266 * Math.abs(phase - 1) + 0.45 * Math.sin(x / 24)
    for (let i = Math.round(y) - 5; i <= Math.round(y) + 5; i++)
      pixels[i * 2560 + x] = Math.round(225 * Math.exp(-((y - i) ** 2) / 3))
  }
  return pixels
}

function canvas(width, height) {
  const panel = document.createElement('canvas')
  panel.width = width
  panel.height = height
  return panel
}

function placeholder() {
  const panel = canvas(1600, 520)
  const ctx = panel.getContext('2d')
  ctx.strokeStyle = '#203849'
  ctx.lineWidth = 1
  ctx.beginPath()
  for (let x = 0; x < 1600; x += 50) {
    ctx.moveTo(x, 0)
    ctx.lineTo(x, 520)
  }
  for (let y = 10; y < 520; y += 50) {
    ctx.moveTo(0, y)
    ctx.lineTo(1600, y)
  }
  ctx.stroke()
  ctx.strokeStyle = '#4dddc7'
  ctx.lineWidth = 4
  ctx.lineJoin = 'round'
  ctx.beginPath()
  for (let x = 100; x <= 1500; x += 100) ctx.lineTo(x, x % 200 ? 390 : 130)
  ctx.stroke()
  ctx.fillStyle = '#a4bdcd'
  ctx.font = '24px sans-serif'
  ctx.fillText('对称三角齿示意', 50, 65)
  return panel
}

async function read(file) {
  if (/\.dat$/i.test(file.name)) {
    if (file.size !== 2560 * 832) throw Error(file.name + ' 应为单帧无头 8 位 DAT。')
    return new Uint8Array(await file.arrayBuffer())
  }
  if (!/\.(png|bmp|jpe?g)$/i.test(file.name)) throw Error('请选择 DAT、PNG、BMP 或 JPEG。')
  if (/\.png$/i.test(file.name)) {
    const header = new Uint8Array(await file.slice(0, 25).arrayBuffer())
    if (header[24] !== 8) throw Error(file.name + ' 需要 8 位 PNG。')
  }
  const bitmap = await createImageBitmap(file, {colorSpaceConversion: 'none'})
  try {
    if (bitmap.width !== 2560 || bitmap.height !== 832)
      throw Error(file.name + ' 尺寸应为 2560 × 832。')
    const ctx = canvas(2560, 832).getContext('2d')
    ctx.drawImage(bitmap, 0, 0)
    const rgba = ctx.getImageData(0, 0, 2560, 832).data
    const pixels = new Uint8Array(2560 * 832)
    for (let i = 0; i < pixels.length; i++) {
      const j = i * 4
      pixels[i] = Math.round(.299*rgba[j] + .587*rgba[j+1] + .114*rgba[j+2])
    }
    return pixels
  } finally {
    bitmap.close()
  }
}

function draw(bytes, points, frame) {
  const ys = points?.map(p => p.y)
  const visible = frame?.vertices.filter(v => v.sensor_uv)
  if (visible) ys.push(...visible.map(v => v.sensor_uv[1]))
  const top = ys ? Math.max(0, Math.floor(Math.min(...ys)) - 95) : 0
  const bottom = ys ? Math.min(832, Math.floor(Math.max(...ys)) + 96) : 832
  const panel = canvas(2560, bottom - top)
  const ctx = panel.getContext('2d')
  const image = ctx.createImageData(2560, bottom - top)
  for (let j = 0; j < image.data.length; j += 4) {
    image.data[j] = image.data[j+1] = image.data[j+2] = bytes[top * 2560 + j/4]
    image.data[j+3] = 255
  }
  ctx.putImageData(image, 0, 0)
  if (!points) return panel
  ctx.font = 'bold 32px sans-serif'
  ctx.textAlign = 'center'
  for (const id of new Set(points.map(p => p.edge))) {
    const segment = points.filter(p => p.edge === id)
    ctx.fillStyle = id % 2 ? '#73b8ff' : '#2ce2ce'
    for (const {x,y} of segment) ctx.fillRect(x, y - top - 2, 1, 5)
    const middle = segment[Math.floor(segment.length / 2)]
    ctx.fillText(String(id), middle.x, Math.max(34, middle.y - top - 32))
  }
  for (const vertex of visible) {
    const [x, y] = vertex.sensor_uv
    if (vertex.method === 'two_edges') {
      ctx.fillStyle = '#ffdf46'
      ctx.beginPath()
      ctx.arc(x, y - top, 9, 0, 2*Math.PI)
      ctx.fill()
    } else if (vertex.estimate === 'visible_peak') {
      ctx.strokeStyle = '#95f96c'
      ctx.lineWidth = 3
      ctx.beginPath()
      ctx.moveTo(x - 10, y - top + 10)
      ctx.lineTo(x, y - top - 10)
      ctx.lineTo(x + 10, y - top + 10)
      ctx.closePath()
      ctx.stroke()
    } else {
      const edge = vertex.edges[0]
      const segment = points.filter(p => p.edge === edge)
      const end = vertex.index === edge ? segment[0] : segment.at(-1)
      ctx.strokeStyle = '#ff80db'
      ctx.lineWidth = 4
      ctx.setLineDash([5, 5])
      ctx.beginPath()
      ctx.moveTo(end.x, end.y - top)
      ctx.lineTo(x, y - top)
      ctx.stroke()
      ctx.setLineDash([])
      ctx.strokeRect(x - 9, y - top - 9, 18, 18)
    }
  }
  const worst = frame.fit.max_distance_mm.sensor_uv
  ctx.strokeStyle = '#ff914d'
  ctx.lineWidth = 5
  ctx.beginPath()
  ctx.arc(worst[0], worst[1] - top, 16, 0, 2*Math.PI)
  ctx.stroke()
  return panel
}

function status(message, error = false) {
  el('status').className = error ? 'error' : ''
  el('status').textContent = message
}

async function preview() {
  const version = ++revision
  const index = el('frame').selectedIndex
  const screen = el('screen')
  if (!files.length) return screen.replaceChildren(placeholder())
  if (panels.length) {
    el('vertices').textContent = panels[index].dataset.legend
    return screen.replaceChildren(panels[index])
  }
  try {
    const bytes = await read(files[index])
    if (version === revision) screen.replaceChildren(draw(bytes))
  } catch (error) {
    if (version !== revision) return
    screen.replaceChildren(placeholder())
    status(error.message, true)
  }
}

function clearResult() {
  panels = []
  urls.forEach(url => URL.revokeObjectURL(url))
  urls.length = 0
  el('results').hidden = true
  el('guide').hidden = false
  el('title').textContent = '激光轮廓'
  el('axis').textContent = '传感器列号　0 – 2559'
  el('start').disabled = !files.length || busy
  status(demo ? '当前为合成示例。导入实拍图会替换示例。' : '')
  preview()
}

function refresh() {
  el('frame').replaceChildren()
  el('list').replaceChildren()
  files.forEach((file, i) => {
    el('frame').add(new Option(file.name, i))
    const row = document.createElement('div')
    const label = document.createElement('span')
    const remove = document.createElement('button')
    row.className = 'item'
    label.textContent = file.name
    remove.type = 'button'
    remove.textContent = '×'
    remove.setAttribute('aria-label', '移除 ' + file.name)
    remove.onclick = () => {
      files.splice(i, 1)
      demo = false
      refresh()
    }
    row.append(label, remove)
    el('list').append(row)
  })
  el('frame').hidden = !files.length
  el('demo').hidden = !!files.length
  clearResult()
}

function add(items) {
  if (busy || !items.length) return
  const batch = demo ? [...items] : [...files, ...items]
  if (new Set(batch.map(f => f.name)).size !== batch.length)
    return status('请给每帧设置不同文件名，避免重复导入。', true)
  if (batch.length > 16 || batch.reduce((size, f) => size + f.size, 0) > 100 * 1024**2)
    return status('每次最多 16 帧，文件总大小上限 100 MB。', true)
  demo = false
  files.splice(0, files.length, ...batch)
  refresh()
}

function escapeText(value) {
  const node = document.createElement('span')
  node.textContent = value
  return node.innerHTML
}

function legend(frame) {
  const count = method => frame.vertices.filter(v => v.method === method).length
  const peaks = frame.vertices.filter(v => v.estimate === 'visible_peak').length
  return '黄点 · 双边交点 ' + count('two_edges') + '　绿△ · 可见峰端 ' + peaks +
    '　粉框 · 估算谷底 ' + (count('one_edge') - peaks) + '　未定位 ' + count('unresolved')
}

function vertexSummary(check) {
  const count = '单边定位验证成功 ' + check.resolved + ' / ' + check.attempts + ' 次。'
  if (!check.resolved) return count
  let summary = count + '相对双边交点的平均偏差 ' + check.mean_px.toFixed(2) +
    ' px，最大偏差 ' + check.max_px.toFixed(2) + ' px。'
  const peaks = check.peaks
  summary += '其中峰端定位成功 ' + peaks.resolved + ' / ' + peaks.attempts + ' 次。'
  if (peaks.resolved) summary += '峰端平均偏差 ' + peaks.mean_px.toFixed(2) +
    ' px，最大偏差 ' + peaks.max_px.toFixed(2) + ' px。'
  return summary
}

function jointSummary(vertices) {
  if (!vertices.count) return '未找到合格双边交点，本次仅使用轮廓点。'
  const summary = vertices.count + ' 个双边交点参与联合标定，尖点拟合 RMSE ' +
    vertices.fit.rmse_mm.toFixed(3) + ' mm。两侧整边留出验证 ' +
    vertices.validated + ' / ' + vertices.count + '。'
  if (!vertices.validation) return summary + '留出后约束不足。'
  return summary + '尖点最大留出偏差 ' + vertices.validation.max_distance_mm.absolute.toFixed(3) + ' mm。'
}

function coverageText(coverage) {
  const [left, right] = coverage.measured_column_span
  const outside = []
  if (coverage.extrapolated.left_columns)
    outside.push('左侧 ' + (left) + ' 列')
  if (coverage.extrapolated.right_columns)
    outside.push('右侧 ' + (2559 - right) + ' 列')
  return '实测列范围 ' + left + '–' + right + '。' +
    (outside.length ? '外推区域为' + outside.join('、') + '。' : 'X 方向已覆盖全宽。') +
    '数学映射范围为 0–2559 列，通过模型检查不代表外推区域已验证。'
}

function reportHtml(report) {
  function row(label, stats) {
    const worst = stats.max_distance_mm
    const values = [stats.rmse_mm, stats.p95_mm, worst.absolute,
                    stats.max_abs_x_mm.absolute, stats.max_abs_z_mm.absolute]
    const position = worst.sensor_uv.map(n => n.toFixed(2)).join(', ')
    const feature = worst.index === undefined ? '边 ' + worst.edge : '尖点 ' + worst.index
    return '<tr><th>' + escapeText(label) + '</th>' +
      values.map(n => '<td>' + n.toFixed(3) + '</td>').join('') +
      '<td>' + escapeText(worst.frame) + ' · ' + feature + ' · (' + position + ')</td></tr>'
  }
  const vertices = report.vertex_errors
  let rows = row('轮廓拟合', report.fit) + row('整边留出', report.validation)
  if (vertices.fit) rows += row('尖点拟合', vertices.fit)
  if (vertices.validation) rows += row('尖点两侧留出', vertices.validation)
  let charts = ''
  report.frames.forEach((frame, i) => {
    rows += row(frame.name + ' 拟合', frame.fit) + row(frame.name + ' 留出', frame.validation)
    const details = frame.vertices.filter(v => v.estimate === 'visible_peak')
      .map(v => '边 ' + v.edges[0] + '  ' + v.model_distance_px.toFixed(2) + ' px').join('　')
    charts += '<figure>' + escapeText(frame.name) + '　' + frame.points + ' 点　' + legend(frame) +
      '<img alt="齿边及最大残差" src="' + panels[i].toDataURL() + '">' +
      (details ? '<p>峰端与模型预测的距离　' + details + '</p>' : '') + '</figure>'
  })
  return `<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>锯齿标定误差报告</title>
<style>body{font:16px/1.65 sans-serif;max-width:1150px;margin:4% auto;padding:0 3%;color:#162f40}
h1{border-top:5px solid #087d80;padding-top:18px}table{border-collapse:collapse;width:100%}
th,td{text-align:right;padding:9px;border-bottom:1px solid #d4dee6;font-variant-numeric:tabular-nums}
th:first-child{text-align:left}thead{color:#087d80}figure{margin:16px 0;break-inside:avoid}
img{width:100%;margin-top:6px}p{color:#405567}@media print{body{font-size:11px}}</style>
<h1>锯齿标定误差报告${demo ? '（合成示例）' : ''}</h1>
<p>对称三角齿　齿距 ${report.pitch_mm} mm　齿高 ${report.height_mm} mm　阈值 ${report.threshold}
　${report.points} 个采样点　X 列跨度 ${report.columns.join(' 至 ')}</p>
<h2>轮廓与尖点误差（mm）</h2>
<p>${jointSummary(vertices)}</p>
<p>${coverageText(report.coverage)}</p>
<table><thead><tr><th>数据</th><th>RMSE</th><th>P95</th><th>最大距离</th><th>最大 |ΔX|</th>
<th>最大 |ΔZ|</th><th>最大距离所在帧、编号和像素坐标</th></tr></thead><tbody>${rows}</tbody></table>
<p>尖点误差为双边交点到理论峰谷的 XZ 距离。尖点留出时，各帧同时移除该编号尖点两侧的整条边及其关联交点，再重新标定。逐帧行统计轮廓误差。</p>
<p>将实测点投影至激光平面，计算到对应有限齿边最近点的距离。ΔX 和 ΔZ 为该距离的分量。
整边留出时，各帧同时移除同一编号的齿边，重新标定后预测移除的数据。绝对测量精度需用独立已知尺寸验证。</p>
<h2>齿边识别与最大残差</h2>
<p>${vertexSummary(report.vertex_validation)} 逐边移除已识别的样本，保留边号重新标定，比较估算位置与原双边交点。真实缺线区域的精度需独立验证。</p>
<p>黄点由相邻斜边求交并参与拟合。绿三角标出单边亮线的可见峰端，粉框和虚线标出模型估算的谷底。两者仅供核对。峰端与模型预测的距离反映两者的一致性，亮线提前中断时可能偏离真实尖点。</p>
<p>蓝绿线标出两类斜边，数字为边号，橙圈标出每帧拟合残差最大的位置。
第一帧 0 号上升边起点为原点，X 向右，Z 指向齿峰。相机和激光器固定，标定板只平移。
两端无采样区域属于外推。</p>${charts}</html>`
}

function download(label, name, content) {
  const link = document.createElement('a')
  const html = typeof content === 'string'
  const blob = new Blob([html ? content : JSON.stringify(content, null, 2)],
                        {type: html ? 'text/html' : 'application/json'})
  link.href = URL.createObjectURL(blob)
  urls.push(link.href)
  link.download = name
  link.textContent = label
  if (name === 'Calibration.json') link.className = 'primary'
  el('downloads').append(link)
}

function display({model, report, lines}, images) {
  panels = report.frames.map((frame, i) => {
    const panel = draw(images[i], lines[i], frame)
    panel.dataset.legend = legend(frame)
    return panel
  })
  preview()
  const max = report.fit.max_distance_mm
  el('title').textContent = '齿边识别结果'
  el('check').textContent = jointSummary(report.vertex_errors)
  el('coverage').textContent = coverageText(report.coverage)
  el('axis').textContent = '采样列跨度　' + report.columns.join(' – ')
  status((demo ? '合成示例　·　' : '') + files.length + ' 帧标定完成　·　' + report.points + ' 个采样点')
  el('metrics').replaceChildren()
  for (const [label, value] of [['轮廓拟合 RMSE', report.fit.rmse_mm], ['轮廓最大残差', max.absolute],
                               ['整边最大留出误差', report.validation.max_distance_mm.absolute]]) {
    const card = document.createElement('div')
    const number = document.createElement('strong')
    number.textContent = value.toFixed(3) + ' mm'
    card.append(label, number)
    el('metrics').append(card)
  }
  el('position').textContent = '最大拟合残差位于 ' + max.frame + '，边号 ' + max.edge +
    '，像素位置 (' + max.sensor_uv.map(v => v.toFixed(2)).join(', ') + ')。'
  el('downloads').replaceChildren()
  download('标定文件', 'Calibration.json', model)
  download('误差报告', 'report.html', reportHtml(report))
  download('误差数据', 'errors.json', report)
  el('guide').hidden = true
  el('results').hidden = false
}

async function run() {
  if (busy || !files.length) return
  busy = true
  clearResult()
  for (const control of el('form').elements) control.disabled = true
  status('正在提取激光轮廓并拟合齿边…')
  let worker
  try {
    const images = await Promise.all(files.map(read))
    worker = new Worker('calibrate.js')
    const data = await new Promise((resolve, reject) => {
      worker.onerror = () => reject(Error('计算模块加载失败，请通过网站访问或启动本地静态服务。'))
      worker.onmessage = ({data}) => {
        if (data.progress) status(data.progress)
        else if (data.error) reject(Error(data.error))
        else resolve(data)
      }
      worker.postMessage({images, names: files.map(f => f.name), pitch: el('pitch').valueAsNumber,
                          height: el('height').valueAsNumber, threshold: el('threshold').valueAsNumber})
    })
    display(data, images)
  } catch (error) {
    status(error.message, true)
  } finally {
    worker?.terminate()
    busy = false
    for (const control of el('form').elements) control.disabled = false
  }
}

el('frame').onchange = preview
el('pick').onclick = () => el('files').click()
el('files').onchange = event => {
  add(event.target.files)
  event.target.value = ''
}
el('demo').onclick = () => {
  el('form').reset()
  files.push(new File([demoImage()], '合成示例.dat'))
  demo = true
  refresh()
  run()
}
document.ondragover = event => event.preventDefault()
document.ondrop = event => {
  event.preventDefault()
  add(event.dataTransfer.files)
}
for (const id of ['pitch', 'height', 'threshold']) el(id).oninput = clearResult
el('form').onsubmit = event => {
  event.preventDefault()
  run()
}
refresh()
