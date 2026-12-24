"""Extract straight portions of a sawtooth laser stripe from a mono sensor frame."""
import base64
import html
import io
import json
import sys
import webbrowser
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from PIL import ImageDraw, ImageFont
import joint_calibration as joint
from calibration_region import coverage, region_summary, segment_residuals, vertex_offsets
from vertices import locate, visible_peak

import numpy as np
from PIL import Image


def read_frame(path):
    if isinstance(path, io.BytesIO):
        path.seek(0)
    else:
        path = Path(path)
    if Path(path.name).suffix.lower() == '.dat':
        raw = path.getbuffer() if isinstance(path, io.BytesIO) else path.read_bytes()
        image = np.frombuffer(raw, np.uint8)
        if image.size != 2560*832:
            raise ValueError(f'{path.name} 需要 2560 × 832 单帧 8 位 DAT')
        return image.reshape(832, 2560)
    source_file = io.BytesIO(path.getbuffer()) if isinstance(path, io.BytesIO) else path
    with Image.open(source_file) as source:
        if source.size != (2560, 832) or source.mode.startswith('I'):
            raise ValueError(f'{path.name} 需要 2560 × 832 的 8 位图像')
        return np.asarray(source.convert('L'))


def split_edges(x, y):
    # Split at corners using perpendicular deviation from the chord.
    dx, dy = x[-1]-x[0], y[-1]-y[0]
    deviation = abs(dx*(y-y[0])-dy*(x-x[0]))/np.hypot(dx, dy)
    index = deviation.argmax()
    if deviation[index] > 7 and 5 < index < len(x)-6:
        yield from split_edges(x[:index+1], y[:index+1])
        yield from split_edges(x[index:], y[index:])
    elif dx >= 28 and abs(dy) >= 35:
        yield x, y


def merge_fragments(edges):
    """Join interrupted samples only when neighboring fragments remain collinear."""
    merged = []
    for x, y in edges:
        if merged:
            previous_x, previous_y = merged[-1]
            gap = x[0] - previous_x[-1] - 1
            if 0 <= gap <= 256:
                first_slope, first_intercept = np.polyfit(previous_x, previous_y, 1)
                second_slope, _ = np.polyfit(x, y, 1)
                predicted = first_slope * x[0] + first_intercept
                if (np.sign(first_slope) == np.sign(second_slope)
                        and abs(first_slope - second_slope) <= 0.08
                        and abs(predicted - y[0]) <= max(5, 0.02 * gap)):
                    merged[-1] = (np.concatenate((previous_x, x)),
                                  np.concatenate((previous_y, y)))
                    continue
        merged.append((x, y))
    return merged


def detect(image, threshold=24):
    x = np.flatnonzero(image.max(axis=0) >= threshold)
    y = image[:, x].argmax(axis=0)
    offsets = np.arange(-5, 6)[:, None]
    strip = image[(y+offsets).clip(0, 831), x].astype(float)
    weights = np.maximum(strip - (threshold-5), 0)
    center = y + (offsets*weights).sum(0)/weights.sum(0)
    breaks = np.flatnonzero((np.diff(x) > 4) | (abs(np.diff(center)) > 10)) + 1
    edges = []
    for idx in np.split(np.arange(len(x)), breaks):
        if len(idx) >= 28:
            edges.extend(split_edges(x[idx], center[idx]))
    return merge_fragments(edges)

def extract_samples(paths, threshold, peak_maps=None):
    groups = []
    for frame, path in enumerate(paths):
        image = read_frame(path)
        edges = detect(image, threshold)
        # A change in slope advances one edge. Equal slopes span a missing side.
        if len(edges) < 2:
            raise ValueError(f'{path.name} 至少需要两条可见斜边，请检查图像和灰度阈值')
        slopes = np.array([y[-1] < y[0] for x, y in edges])
        # Anchor the tooth numbering to the first observed edge. Its parity
        # identifies a rising or falling side, so a visible valley is optional.
        ids = np.r_[0 if slopes[0] else 1,
                    np.cumsum(np.where(slopes[1:] == slopes[:-1], 2, 1))]
        ids[1:] += ids[0]
        if peak_maps is not None:
            peak_maps.append({edge: visible_peak(image, edge, x, y)
                              for edge, (x, y) in zip(ids, edges)})
        for edge, (x, y) in zip(ids, edges):
            margin = max(6, int(np.ceil(0.1 * (x[-1] - x[0] + 1))))
            keep = (x >= x[0]+margin) & (x <= x[-1]-margin)
            groups.extend((frame, edge, u, v) for u, v in zip(x[keep], y[keep]))
    return np.asarray(groups)

def statistics(samples, errors, names):
    result = joint.segment_errors(samples, errors, names)
    distances = np.linalg.norm(errors, axis=1)
    result['mean_mm'] = float(np.mean(distances))
    result['p95_mm'] = float(np.percentile(distances, 95))
    return result


def check_projection(params, samples):
    pixel = joint.evaluate(params, samples)
    if not np.all(np.isfinite(pixel)) or joint.rms(pixel) > 5:
        raise ValueError('齿边匹配不稳定，请核对亮线方向、图像阈值和齿号')
    # Reject a fold or projection pole anywhere inside the sensor.
    if not joint.valid_projection(params):
        raise ValueError('视野内出现投影奇点或折返风险，请核对齿边识别。')
    return joint.rms(pixel)


def vertex_statistics(vertices, samples, params, pitch, height, names):
    direct = [(frame, v) for frame, group in enumerate(vertices)
              for v in group if v['method'] == 'two_edges']
    points = np.asarray([[frame, v['index'], *v['sensor_uv']] for frame, v in direct])

    def summarize(rows, errors):
        if not len(rows):
            return None
        stats = statistics(rows, errors, names)
        for key in ('max_distance_mm', 'max_abs_x_mm', 'max_abs_z_mm'):
            stats[key]['index'] = stats[key].pop('edge')
        return stats

    result = dict(count=len(direct), validated=0, fit=None, validation=None)
    if not direct:
        return result
    errors = vertex_offsets(params, points, pitch, height)
    result['fit'] = summarize(points, errors)
    held = np.full_like(errors, np.nan)
    for index in np.unique(points[:, 1]):
        # Remove both source edges across all frames before computing any constraints.
        remaining = samples[~np.isin(samples[:, 1], [index-1, index])]
        if len(np.unique(remaining[:, 0])) < len(names):
            continue
        try:
            trial = joint.fit(remaining)
            check_projection(trial, remaining)
        except (ValueError, np.linalg.LinAlgError):
            continue
        select = points[:, 1] == index
        held[select] = vertex_offsets(trial, points[select], pitch, height)
    valid = np.isfinite(held).all(axis=1)
    for i, (_, vertex) in enumerate(direct):
        vertex['fit_xz_mm'] = errors[i].tolist()
        vertex['held_xz_mm'] = held[i].tolist() if valid[i] else None
    result['validated'] = int(valid.sum())
    result['validation'] = summarize(points[valid], held[valid])
    return result


def calibrate(paths, pitch, height, threshold=24):
    if not paths or len(set(paths)) != len(paths):
        raise ValueError('请选择图像，避免重复添加同一帧')
    if not all(np.isfinite(v) and v > 0 for v in (pitch, height)) or not 5 <= threshold <= 255:
        raise ValueError('齿距和齿高必须是正数，灰度阈值应在 5 至 255 之间')
    names = [path.name for path in paths]
    peak_maps = []
    samples = extract_samples(paths, threshold, peak_maps)
    params = joint.fit(samples)
    normal = check_projection(params, samples)
    residual = segment_residuals(params, samples, pitch, height)
    held = np.empty_like(residual)
    vertices = [locate(samples[samples[:,0] == i], params, peaks)
                for i, peaks in enumerate(peak_maps)]
    references = [{v['index']: v['sensor_uv'] for v in frame if v['method'] == 'two_edges'}
                  for frame in vertices]
    checks = []
    edges = np.unique(samples[:, 1]).astype(int)
    for edge in edges:
        select = samples[:, 1] == edge
        trial = joint.fit(samples[~select])
        held[select] = segment_residuals(trial, samples[select], pitch, height)
        for i, reference in enumerate(references):
            targets = {edge, edge+1}.intersection(reference)
            if not targets:
                continue
            remaining = samples[(samples[:,0] == i) & ~select]
            estimated = {v['index']: v['sensor_uv'] for v in locate(remaining, trial, peak_maps[i])
                         if v['method'] == 'one_edge'}
            for index in sorted(targets):
                distance = None
                if index in estimated:
                    distance = float(np.linalg.norm(np.subtract(estimated[index], reference[index])))
                checks.append(dict(frame=names[i], hidden_edge=int(edge), index=int(index), distance_px=distance))
    distances = [item['distance_px'] for item in checks if item['distance_px'] is not None]
    validation = dict(attempts=len(checks), resolved=len(distances), checks=checks,
                      mean_px=float(np.mean(distances)) if distances else None,
                      max_px=max(distances, default=None))
    peak_checks = [item for item in checks if item['index'] % 2]
    offsets = [item['distance_px'] for item in peak_checks if item['distance_px'] is not None]
    validation['peaks'] = dict(attempts=len(peak_checks), resolved=len(offsets),
                               mean_px=float(np.mean(offsets)) if offsets else None,
                               max_px=max(offsets, default=None))
    result = joint.model(params, pitch, height, samples)
    fit = statistics(samples, residual, names)
    result['data'].update(CalibrationError=fit['mean_mm'],
                          CalibrationErrorMax=fit['max_distance_mm']['absolute'])
    region, _ = coverage(samples)
    report = dict(pitch_mm=pitch, height_mm=height, threshold=threshold, points=len(samples),
                  columns=[int(samples[:,2].min()), int(samples[:,2].max())],
                  normal_rmse_px=normal, fit=fit, vertex_validation=validation,
                  vertex_errors=vertex_statistics(vertices, samples, params, pitch, height, names),
                  coverage=region_summary(samples, params),
                  validation=statistics(samples, held, names), sensor_roi=region, frames=[])
    for frame, name in enumerate(names):
        use = samples[:,0] == frame
        report['frames'].append(dict(name=name, points=int(use.sum()),
            vertices=vertices[frame],
            fit=statistics(samples[use], residual[use], names),
            validation=statistics(samples[use], held[use], names)))
    json.dumps([result, report], allow_nan=False)
    return result, report, samples


def preview(path, group, worst, vertices=()):
    image = read_frame(path)
    ys = group[:, 3].tolist() + [v['sensor_uv'][1] for v in vertices if v['sensor_uv']]
    top = max(0, int(min(ys))-95)
    bottom = min(832, int(max(ys))+96)
    panel = Image.fromarray(image[top:bottom]).convert('RGB')
    pen = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=32)
    for i in np.unique(group[:,1]):
        segment = group[group[:,1] == i]
        color = '#2ce2ce' if i%2 == 0 else '#73b8ff'
        for _, _, x, y in segment:
            pen.line((x, y-top-2, x, y-top+2), fill=color)
        middle = segment[len(segment)//2]
        pen.text((middle[2], middle[3]-top-38), str(int(i)), fill=color, font=font, anchor='mm')
    for vertex in vertices:
        if not vertex['sensor_uv']:
            continue
        x, y = vertex['sensor_uv']
        y -= top
        if vertex['method'] == 'two_edges':
            pen.ellipse((x-9, y-9, x+9, y+9), fill='#ffdf46')
        elif vertex.get('estimate') == 'visible_peak':
            pen.line([(x-10, y+10), (x, y-10), (x+10, y+10), (x-10, y+10)],
                     fill='#95f96c', width=3)
        else:
            edge = vertex['edges'][0]
            segment = group[group[:,1] == edge]
            u, v = segment[0 if vertex['index'] == edge else -1, 2:]
            steps = max(1, int(np.hypot(x-u, y+top-v) / 5))
            dash = np.linspace((u, v-top), (x, y), steps+1)
            for a, b in zip(dash[::2], dash[1::2]):
                pen.line((*a, *b), fill='#ff80db', width=4)
            pen.rectangle((x-9, y-9, x+9, y+9), outline='#ff80db', width=4)
    u, v = worst['sensor_uv']
    pen.ellipse((u-16, v-top-16, u+16, v-top+16), outline='#ff914d', width=5)
    return panel


def report_html(report, previews):
    def row(label, stats):
        worst = stats['max_distance_mm']
        x, y = worst['sensor_uv']
        feature = f"尖点 {worst['index']}" if 'index' in worst else f"边 {worst['edge']}"
        return (f'<tr><th>{html.escape(label)}</th><td>{stats["rmse_mm"]:.3f}</td>'
                f'<td>{stats["p95_mm"]:.3f}</td><td><b>{worst["absolute"]:.3f}</b></td>'
                f'<td>{stats["max_abs_x_mm"]["absolute"]:.3f}</td>'
                f'<td>{stats["max_abs_z_mm"]["absolute"]:.3f}</td>'
                f'<td>{html.escape(worst["frame"])} · {feature} · ({x:.2f}, {y:.2f})</td></tr>')

    rows = row('轮廓拟合', report['fit']) + row('整边留出', report['validation'])
    vertices = report['vertex_errors']
    joint_summary = '未找到合格双边交点，本次仅使用轮廓点。'
    if vertices['fit']:
        joint_summary = (f"{vertices['count']} 个双边交点参与联合标定，"
                         f"两侧整边留出验证 {vertices['validated']} / {vertices['count']}。")
        rows += row('尖点拟合', vertices['fit'])
    if vertices['validation']:
        rows += row('尖点两侧留出', vertices['validation'])
    charts = []
    for frame, panel in zip(report['frames'], previews):
        rows += row(frame['name'], frame['fit'])
        stream = io.BytesIO()
        panel.save(stream, 'PNG')
        encoded = base64.b64encode(stream.getvalue()).decode('ascii')
        methods = [v['method'] for v in frame['vertices']]
        peaks = [v for v in frame['vertices'] if v.get('estimate') == 'visible_peak']
        legend = (f'黄点 · 双边交点 {methods.count("two_edges")}　绿△ · 可见峰端 {len(peaks)}　'
                  f'粉框 · 估算谷底 {methods.count("one_edge")-len(peaks)}　未定位 {methods.count("unresolved")}')
        details = '　'.join(f"边 {v['edges'][0]}  {v['model_distance_px']:.2f} px" for v in peaks)
        charts.append(f'<figure><figcaption>{html.escape(frame["name"])}　{frame["points"]} 点　{legend}</figcaption>'
                      f'<img alt="齿边及最大误差位置" src="data:image/png;base64,{encoded}">'
                      + (f'<p>峰端与模型预测的距离　{details}</p>' if peaks else '') + '</figure>')
    left, right = report['columns']
    check = report['vertex_validation']
    summary = f"单边定位验证成功 {check['resolved']} / {check['attempts']} 次。"
    if check['resolved']:
        summary += f"相对双边交点的平均偏差 {check['mean_px']:.2f} px，最大偏差 {check['max_px']:.2f} px。"
    peaks = check['peaks']
    summary += f"其中峰端定位成功 {peaks['resolved']} / {peaks['attempts']} 次。"
    if peaks['resolved']:
        summary += f"峰端平均偏差 {peaks['mean_px']:.2f} px，最大偏差 {peaks['max_px']:.2f} px。"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>锯齿标定误差报告</title>
<style>body{{font:16px/1.65 "Microsoft YaHei",sans-serif;max-width:1150px;margin:4% auto;padding:0 3%;color:#162f40}}
h1{{border-top:5px solid #087d80;padding-top:18px}}table{{border-collapse:collapse;width:100%}}
th,td{{text-align:right;padding:10px;border-bottom:1px solid #d4dee6;font-variant-numeric:tabular-nums}}
th:first-child{{text-align:left}}thead,b{{color:#087d80}}figure{{margin:16px 0;break-inside:avoid}}
img{{width:100%;margin-top:6px}}p{{color:#405567}}@media print{{body{{font-size:11px}}}}</style>
<h1>锯齿标定误差报告</h1>
<p>对称三角齿　齿距 {report['pitch_mm']:g} mm　齿高 {report['height_mm']:g} mm　
阈值 {report['threshold']}　{report['points']} 个采样点　X 列跨度 {left} 至 {right}</p>
<h2>轮廓与尖点误差（mm）</h2>
<p>{joint_summary}</p>
<table><thead><tr><th>数据</th><th>RMSE</th><th>P95</th><th>最大距离</th><th>最大 |ΔX|</th>
<th>最大 |ΔZ|</th><th>最大距离所在帧、编号和像素坐标</th></tr></thead><tbody>{rows}</tbody></table>
<p>尖点误差为双边交点到理论峰谷的 XZ 距离。尖点留出时，各帧同时移除该编号尖点两侧的整条边及其关联交点，再重新标定。逐帧行统计轮廓误差。</p>
<p>将实测点投影至激光平面，计算到对应有限齿边最近点的距离。ΔX 和 ΔZ 为该距离的分量。
整边留出时，各帧同时移除同一编号的齿边，重新标定后预测移除的数据。两项结果都仅覆盖本次采样。
绝对测量精度需用独立已知尺寸验证。</p>
<h2>齿边识别与最大残差</h2>
<p>{summary} 逐边移除已识别的样本，保留边号重新标定，比较估算位置与原双边交点。真实缺线区域的精度需独立验证。</p>
<p>黄点由相邻斜边求交并参与拟合。绿三角标出单边亮线的可见峰端，粉框和虚线标出模型估算的谷底。两者仅供核对。峰端与模型预测的距离反映两者的一致性，亮线提前中断时可能偏离真实尖点。</p>
<p>蓝绿线标出参与拟合的两类斜边，数字为边号，橙圈标出每帧拟合残差最大的位置。
第一帧的 0 号上升边起点为坐标原点，X 向右，Z 指向齿峰。假设拍摄时相机和激光器固定，标定板仅平移。
两端无采样区域属于外推。</p>{''.join(charts)}</html>"""


class LocalApp(BaseHTTPRequestHandler):
    def reply(self, status, data, mime='application/json'):
        self.send_response(status)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != '/':
            self.send_error(404)
            return
        self.reply(200, Path(__file__).with_name('calibration.html').read_bytes(), 'text/html')

    def do_POST(self):
        if self.path != '/calibrate' or self.headers.get('Origin') != self.server.url:
            self.send_error(403)
            return
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 100*1024**2:
                raise ValueError('本次导入总大小请控制在 100 MB 以内')
            content_type = self.headers.get('Content-Type', '')
            message = BytesParser(policy=default).parsebytes(
                f'Content-Type: {content_type}\r\n\r\n'.encode() + self.rfile.read(size))
            fields = {}
            images = []
            for part in message.iter_parts():
                key = part.get_param('name', header='content-disposition')
                if key == 'frames':
                    image = io.BytesIO(part.get_payload(decode=True))
                    image.name = Path(part.get_filename()).name
                    images.append(image)
                elif key in ('pitch', 'height', 'threshold'):
                    fields[key] = part.get_content().strip()
            if len({image.name for image in images}) != len(images):
                raise ValueError('请给每张图设置不同文件名')
            result, report, samples = calibrate(images, float(fields['pitch']),
                                                float(fields['height']), int(fields['threshold']))
            panels = [preview(image, samples[samples[:,0] == i], frame['fit']['max_distance_mm'],
                              frame['vertices'])
                      for i, (image, frame) in enumerate(zip(images, report['frames']))]
            data = {'model': result, 'report': report, 'html': report_html(report, panels)}
            self.reply(200, json.dumps(data, allow_nan=False, ensure_ascii=False).encode())
        except (KeyError, ValueError, OSError, TypeError, np.linalg.LinAlgError) as error:
            self.reply(400, json.dumps({'error': str(error)}).encode())


if __name__ == '__main__':
    with HTTPServer(('127.0.0.1', 0), LocalApp) as server:
        server.url = f'http://127.0.0.1:{server.server_port}'
        print(server.url, flush=True)
        if '--no-browser' not in sys.argv:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
