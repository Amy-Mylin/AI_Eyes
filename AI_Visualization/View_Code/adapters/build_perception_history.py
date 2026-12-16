"""从保存的同源感知记录生成只读历史帧检查页。"""

from __future__ import annotations

from html import escape
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[3]
    evidence = root / 'Moxing/perception_lab/results/perception_v1_transport'
    feed = root / 'Moxing/perception_lab/results/object_feed_video_v1/observations.jsonl'
    display = json.loads((evidence / 'display_v1_payloads.json').read_text(encoding='utf-8'))
    info = json.loads((evidence / 'display_v1_verification.json').read_text(encoding='utf-8'))
    samples = [json.loads(line) for line in feed.read_text(encoding='utf-8').splitlines() if line]
    selected = next(item for item in samples if item['source_frame'] == info['source_frame']
                    and abs(item['source_pts_s'] - info['source_pts_s']) < 0.001)
    frame = display['frame']
    if frame['frameId'] != info['frame_id'] or len(selected['candidates']) != len(display['perception']['data']['objects']):
        raise ValueError('原始候选与展示同帧记录不匹配')
    paths = []
    total = 0
    details = []
    for candidate in selected['candidates']:
        total += sum(len(ring) for ring in candidate['contours'])
        for ring in candidate['contours']:
            points = ' '.join(f'{x},{y}' for x, y in ring)
            paths.append(f'<polyline points="{points}" fill="none" stroke="#ffb141" stroke-width="3"/>')
        details.append(
            f"<li>#{candidate['track_id']} {escape(candidate['name'])}；"
            f"类别状态 {escape(candidate['class_status'])}；追踪 {escape(candidate['confirmation'])}；"
            f"关联 {escape(candidate['association'])}；轮廓点 {sum(len(r) for r in candidate['contours'])}</li>"
        )
    if total != info['original_contour_points']:
        raise ValueError('原轮廓点数与校验记录不符')
    image = 'data:image/jpeg;base64,' + frame['dataBase64']
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>真实感知历史帧检查 · 引入微光</title>
<style>body{{font:18px/1.55 system-ui;background:#15201c;color:#edf4ee;margin:0}}
main{{max-width:1200px;margin:auto;padding:20px}}h1{{font-size:30px;margin:0}}
.badge{{display:inline-block;background:#ffdc87;color:#342700;padding:6px 12px;border-radius:6px}}
.view{{position:relative;width:100%;aspect-ratio:{frame['width']}/{frame['height']};margin:16px 0}}
.view img,.view svg{{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}}
.facts{{background:#26382f;padding:16px;border-radius:8px;overflow-wrap:anywhere}}
li{{margin:6px 0}}</style><main>
<h1>真实感知历史帧检查</h1><p><span class="badge">记录回看 · 非实时 · 不续期</span></p>
<p>同源原片 RGB 与模型候选，原始轮廓全点描边显示；只作已存模型结果检查，不是距离或通行判断。</p>
<div class="view"><img alt="N06V02 保存的源帧" src="{image}">
<svg viewBox="0 0 {frame['width']} {frame['height']}" aria-label="原始像素轮廓">{''.join(paths)}</svg></div>
<div class="facts"><p>源帧 {info['source_frame']}；PTS {info['source_pts_s']} 秒；尺寸
{frame['width']}×{frame['height']}；原始轮廓 {total} 点；来源模式：历史回看。</p>
<ul>{''.join(details)}</ul>
<p>原片 SHA-256：{info['source_sha256']}<br>
感知观察 SHA-256：{info['observations_sha256']}</p>
<p>同一轮深度、人体、定位、路线、提示与播放：未提供。</p></div></main></html>'''
    output = root / 'AI_Visualization/方案讨论/验证样本/感知真实帧205历史检查.html'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding='utf-8')
    print(output, total)


if __name__ == '__main__':
    main()
