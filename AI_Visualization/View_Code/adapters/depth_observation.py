"""从已有的 D435i Z16 记录生成空间观察结果，坐标和测量始终属于深度相机。"""

import argparse
import base64
import hashlib
import io
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image


TILE_PX = 40
IMAGE_SIZE = (640, 480)  # 当前双路采集记录的 D435i 配置
TEMPLATE = Path(__file__).resolve().parents[1] / 'depth-observation.html'


def measure(region, scale, plane):
    """分母包含未知像素；距离只描述有效返回的表面。"""
    values = region[(region != 0) & (region != 65535)].astype(np.float64) * scale
    stats = {'total': int(region.size), 'valid': int(values.size),
             'near': int(np.count_nonzero(values <= plane)), 'median_m': None,
             'p10_m': None, 'p90_m': None}
    if values.size:
        p10, median, p90 = np.percentile(values, [10, 50, 90])
        stats.update(p10_m=round(float(p10), 4), median_m=round(float(median), 4),
                     p90_m=round(float(p90), 4))
    return stats


def image_url(image, fmt):
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return 'data:image/' + fmt.lower() + ';base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def read_record(label, directory, index, plane):
    metadata = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
    scale = float(metadata['summary']['scale_m'])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('记录缺少有效的深度单位')
    if Path(metadata['summary']['folder']).name != directory.name:
        raise ValueError('采集目录与记录身份不符')
    pairs = [pair for pair in metadata['pairs'] if pair['index'] == index]
    if len(pairs) != 1:
        raise ValueError('没有唯一对应的采样帧')
    depth_file = directory / f'depth-{index:03d}.png'
    rgb_file = directory / f'pair-{index:03d}.jpg'
    with Image.open(depth_file) as img:
        if img.format != 'PNG' or img.size != IMAGE_SIZE or img.mode not in ('I', 'I;16'):
            raise ValueError('需要原采集的 640×480 单通道 16 位深度 PNG')
        raw = np.asarray(img)
        if raw.min() < 0 or raw.max() > 65535:
            raise ValueError('深度超出 Z16 范围')
        depth = raw.astype(np.uint16)
    with Image.open(rgb_file) as pair:
        if pair.size != (1280, 480):
            raise ValueError('采集对照图尺寸与原记录不符')
        # 采集器左半幅在上下各补60像素；仅使用真实彩色内容。
        rgb = pair.crop((0, 60, 640, 420)).convert('RGB')
    valid = (depth != 0) & (depth != 65535)
    near = valid & (depth.astype(np.float64) * scale <= plane)
    display = np.full((*depth.shape, 3), [74, 76, 81], dtype=np.uint8)
    display[valid] = [77, 147, 163]
    display[near] = [222, 157, 80]
    center = measure(depth[220:261, 300:341], scale, plane)
    logged = pairs[0]['center_m']
    if (logged is None) != (center['median_m'] is None) or (
        logged is not None and abs(center['median_m'] - logged) > 0.0001
    ):
        raise ValueError('中心区域与原帧记录不一致')
    cells = [measure(depth[y:y+TILE_PX, x:x+TILE_PX], scale, plane)
             for y in range(0, depth.shape[0], TILE_PX)
             for x in range(0, depth.shape[1], TILE_PX)]
    return {'label': label, 'run': directory.name, 'index': index, 'scale_m': scale,
            'arrival_gap_ms': pairs[0]['arrival_gap_ms'], 'recorded_center_m': logged,
            'source_sha256': {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                              for f in (depth_file, rgb_file, directory/'result.json')},
            'center': center, 'whole': measure(depth, scale, plane), 'cells': cells,
            'rgb': image_url(rgb, 'JPEG'), 'mask': image_url(Image.fromarray(display), 'PNG')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', nargs=2, action='append', required=True,
                        metavar=('场景', '记录目录'))
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--plane-m', type=float, required=True, help='用于比较表面深度的观察平面')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.plane_m) or args.plane_m <= 0:
        parser.error('观察平面必须是有效正数，单位米')
    records = [read_record(name, Path(path), args.index, args.plane_m) for name, path in args.record]
    pack = {'schema': 'depth-observation.v1', 'evidence': 'recorded', 'width': IMAGE_SIZE[0],
            'height': IMAGE_SIZE[1], 'tile_px': TILE_PX, 'plane_m': args.plane_m,
            'passability': None, 'records': records}
    serialized = json.dumps(pack, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    template = TEMPLATE.read_text(encoding='utf-8')
    # 大屏遵守已有的脚本来源策略，独立证据页则内嵌同一份脚本以便离线打开。
    script_tag = '<script type="module" src="./src/depth-observation.js"></script>'
    if template.count(script_tag) != 1:
        raise ValueError('展示模板的脚本入口缺失')
    script = (TEMPLATE.parent / 'src' / 'depth-observation.js').read_text(encoding='utf-8')
    template = template.replace(script_tag, '<script>' + script + '</script>')
    markers = list(re.finditer(r'<script id="sample" type="application/json">\s*null\s*</script>', template))
    if len(markers) != 1:
        raise ValueError('展示模板的记录入口缺失')
    marker = markers[0]
    embedded = '<script id="sample" type="application/json">' + serialized.replace('<', '\\u003c') + '</script>'
    args.out.mkdir(parents=True, exist_ok=True)
    targets = [args.out/'深度观察.json', args.out/'查看结果.html']
    if any(f.exists() for f in targets):
        parser.error('输出已存在，请选择新目录')
    targets[0].write_text(serialized, encoding='utf-8')
    targets[1].write_text(template[:marker.start()] + embedded + template[marker.end():], encoding='utf-8')
    for record in records:
        print(record['label'], record['run'], record['index'], record['center'], record['whole'])


if __name__ == '__main__':
    main()
