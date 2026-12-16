"""比较原生深度图中同一 z 截面左右两侧的已测连续空隙。"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from check import positive, reject_nonfinite, validate_intrinsics


def _identity(value, name):
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
        raise ValueError(f'{name} 缺失或无效')
    return value


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} 必须是有限数字')
    return float(value)


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'{name} 必须是整数')
    return value


def _longest(states, accepted, first_pixel, resolution, cx, roi, upper):
    best_start = None
    best_count = 0
    best_width = -1.0
    start = None

    def bounds(run_start, run_count):
        first = first_pixel + run_start
        last = first + run_count - 1
        if upper:
            # 两端最多延伸到相邻受阻射线的中心或物理 ROI 边界。
            low = roi[0] if run_start == 0 else (first - 1 - cx) * resolution
            high = roi[1] if run_start + run_count == len(states) else (last + 1 - cx) * resolution
            return max(roi[0], low), min(roi[1], high)
        return (first - cx) * resolution, (last - cx) * resolution

    for index, state in enumerate(list(states) + [None]):
        if state in accepted:
            if start is None:
                start = index
        elif start is not None:
            count = index - start
            low, high = bounds(start, count)
            span = max(0.0, high - low)
            if span > best_width:
                best_start, best_count = start, count
                best_width = span
            start = None
    if best_start is None:
        if upper:
            edges = [roi[0]] + [(first_pixel + i - cx) * resolution
                               for i in range(len(states))] + [roi[1]]
            index = int(np.argmax(np.diff(edges)))
            return {'width_m': edges[index + 1] - edges[index], 'column_count': 0,
                    'pixels': None, 'x_m': [edges[index], edges[index + 1]]}
        return {'width_m': 0.0, 'column_count': 0, 'pixels': None, 'x_m': None}
    start_pixel = first_pixel + best_start
    end_pixel = start_pixel + best_count - 1
    x_start, x_end = bounds(best_start, best_count)
    return {
        'width_m': max(0.0, x_end - x_start),
        'column_count': best_count,
        'pixels': [start_pixel, end_pixel],
        'x_m': [x_start, x_end],
    }


def _side(raw, rows, first_pixel, last_pixel, plane, scale, min_depth, max_depth, cx, resolution, roi):
    states = []
    width = raw.shape[1]
    for pixel in range(first_pixel, last_pixel + 1):
        if pixel < 0 or pixel >= width:
            states.append('unknown')
            continue
        values = raw[rows[0]:rows[1] + 1, pixel]
        valid = ((values > 0) & (values < 65535)
                 & (values * scale >= min_depth) & (values * scale <= max_depth))
        if np.any(valid & (values * scale <= plane)):
            states.append('blocked')
        elif np.all(valid):
            states.append('clear')
        else:
            states.append('unknown')
    count = len(states)
    lower = _longest(states, {'clear'}, first_pixel, resolution, cx, roi, upper=False)
    upper = _longest(states, {'clear', 'unknown'}, first_pixel, resolution, cx, roi, upper=True)
    return {
        'candidate_pixels': [first_pixel, last_pixel],
        'candidate_x_m': list(roi),
        'clear_columns': states.count('clear'),
        'blocked_columns': states.count('blocked'),
        'unknown_columns': states.count('unknown'),
        'unknown_fraction': states.count('unknown') / count,
        'lower_bound': lower,
        'upper_bound': upper,
    }


def inspect_side_space(spec, raw):
    """返回信息性宽度比较；任何输出均不授予移动许可。"""
    if not isinstance(spec, dict) or spec.get('schema') != 'side-space-input.v1':
        raise ValueError('输入格式不匹配')
    reject_nonfinite(spec)
    if not isinstance(raw, np.ndarray) or raw.ndim != 2 or raw.dtype.kind not in 'iu':
        raise ValueError('深度必须为二维整数 Z16 像素')
    if raw.size == 0 or raw.min() < 0 or raw.max() > 65535:
        raise ValueError('深度像素超出 Z16')
    depth = spec['depth']
    intr = spec['intrinsics']
    scope = spec['scope']
    clock = spec['clock']
    if any(not isinstance(item, dict) for item in (depth, intr, scope, clock)):
        raise ValueError('深度、内参、范围和时钟必须为对象')
    source = _identity(depth.get('source'), '深度来源')
    for name, item in (('内参', intr), ('检查范围', scope)):
        if _identity(item.get('source'), f'{name}来源') != source:
            raise ValueError(f'{name}与深度来源不一致')
    for key in ('session', 'epoch', 'frame_id'):
        _identity(depth.get(key), f'深度 {key}')
    validate_intrinsics(intr, raw.shape[1], raw.shape[0])
    scale = positive(depth.get('scale_m'), '深度比例')
    min_depth = positive(depth.get('min_depth_m', 0.3), '最小有效量程')
    max_depth = positive(depth.get('max_depth_m'), '最大有效量程')
    if max_depth > 65534 * scale:
        raise ValueError('最大有效量程超过 Z16 可表示范围')
    domain = _identity(depth.get('clock_domain'), '深度时钟域')
    if _identity(clock.get('domain'), '评价时钟域') != domain:
        raise ValueError('深度与评价时钟域不一致')
    if domain != 'offline_replay' or clock.get('explicit') is not True:
        raise ValueError('当前仅支持显式 offline_replay 时钟')
    observed = _finite(clock.get('observed_at_s'), '观察时间')
    evaluated = _finite(clock.get('evaluation_at_s'), '评价时间')
    valid_until = _finite(clock.get('valid_until_s'), '有效截止')
    if not observed <= evaluated or not observed < valid_until:
        raise ValueError('观察、评价和截止时间不一致')
    plane = positive(scope.get('plane_z_m'), '截面距离')
    if not min_depth <= plane < max_depth:
        raise ValueError('截面必须在有效量程内')
    row_start = _integer(scope.get('row_start'), '首行')
    row_end = _integer(scope.get('row_end'), '末行')
    if not 0 <= row_start <= row_end < raw.shape[0]:
        raise ValueError('垂直像素带超出深度图')
    inner = _finite(scope.get('inner_lateral_m'), '内侧边界')
    outer = positive(scope.get('outer_lateral_m'), '外侧边界')
    if not 0 <= inner < outer:
        raise ValueError('左右边界必须对称且外侧大于内侧')
    resolution = plane / float(intr['fx'])
    cx = float(intr['cx'])

    def pixel_range(x_min, x_max):
        first = math.ceil(cx + x_min / resolution)
        last = math.floor(cx + x_max / resolution)
        if first > last or last - first + 1 > 100000:
            raise ValueError('截面范围没有可比较的像素列或过宽')
        return first, last

    left = pixel_range(-outer, -inner)
    right = pixel_range(inner, outer)
    result = {
        'schema': 'side-space-result.v1',
        'source': source,
        'session': depth['session'],
        'epoch': depth['epoch'],
        'frame_id': depth['frame_id'],
        'clock_domain': domain,
        'observed_at_s': observed,
        'evaluation_at_s': evaluated,
        'valid_until_s': valid_until,
        'coordinate_frame': 'native_depth_camera',
        'scope': {
            'plane_z_m': plane, 'row_start': row_start, 'row_end': row_end,
            'inner_lateral_m': inner, 'outer_lateral_m': outer,
            'source': scope['source'],
        },
        'movement_permission': False,
        'ground_checked': False,
        'body_checked': False,
        'description': '仅描述眼前固定截面的深度射线；地面和身体通行空间未核。',
        'direction': None,
    }
    if evaluated >= valid_until:
        result.update(status='expired', comparison='左右暂无法比较', reason='深度帧已过期',
                      left=None, right=None)
        return result

    result['left'] = _side(raw, (row_start, row_end), *left, plane, scale,
                           min_depth, max_depth, cx, resolution, (-outer, -inner))
    result['right'] = _side(raw, (row_start, row_end), *right, plane, scale,
                            min_depth, max_depth, cx, resolution, (inner, outer))
    l = result['left']
    r = result['right']
    # 两侧边界分别量化到像素中心，至少再留一列裕度。
    margin = resolution
    if l['lower_bound']['width_m'] > r['upper_bound']['width_m'] + margin:
        result.update(status='compared', direction='left', comparison='左侧已测连续空隙更宽', reason='strict_bounds')
    elif r['lower_bound']['width_m'] > l['upper_bound']['width_m'] + margin:
        result.update(status='compared', direction='right', comparison='右侧已测连续空隙更宽', reason='strict_bounds')
    else:
        reason = '比较范围有缺测' if l['unknown_columns'] or r['unknown_columns'] else '两侧宽度接近或相等'
        result.update(status='inconclusive', comparison='左右暂无法比较', reason=reason)
    return result


def read_depth_png(path):
    with Image.open(path) as image:
        if image.format != 'PNG' or image.mode not in ('I', 'I;16', 'I;16B', 'I;16L', 'I;16N'):
            raise ValueError('需要原始单通道 Z16 PNG')
        pixels = np.asarray(image)
    if pixels.dtype.kind not in 'iu' or pixels.size == 0 or pixels.min() < 0 or pixels.max() > 65535:
        raise ValueError('深度像素超出 Z16')
    return pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path, help='side-space-input.v1 JSON')
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding='utf-8'))
    png = spec['depth']['png']
    if not isinstance(png, str) or not png.strip():
        raise ValueError('缺少深度 PNG 路径')
    raw = read_depth_png(args.spec.parent / png)
    print(json.dumps(inspect_side_space(spec, raw), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
