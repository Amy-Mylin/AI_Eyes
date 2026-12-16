"""只读一轮固定机位采集：空地拟地面，每段一帧转原样v2和量具对照。"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from calibrate_floor import fit_floor
from check import inspect, reject_nonfinite
from capture import STAGES
from prepare_input import build_input


def read_json(path):
    data = json.loads(path.read_text(encoding='utf-8'),
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f'非法数字 {value}')))
    reject_nonfinite(data)
    return data


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def source(value):
    return isinstance(value, str) and bool(value.strip()) and '待' not in value


def frame_record(manifest, stage_index, stage, folder):
    """按原序取首个身份、时间、文件与计数一致的Z16；零有效像素也是缺测证据。"""
    reasons = []
    intr = manifest['depth']['intrinsics']
    for index, frame in enumerate(stage.get('frames') or []):
        if not isinstance(frame, dict):
            reasons.append(f'第{index}帧元数据不是对象')
            continue
        name = frame.get('file')
        if not isinstance(name, str) or not name or Path(name).name != name:
            reasons.append(f'第{index}帧路径无效')
            continue
        path = folder / f'{stage_index:02d}_{stage["label"]}' / name
        if (type(frame.get('frame_number')) is not int
                or type(frame.get('host_monotonic_ns')) is not int
                or frame['host_monotonic_ns'] <= 0
                or not positive(frame.get('sdk_timestamp_ms'))
                or not source(frame.get('sdk_timestamp_domain'))):
            reasons.append(f'第{index}帧序号或时间依据不完整')
            continue
        try:
            with Image.open(path) as image:
                if image.format != 'PNG' or image.mode not in ('I', 'I;16'):
                    raise ValueError('不是原始单通道Z16 PNG')
                pixels = np.asarray(image)
            if pixels.shape != (intr['height'], intr['width']) or pixels.min() < 0 or pixels.max() > 65535:
                raise ValueError('像素与当轮内参尺寸不符')
            count = int(np.count_nonzero((pixels != 0) & (pixels != 65535)))
            if frame.get('valid_depth_pixels') != count:
                raise ValueError('有效像素计数与原记录不符')
        except (OSError, ValueError, KeyError) as error:
            reasons.append(f'第{index}帧不可用：{error}')
            continue
        return index, frame, path, reasons
    return None, None, None, reasons


def run(manifest_path, floor_roi_path, scope_path, out, *, max_age_s, max_age_source, fixture=False):
    manifest = read_json(manifest_path)
    if manifest.get('schema') != 'spatial-capture.v1' or not source(manifest.get('session_id')):
        raise ValueError('需要capture.py产生的空间采集manifest')
    if not source(manifest.get('boot_id')) or not isinstance(manifest.get('depth'), dict):
        raise ValueError('采集缺boot_id或当前流深度参数')
    if not positive(manifest['depth'].get('scale_m')) or not isinstance(manifest['depth'].get('intrinsics'), dict):
        raise ValueError('采集缺实际深度尺度或内参')
    kind = manifest.get('evidence_type', 'real_recorded_z16')
    if kind not in ('real_recorded_z16', 'synthetic_first_hit_z16') or fixture != (kind == 'synthetic_first_hit_z16'):
        raise ValueError('真实/fixture标记与manifest不一致')
    if not positive(max_age_s) or not source(max_age_source):
        raise ValueError('离线帧龄上限及来源无效')
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / 'inputs'
    inputs.mkdir()
    report = {'schema': 'spatial-capture-review.v1', 'evidence_type': kind,
              'source_manifest': str(manifest_path.resolve()),
              'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'session_id': manifest['session_id'], 'boot_id': manifest['boot_id'],
              'result_jsonl': str(out / 'spatial_results.v2.jsonl'), 'stages': []}

    def save():
        (out / 'stage_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

    stages = manifest.get('stages') if isinstance(manifest.get('stages'), list) else []
    selected = {}
    for label in STAGES:
        matches = [(index, stage) for index, stage in enumerate(stages)
                   if isinstance(stage, dict) and stage.get('label') == label]
        row = {'label': label, 'status': '未知', 'reason': None, 'selected_frame': None,
               'rejected_earlier_frames': [], 'spatial_verdict': None,
               'ruler_edge_clearance_m': None, 'observed_gap_lower_bound_m': None,
               'visible_surface_gap_m': None, 'blocked_z_m': None,
               'unknown_z_m': None, 'first_blocked_z_m': None,
               'surface_gap_minus_ruler_m': None}
        report['stages'].append(row)
        if len(matches) != 1:
            row['reason'] = '阶段缺失或标签重复'
            continue
        stage_index, stage = matches[0]
        ruler = stage.get('ruler_clearance_m')
        if ruler is not None:
            if nonnegative(ruler) and source(stage.get('ruler_source')):
                row['ruler_edge_clearance_m'] = ruler
                row['ruler_source'] = stage['ruler_source']
            else:
                row['ruler_error'] = '量具净宽须为有来源的有限非负米数；本值已拒绝'
        if stage.get('status') != 'captured':
            row['reason'] = f'阶段状态{stage.get("status")}；{stage.get("reason") or stage.get("failure") or "没有有效完成采集"}'
            continue
        frame_index, frame, path, rejects = frame_record(manifest, stage_index, stage, manifest_path.parent)
        row['rejected_earlier_frames'] = rejects
        if frame is None:
            row['reason'] = '本段没有可核的原始Z16帧'
            continue
        row['selected_frame'] = {'index': frame_index, 'frame_number': frame['frame_number'],
                                 'host_monotonic_ns': frame['host_monotonic_ns'],
                                 'sdk_timestamp_ms': frame['sdk_timestamp_ms'],
                                 'sdk_timestamp_domain': frame['sdk_timestamp_domain'],
                                 'depth_path': str(path.resolve()),
                                 'depth_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        selected[label] = (stage, frame, path, row)

    pose = None
    floor_reason = None
    try:
        if '空地' not in selected:
            raise ValueError('空地参考段没有可核Z16')
        if floor_roi_path is None:
            raise ValueError('缺有来源的地面ROI')
        roi = read_json(floor_roi_path)
        if not source(roi.get('source')) or not all(type(roi.get(key)) is int for key in ('x0', 'y0', 'x1', 'y1')):
            raise ValueError('地面ROI边界或来源无效')
        mount = manifest.get('setup', {}).get('camera_mount', {})
        if not positive(mount.get('height_m')) or not source(mount.get('source')):
            raise ValueError('缺有来源的镜头中心实测离地高度')
        pose = fit_floor(selected['空地'][2], manifest['depth']['intrinsics'],
                         manifest['depth']['scale_m'], roi, mount['height_m'])
        pose['source'] += f'；session {manifest["session_id"]}；ROI {roi["source"]}；高度 {mount["source"]}'
        (out / 'floor_pose.json').write_text(json.dumps(pose, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    except (ValueError, KeyError, OSError, TypeError) as error:
        floor_reason = str(error)
    report['floor_calibration'] = {'status': '有效' if pose is not None else '未知', 'reason': floor_reason,
                                   'pose_file': str(out / 'floor_pose.json') if pose is not None else None}
    try:
        if scope_path is None:
            raise ValueError('缺有来源的检查scope')
        scope = read_json(scope_path)
        if not source(scope.get('source')) or not source(scope.get('cell_source')):
            raise ValueError('检查scope及格尺度缺来源')
        body = manifest.get('setup', {}).get('body', {})
        if (not isinstance(body, dict) or not isinstance(body.get('source'), str)
                or not body['source'].strip()):
            raise ValueError('人体记录缺来源')
        if any(body.get(key) is None for key in ('width_m', 'height_m', 'depth_m', 'clearance_m')):
            if not positive(scope.get('measurement_height_m')) or not source(scope.get('measurement_height_source')):
                raise ValueError('体型未齐，且缺有来源的几何检查高度')
    except (ValueError, KeyError, TypeError, OSError) as error:
        scope = None
        report['scope_error'] = str(error)

    lines = []
    last_time = -math.inf
    last_domain = None
    for label, row in zip(STAGES, report['stages']):
        if label not in selected:
            continue
        if floor_reason or scope is None:
            row['reason'] = floor_reason or report.get('scope_error')
            continue
        stage, frame, path, _ = selected[label]
        timestamp = frame['host_monotonic_ns'] / 1e9
        if timestamp <= last_time or last_domain not in (None, frame['sdk_timestamp_domain']):
            row['reason'] = '来源帧时序倒退或时间域改变'
            continue
        last_time, last_domain = timestamp, frame['sdk_timestamp_domain']
        source_id = f'{manifest["session_id"]}:{label}:{frame["frame_number"]}'
        spec = build_input(manifest, label, stage, frame, path, pose, scope,
                           inputs, max_age_s)
        spec.update(evidence_type=kind, source_frame_id=source_id,
                    max_age_source=max_age_source)
        spec['reference_ruler']['clearance_m'] = row['ruler_edge_clearance_m']
        spec['reference_ruler']['source'] = row.get('ruler_source')
        try:
            result = inspect(spec, inputs)
        except (ValueError, KeyError, TypeError, OSError) as error:
            row['reason'] = f'本段空间检查失败：{error}'
            continue
        result['source_frame_id'] = source_id  # 现有空间页的序列选择器读取此来源标识。
        input_file = inputs / f'{STAGES.index(label):02d}_{label}.json'
        input_file.write_text(json.dumps(spec, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        lines.append(json.dumps(result, ensure_ascii=False, allow_nan=False))
        row.update(status='已处理', reason=result['reason'], spatial_verdict=result['verdict'],
                   input_file=str(input_file),
                   observed_gap_lower_bound_m=result['narrowest_observed_width_m'],
                   visible_surface_gap_m=result['measured_edge_clearance_m'],
                   blocked_z_m=result['blocked_z_m'], unknown_z_m=result['unknown_z_m'],
                   first_blocked_z_m=result['blocked_z_m'][0] if result['blocked_z_m'] else None)
        if row['ruler_edge_clearance_m'] is not None and result['measured_edge_clearance_m'] is not None:
            row['surface_gap_minus_ruler_m'] = round(result['measured_edge_clearance_m'] - row['ruler_edge_clearance_m'], 4)
    (out / 'spatial_results.v2.jsonl').write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
    report['v2_count'] = len(lines)
    report['comparison_note'] = '可见表面点间距与量具椅边净宽定义不同；差值仅供查错，不是验收误差。缺一方则为null。'
    save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--floor-roi', type=Path, help='有来源的空地像素ROI JSON')
    parser.add_argument('--scope', type=Path, help='有来源的有限检查范围JSON')
    parser.add_argument('--max-age-s', type=float, required=True)
    parser.add_argument('--max-age-source', required=True)
    parser.add_argument('--fixture', action='store_true', help='仅与显式 synthetic_first_hit_z16 manifest 配套')
    parser.add_argument('--out', type=Path, required=True, help='新目录，不覆盖既有结果')
    args = parser.parse_args()
    result = run(args.manifest, args.floor_roi, args.scope, args.out,
                 max_age_s=args.max_age_s, max_age_source=args.max_age_source,
                 fixture=args.fixture)
    print(f'已处理 {result["v2_count"]} 段；各段状态见 {args.out / "stage_summary.json"}')


if __name__ == '__main__':
    main()
