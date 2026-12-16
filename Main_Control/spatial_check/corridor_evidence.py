"""将单帧原生深度压缩为空间覆盖摘要；候选姿态不产生通行许可。"""

from __future__ import annotations

from pathlib import Path
import math
import tempfile
import time

import numpy as np
from PIL import Image

if __package__:
    from .check import inspect
else:
    from check import inspect


_MAX_AGE_S = 0.5  # 沿用现有空间检查的开发帧龄；不是正式验收门限。
_EMPTY_BODY = {
    'source': '待实测',
    'width_m': None, 'height_m': None, 'depth_m': None, 'clearance_m': None,
    'width_source': '待实测', 'height_source': '待实测',
    'depth_source': '待实测', 'clearance_source': '待商定',
}


def _unknown(source_ref, profile_id, reason, scope=None):
    return {
        'sourceRef': source_ref, 'profileId': profile_id,
        'scope': scope, 'analysisHeightM': None,
        'observedCells': None, 'totalCells': None,
        'completeHeightCells': None, 'floorCells': None,
        'missingFloorCells': None, 'missingHeightCells': None,
        'blockedCells': None, 'measuredEdgeSeparationM': None,
        'centerLine': None, 'grid': None, 'bodyParametersStatus': 'pending',
        'status': 'unknown', 'movementPermission': False, 'reason': reason,
    }


def _scope_summary(scope):
    return [scope[k] for k in ('left_m', 'right_m', 'near_m', 'far_m')]


def _seconds(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} 必须为有限数字')
    return float(value)


def _make_spec(depth_file, scale, intrinsics, source_ref, profile, frame_context):
    if not isinstance(profile, dict) or not isinstance(profile.get('id'), str) or not profile['id'].strip():
        raise ValueError('候选 profile 缺少 id')
    if not isinstance(frame_context, dict):
        raise ValueError('缺少当前帧时钟来源')
    mode = frame_context.get('evaluation_mode')
    if mode not in ('live', 'offline_replay'):
        raise ValueError('帧模式必须为 live 或 offline_replay')
    observed_ns = _seconds(frame_context.get('observed_ns'), '采集单调时间')
    if observed_ns < 0:
        raise ValueError('采集单调时间无效')
    boot_id, session_id = frame_context.get('boot_id'), frame_context.get('session_id')
    if not all(isinstance(v, str) and v.strip() for v in (boot_id, session_id)):
        raise ValueError('缺少采集 boot/session 身份')
    if mode == 'live':
        # 实时调用只取本机当前单调时间，不能由旧记录注入评估时间。
        evaluation_s = time.monotonic_ns() / 1e9
        age_origin = 'host_monotonic'
    else:
        evaluation_s = _seconds(frame_context.get('evaluation_ns'), '离线评估时间') / 1e9
        age_origin = 'offline_injected'
    spec = {
        'schema': 'spatial-check-input.v1',
        'depth': {'png': str(depth_file), 'scale_m': scale, 'source': source_ref},
        'intrinsics': intrinsics,
        'camera_to_world': profile['camera_to_world'],
        'scope': profile['scope'],
        'body': dict(_EMPTY_BODY),
        'boot_id': boot_id, 'session_id': session_id,
        'evaluation_mode': mode, 'age_origin': age_origin,
        'frame_monotonic_s': observed_ns / 1e9,
        'evaluation_monotonic_s': evaluation_s,
        'max_age_s': _MAX_AGE_S,
        'max_age_source': '沿用空间检查开发帧龄0.5秒；非正式验收门限',
    }
    if mode == 'live':
        spec['evaluation_boot_id'] = boot_id
        spec['evaluation_session_id'] = session_id
    return spec


def _summarize(result, source_ref, profile_id):
    floor = np.asarray(result['floor_returns_per_third'])
    rays = np.asarray(result['ray_counts'])
    grid = np.asarray(result['grid'])
    if floor.ndim != 3 or rays.ndim != 4 or grid.shape != floor.shape[:2] or rays.shape[1:3] != grid.shape:
        raise ValueError('空间检查网格形状不一致')
    total = int(grid.size)
    floor_cells = int(np.all(floor >= 1, axis=2).sum())
    height_cells = int(np.all(rays >= 1, axis=(0, 3)).sum())
    edge = result['measured_edge_clearance_m']
    if edge is not None:
        edge = _seconds(edge, '双侧表面点间距')
    segments = result['segments']
    issues = result['corridor_issues']
    if len(segments) != grid.shape[0] or result['body_parameters_status'] != 'pending':
        raise ValueError('中心列或人体状态与候选检查不一致')
    center_issues = []
    for segment in segments:
        state = segment['body_corridor']
        if state not in ('已观测', '受阻', '未知'):
            raise ValueError('中心列状态无效')
        if state == '已观测':
            continue
        matches = [item for item in issues
                   if item['z_near_m'] == segment['z_near_m']
                   and item['z_far_m'] == segment['z_far_m']]
        if len(matches) != 1:
            raise ValueError('中心列缺口来源不唯一')
        center_issues.append({
            'zNearM': segment['z_near_m'], 'zFarM': segment['z_far_m'],
            'status': 'blocked' if state == '受阻' else 'unknown',
            'reasons': matches[0]['reasons'],
        })
    center_line = {
        'observedSegments': sum(s['body_corridor'] == '已观测' for s in segments),
        'totalSegments': len(segments),
        'blockedSegments': sum(s['body_corridor'] == '受阻' for s in segments),
        'unknownSegments': sum(s['body_corridor'] == '未知' for s in segments),
        'issues': center_issues,
    }
    return {
        'sourceRef': source_ref, 'profileId': profile_id,
        'scope': _scope_summary(result['scope']),
        'analysisHeightM': result['analysis_height_m'],
        'observedCells': int((grid == '已观测').sum()),
        'totalCells': total,
        'completeHeightCells': height_cells, 'floorCells': floor_cells,
        'missingFloorCells': total - floor_cells,
        'missingHeightCells': total - height_cells,
        'blockedCells': int((grid == '受阻').sum()),
        # 此值仅是可见表面点间距，不能当作整段连续净宽。
        'measuredEdgeSeparationM': edge,
        'centerLine': center_line, 'grid': result['grid'],
        'bodyParametersStatus': 'pending',
        'status': 'unknown', 'movementPermission': False,
        'reason': result['reason'],
    }


def observe_corridor(raw_depth, depth_scale, intrinsics, source_ref, profile=None, *,
                     frame_context=None, depth_path=None, work_dir=None):
    """检查本帧。profile 无值返回 None；所有其他失败均返回显式 unknown。

    profile 只含 id、camera_to_world、scope，人体尺寸固定为空。frame_context
    包含 evaluation_mode、observed_ns、boot_id、session_id；离线回放另给
    evaluation_ns。depth_path 指向本帧已经保存的原生 Z16 PNG，可省去重复写盘。
    没有 depth_path 时传入二维 uint16 raw_depth，临时文件放在 work_dir。
    """
    if profile is None:
        return None
    profile_id = profile.get('id') if isinstance(profile, dict) else None
    try:
        if not isinstance(source_ref, str) or not source_ref.strip():
            raise ValueError('缺少本帧 sourceRef')
        if (raw_depth is None) == (depth_path is None):
            raise ValueError('须且仅须提供原生 Z16 数组或当前帧 PNG')
        if depth_path is not None:
            path = Path(depth_path).resolve(strict=True)
            before = path.stat()
            spec = _make_spec(path, depth_scale, intrinsics, source_ref, profile, frame_context)
            result = inspect(spec, path.parent)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError('检查期间深度文件发生变化')
        else:
            raw = np.asarray(raw_depth)
            if raw.ndim != 2 or raw.dtype != np.uint16 or not raw.size:
                raise ValueError('原生深度必须为二维 uint16 Z16 数组')
            cache = Path(work_dir) if work_dir is not None else Path(__file__).resolve().parent / '.cache'
            cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='corridor_', dir=cache) as directory:
                path = Path(directory) / 'depth.png'
                Image.fromarray(raw).save(path, format='PNG')
                spec = _make_spec(path, depth_scale, intrinsics, source_ref, profile, frame_context)
                result = inspect(spec, path.parent)
        if result['verdict'] != '未知' or result['movement_permission'] is not False:
            raise ValueError('候选检查出现非未知结论')
        if frame_context['evaluation_mode'] == 'live':
            age_s = time.monotonic_ns() / 1e9 - spec['frame_monotonic_s']
            if not 0 <= age_s <= _MAX_AGE_S:
                return _unknown(source_ref, profile_id, '计算完成时深度帧已过期或时间逆行')
        age_s = spec['evaluation_monotonic_s'] - spec['frame_monotonic_s']
        if age_s < 0 or age_s > _MAX_AGE_S:
            return _unknown(source_ref, profile_id, '深度帧已过期或时间逆行')
        return _summarize(result, source_ref, profile_id)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        return _unknown(source_ref, profile_id, f'本帧空间依据无效：{exc}')
