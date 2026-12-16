"""原生 Z16 的限定近地候选检查；不授予身体通行许可。"""

from __future__ import annotations

import math
from numbers import Integral
import time

import numpy as np


TRIAL_PROFILE = {
    'id': 'fixed-stand-near-ground-20261114-trial',
    'status': '试验参数，非本轮实测安装标定',
    'legacy_height_m': .835,
    'allowed_plane_height_m': [.55, .95],
    'region_m': {'left': -.30, 'right': .30, 'near': .50, 'far': 1.10},
    'cell_m': .10,
    'floor_tolerance_m': .04,
    'obstacle_min_height_m': .08,
    'obstacle_max_height_m': .75,
    'min_floor_fraction_per_cell': .60,
    'blocked_fraction_per_cell': .10,
    'min_obstacle_returns_per_cell': 30,
    'max_obstacle_fraction_for_clear': .02,
    'occluder_fraction_for_unknown': .10,
    'max_missing_fraction_for_clear': .25,
    'min_expected_pixels_per_cell': 30,
    'confirm_frames': 3,
    'max_age_ns': 500_000_000,
}


def _unknown(reason, source_ref=None, observed_ns=None, profile=TRIAL_PROFILE):
    return {'status': 'unknown', 'candidateStatus': 'unknown',
            'sourceRef': source_ref, 'observedNs': observed_ns,
            'deadlineNs': None if observed_ns is None else observed_ns + profile['max_age_ns'],
            'region': dict(profile['region_m']), 'coverage': None, 'plane': None,
            'obstacle': None, 'reason': reason, 'missingReasons': [reason],
            'footSpaceConfirmed': False,
            'movementPermission': False}


def _fit_plane(raw, scale, intr, profile):
    """仅从两侧地面候选采样，并用高度与法向排除箱顶/墙面。"""
    height, width = raw.shape
    yy, xx = np.mgrid[100:height:4, 80:width - 80:4]
    pixels = raw[100:height:4, 80:width - 80:4]
    depth = pixels.astype(np.float64) * scale
    valid = ((pixels > 0) & (pixels != 65535) & (depth > .1) & (depth < 8)
             & ((xx < 220) | (xx >= width - 120)))
    z = depth[valid]
    if len(z) < 250:
        return None, '两侧地面候选深度不足'
    points = np.stack(((xx[valid] - intr['cx']) * z / intr['fx'],
                       (yy[valid] - intr['cy']) * z / intr['fy'], z), axis=1)
    rng = np.random.default_rng(7)
    best = np.zeros(len(points), dtype=bool)
    lo, hi = profile['allowed_plane_height_m']
    for _ in range(180):
        triple = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(triple[1] - triple[0], triple[2] - triple[0])
        magnitude = np.linalg.norm(normal)
        if magnitude < 1e-6:
            continue
        normal /= magnitude
        distance = abs(float(normal @ triple[0]))
        if (not lo <= distance <= hi or abs(normal[0]) > .25
                or abs(normal[1]) < .4 or abs(normal[2]) < .35
                or normal[1] * normal[2] <= 0):
            continue
        support = np.abs((points - triple[0]) @ normal) <= .025
        if support.sum() > best.sum():
            best = support
    if best.sum() < 250 or best.mean() < .55:
        return None, '高度/法向受限的地面平面支持不足'
    center = points[best].mean(axis=0)
    _, _, vectors = np.linalg.svd(points[best] - center, full_matrices=False)
    up = vectors[-1]
    camera_height = -float(up @ center)
    if camera_height < 0:
        up, camera_height = -up, -camera_height
    p95 = float(np.percentile(np.abs((points[best] - center) @ up), 95))
    if not lo <= camera_height <= hi or p95 > .03 or up[1] >= -.4:
        return None, '平面精修后高度、方向或残差不合格'
    forward = np.array([0., 0., 1.])
    forward -= up * (up @ forward)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    return {'up': up, 'forward': forward, 'right': right,
            'height_m': camera_height, 'support_points': int(best.sum()),
            'candidate_points': int(len(points)), 'support_fraction': float(best.mean()),
            'residual_p95_m': p95}, None


def inspect_frame(raw, scale, intrinsics, profile=TRIAL_PROFILE):
    """每个像素按预期地面交点归格；箱体表面不能充当原地面。"""
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.dtype != np.uint16:
        raise ValueError('需要二维原生 uint16 Z16 帧')
    if not isinstance(intrinsics, dict):
        raise ValueError('缺少本帧深度内参')
    if any(isinstance(intrinsics.get(k), bool) or not isinstance(intrinsics.get(k), Integral)
           for k in ('height', 'width')):
        raise ValueError('深度尺寸内参无效')
    if raw.shape != (intrinsics['height'], intrinsics['width']):
        raise ValueError('深度尺寸与本帧内参不符')
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError('深度比例无效')
    if any(isinstance(intrinsics.get(k), bool)
           or not isinstance(intrinsics.get(k), (int, float))
           or not math.isfinite(intrinsics[k]) for k in ('fx', 'fy', 'cx', 'cy')):
        raise ValueError('深度内参无效')
    if (intrinsics['fx'] <= 0 or intrinsics['fy'] <= 0
            or not 0 <= intrinsics['cx'] < intrinsics['width']
            or not 0 <= intrinsics['cy'] < intrinsics['height']):
        raise ValueError('深度内参无效')
    plane, reason = _fit_plane(raw, scale, intrinsics, profile)
    if plane is None:
        return {'candidateStatus': 'unknown', 'coverage': None, 'plane': None,
                'obstacle': None, 'reason': reason, 'missingReasons': [reason]}
    height, width = raw.shape
    yy, xx = np.indices(raw.shape)
    ray = np.stack(((xx - intrinsics['cx']) / intrinsics['fx'],
                    (yy - intrinsics['cy']) / intrinsics['fy'],
                    np.ones_like(xx)), axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        travel = -plane['height_m'] / (ray @ plane['up'])
        expected = ray * travel[..., None]
    expected_x = expected @ plane['right']
    expected_z = expected @ plane['forward']
    measured = ray * (raw.astype(np.float64) * scale)[..., None]
    observed_height = measured @ plane['up'] + plane['height_m']
    observed_x = measured @ plane['right']
    observed_z = measured @ plane['forward']
    valid = (raw > 0) & (raw != 65535) & (raw.astype(np.float64) * scale > .1)
    region = profile['region_m']
    cell = profile['cell_m']
    nx = int(round((region['right'] - region['left']) / cell))
    nz = int(round((region['far'] - region['near']) / cell))
    in_region = (np.isfinite(travel) & (travel > 0)
                 & (expected_x >= region['left']) & (expected_x < region['right'])
                 & (expected_z >= region['near']) & (expected_z < region['far']))
    col = np.floor((expected_x[in_region] - region['left']) / cell).astype(int)
    row = np.floor((expected_z[in_region] - region['near']) / cell).astype(int)
    col = np.clip(col, 0, nx - 1)
    row = np.clip(row, 0, nz - 1)
    index = row * nx + col
    expected_counts = np.bincount(index, minlength=nx * nz)
    selected_valid = valid[in_region]
    selected_height = observed_height[in_region]
    measured_in_region = ((observed_x[in_region] >= region['left'])
                          & (observed_x[in_region] < region['right'])
                          & (observed_z[in_region] >= region['near'])
                          & (observed_z[in_region] < region['far']))
    floor = (selected_valid & measured_in_region
             & (np.abs(selected_height) <= profile['floor_tolerance_m']))
    occluder = (selected_valid & ~measured_in_region
                & (selected_height >= profile['obstacle_min_height_m']))
    floor_counts = np.bincount(index[floor], minlength=nx * nz)
    # 凸起按实测三维位置从整幅深度图独立入格；远缘立物的地面交点可能在受检窗外。
    obstacle = (valid & (observed_x >= region['left'])
                & (observed_x < region['right'])
                & (observed_z >= region['near'])
                & (observed_z < region['far'])
                & (observed_height >= profile['obstacle_min_height_m'])
                & (observed_height <= profile['obstacle_max_height_m']))
    obstacle_col = np.clip(np.floor((observed_x[obstacle] - region['left']) / cell).astype(int),
                           0, nx - 1)
    obstacle_row = np.clip(np.floor((observed_z[obstacle] - region['near']) / cell).astype(int),
                           0, nz - 1)
    obstacle_counts = np.bincount(obstacle_row * nx + obstacle_col, minlength=nx * nz)
    occluder_counts = np.bincount(index[occluder], minlength=nx * nz)
    valid_counts = np.bincount(index[selected_valid], minlength=nx * nz)
    enough = expected_counts >= profile['min_expected_pixels_per_cell']
    floor_fraction = np.divide(floor_counts, expected_counts,
                               out=np.zeros(nx * nz, dtype=float), where=expected_counts > 0)
    obstacle_fraction = np.divide(obstacle_counts, expected_counts,
                                  out=np.zeros(nx * nz, dtype=float), where=expected_counts > 0)
    occluder_fraction = np.divide(occluder_counts, expected_counts,
                                  out=np.zeros(nx * nz, dtype=float), where=expected_counts > 0)
    missing_fraction = np.divide(expected_counts - valid_counts, expected_counts,
                                 out=np.ones(nx * nz, dtype=float), where=expected_counts > 0)
    blocked = ((obstacle_counts >= profile['min_obstacle_returns_per_cell'])
               & (obstacle_fraction >= profile['blocked_fraction_per_cell']))
    occluded = enough & (occluder_fraction >= profile['occluder_fraction_for_unknown'])
    ground_seen = (enough & ~occluded
                   & (floor_fraction >= profile['min_floor_fraction_per_cell'])
                   & (missing_fraction <= profile['max_missing_fraction_for_clear'])
                   & (obstacle_fraction < profile['max_obstacle_fraction_for_clear']))
    unknown = ~(blocked | ground_seen)
    missing_reasons = []
    if (~enough).any():
        missing_reasons.append('观察射线未覆盖全部网格')
    if (missing_fraction > profile['max_missing_fraction_for_clear']).any():
        missing_reasons.append('深度缺失')
    if occluded.any():
        missing_reasons.append('区域外近物遮挡地面')
    if unknown.any() and not missing_reasons:
        missing_reasons.append('当前地面支持不足')
    ground_x, ground_z = observed_x[in_region][floor], observed_z[in_region][floor]
    ground_bounds = (None if len(ground_x) == 0 else
                     {'leftM': float(ground_x.min()), 'rightM': float(ground_x.max()),
                      'nearM': float(ground_z.min()), 'farM': float(ground_z.max())})
    if blocked.any():
        status, reason = 'blocked', '限定近地区域存在高于候选地面的回波占用'
    elif unknown.any():
        status, reason = 'unknown', '地面未见、深度缺失或观察覆盖不足'
    else:
        status, reason = 'clear', '限定近地区域各格有当前地面支持'
    return {
        'candidateStatus': status, 'reason': reason,
        'missingReasons': missing_reasons,
        'coverage': {'gridShape': [nz, nx], 'totalCells': nx * nz,
                     'floorCells': int(ground_seen.sum()), 'blockedCells': int(blocked.sum()),
                     'unknownCells': int(unknown.sum()),
                     'expectedPixels': int(expected_counts.sum()),
                     'validReturns': int(valid_counts.sum()),
                     'floorReturns': int(floor_counts.sum()),
                     'outsideRegionOccluderReturns': int(occluder_counts.sum()),
                     'occludedCells': int(occluded.sum()),
                     'cellsWithExpectedRays': int(enough.sum()),
                     'minExpectedPixelsPerCell': int(expected_counts.min()),
                     'observedGroundBoundsM': ground_bounds},
        'plane': {'candidateHeightM': plane['height_m'],
                  'heightStatus': '由本帧平面推算；旧0.835米仅作试验先验，未在本轮量测',
                  'upCamera': plane['up'].tolist(),
                  'supportPoints': plane['support_points'],
                  'candidatePoints': plane['candidate_points'],
                  'supportFraction': plane['support_fraction'],
                  'residualP95M': plane['residual_p95_m']},
        'obstacle': {'occupiedCells': int(blocked.sum()),
                     'heightRangeM': [profile['obstacle_min_height_m'],
                                      profile['obstacle_max_height_m']],
                     'returns': int(obstacle_counts.sum()),
                     'outsideRegionOccluderReturns': int(occluder_counts.sum())},
    }


class NearGround:
    def __init__(self, trial_profile):
        if not isinstance(trial_profile, dict) or trial_profile.get('status') != TRIAL_PROFILE['status']:
            raise ValueError('必须显式传入标记为试验参数的 profile')
        self.profile = trial_profile
        self.current_identity = None
        self.retired_identities = set()
        self.retired_sessions = set()
        self.last_seq = None
        self.last_observed_ns = None
        self.clear()

    def clear(self):
        """只清短期确认；已见的会话、epoch、序号与时间不倒退。"""
        self.pending = None
        self.streak = 0

    def observe(self, raw, scale, intrinsics, *, session, epoch, seq,
                observed_ns, now_ns=None, camera_moved=False):
        if now_ns is None:
            now_ns = time.monotonic_ns()
        valid_integer = lambda value: isinstance(value, Integral) and not isinstance(value, bool) and value >= 0
        identity_ok = (isinstance(session, str) and bool(session)
                       and valid_integer(epoch) and valid_integer(seq))
        times_ok = valid_integer(observed_ns) and valid_integer(now_ns)
        source_ref = f'{session}:epoch{epoch}:{seq}' if identity_ok else None
        result = _unknown('当前源帧尚未完成近地检查', source_ref,
                          int(observed_ns) if times_ok else None, self.profile)
        if not identity_ok or not times_ok:
            self.clear()
            result['reason'] = '源身份、序号或单调时钟类型无效'
            result['missingReasons'] = [result['reason']]
            return result
        observed_ns, now_ns, epoch, seq = map(int, (observed_ns, now_ns, epoch, seq))
        if observed_ns > now_ns or now_ns >= result['deadlineNs']:
            self.clear()
            result['reason'] = '源帧时效超过500毫秒期限或来自未来'
            result['missingReasons'] = [result['reason']]
            return result
        identity = (session, epoch)
        if session in self.retired_sessions or identity in self.retired_identities or (self.current_identity is not None
                and session == self.current_identity[0] and epoch < self.current_identity[1]):
            self.clear()
            result['reason'] = '已退役会话或旧epoch'
            result['missingReasons'] = [result['reason']]
            return result
        if identity != self.current_identity:
            if self.current_identity is not None:
                self.retired_identities.add(self.current_identity)
                if session != self.current_identity[0]:
                    self.retired_sessions.add(self.current_identity[0])
            self.current_identity = identity
            self.last_seq = None
            self.last_observed_ns = None
            self.clear()
        if self.last_seq is not None and (seq <= self.last_seq
                or observed_ns <= self.last_observed_ns):
            self.clear()
            result['reason'] = '重复或倒序源帧，未降低已见最高序号'
            result['missingReasons'] = [result['reason']]
            return result
        gap = self.last_seq is not None and (
            seq != self.last_seq + 1
            or observed_ns - self.last_observed_ns >= self.profile['max_age_ns'])
        self.last_seq, self.last_observed_ns = seq, observed_ns
        if gap or camera_moved:
            # 旧视角的平整依据立即作废；当前帧的凸起仍可独立检查。
            self.clear()
        try:
            candidate = inspect_frame(raw, scale, intrinsics, self.profile)
        except (ValueError, TypeError, KeyError) as exc:
            self.clear()
            result['reason'] = f'近地输入无效: {exc}'
            result['missingReasons'] = [result['reason']]
            return result
        result.update(candidate)
        if gap or camera_moved:
            if candidate['candidateStatus'] == 'blocked':
                result['status'] = 'blocked'
                result['confirmFrames'] = 1
            else:
                result['status'] = 'unknown'
                result['reason'] = ('相机转动，撤销旧近地观察' if camera_moved
                                    else '源序号或时间断裂，已撤销连续确认')
                result['missingReasons'] = [result['reason']]
            return result
        if candidate['candidateStatus'] == 'unknown':
            self.pending, self.streak = None, 0
            return result
        if self.pending == candidate['candidateStatus']:
            self.streak += 1
        else:
            self.pending, self.streak = candidate['candidateStatus'], 1
        result['confirmFrames'] = self.streak
        # 凸起占用当帧保守报告；只有地面clear须连续三帧确认。
        if self.pending == 'blocked' or self.streak >= self.profile['confirm_frames']:
            result['status'] = self.pending
        else:
            result['reason'] += '；等待连续三帧确认'
        return result
