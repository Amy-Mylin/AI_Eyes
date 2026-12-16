"""把模块原结果投影到只读大屏；不生成通行、定位或播放结论。"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import math


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _remaining(value, maximum):
    if value is None:
        return None
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= maximum:
        raise ValueError('来源剩余有效时间缺失或超界')
    return float(value)


def enrich_perception(display, observation, verification, remaining_ms):
    """按原帧号/PTS取全量候选，不能从简化展示轮廓反推。"""
    frame = display['frame']
    event = deepcopy(display['perception'])
    if (observation['source_frame'] != verification['source_frame']
            or not math.isclose(observation['source_pts_s'], verification['source_pts_s'], abs_tol=0.001)
            or frame['frameId'] != verification['frame_id']
            or event['data']['frameId'] != frame['frameId']
            or len(observation['candidates']) != len(event['data']['objects'])):
        raise ValueError('感知原候选与同源图片的帧号或 PTS 不一致')
    display_objects = {item['id']: item for item in event['data']['objects']}
    objects = []
    for candidate in observation['candidates']:
        key = f"{verification['run_id']}_o{candidate['track_id']}"
        if key not in display_objects:
            raise ValueError('上报追踪编号与原候选不一致')
        item = deepcopy(display_objects[key])
        item.update(classId=candidate['class_id'], confidence=candidate['confidence'],
                    boxPixels=candidate['xyxy'], contoursPixels=candidate['contours'],
                    geometryStatus=candidate['geometry_status'],
                    classStatus=candidate['class_status'],
                    trackStatus=candidate['confirmation'],
                    association=candidate['association'],
                    observations=candidate['observations'])
        objects.append(item)
    event['at'] = utc_now()
    event['data'].update(
        objects=objects, sourceRemainingMs=_remaining(remaining_ms, 300),
        sourceSchema='object-observations.v1', sourceRunId=verification['run_id'],
        sourceFrameNumber=verification['source_frame'],
        sourcePtsS=verification['source_pts_s'],
        sourceHash=verification['observations_sha256'],
    )
    return event


def spatial_from_v2(result, task_id, source_ref, *, evidence_mode,
                    remaining_ms=None, source_hash=None, source_frame_id=None,
                    reference_epoch=None):
    if result.get('schema') != 'spatial-check-result.v2':
        raise ValueError('空间结果版本不匹配')
    if evidence_mode not in ('live', 'recorded', 'synthetic'):
        raise ValueError('必须显式指定真实、记录或合成来源')
    if evidence_mode == 'live' and (result.get('synthetic') or remaining_ms is None
                                    or source_frame_id is None):
        raise ValueError('合成或无有效期/来源帧结果不能升为实时')
    data = {
        'taskId': task_id, 'sourceRef': source_ref, 'evidenceMode': evidence_mode,
        'verdict': result['verdict'], 'reason': result['reason'],
        'observedWidthM': result['narrowest_observed_width_m'],
        'edgeDistanceM': result['measured_edge_clearance_m'],
        'requiredWidthM': result['required_width_m'],
        'bodySource': result['body']['source'],
        'nearM': result['scope']['near_m'], 'farM': result['scope']['far_m'],
        'coordinateFrame': result['coordinate_frame'],
    }
    if remaining_ms is not None:
        data['sourceRemainingMs'] = _remaining(remaining_ms, 500)
    for name, value in (('sourceHash', source_hash), ('sourceFrameId', source_frame_id),
                        ('referenceEpoch', reference_epoch)):
        if value is not None:
            data[name] = value
    return data


def spatial_development_from_v2(result, task_id, source_ref, *, evidence_mode,
                                source_hash=None, remaining_ms=None):
    """只转发上游开发候选；原空间、位姿、任务的同源绑定由接收端复核。"""
    if result.get('schema') != 'spatial-check-result.v2':
        raise ValueError('空间结果版本不匹配')
    decision = result.get('development_decision')
    if not isinstance(decision, dict) or decision.get('schema') != 'spatial-development-decision.v1':
        raise ValueError('缺少公开开发决策合同')
    if result.get('movement_permission') is not False:
        raise ValueError('开发决策不得授予行动许可')
    action = decision.get('action')
    path = decision.get('candidate_path_xz_m')
    candidate = action in ('advance', 'detour_left', 'detour_right')
    source_frame = decision.get('spatial_source_frame_id')
    source_session = decision.get('session_id')
    epoch = decision.get('reference_epoch')
    if (source_frame != result.get('source_frame_id', source_frame)
            or source_session != result.get('session_id')
            or result.get('reason') != decision.get('reason')):
        raise ValueError('开发决策与空间结果来源帧或session不匹配')
    if (evidence_mode == 'live'
            or decision.get('synthetic') is True and evidence_mode != 'synthetic'
            or candidate and evidence_mode == 'synthetic'
            and decision.get('synthetic') is not True):
        raise ValueError('开发合成候选不能升为实时或记录现场判断')
    if evidence_mode not in ('recorded', 'synthetic'):
        raise ValueError('证据模式无效')
    if candidate:
        if (result.get('engine_schema') != 'spatial-local-engine.v1'
                or result.get('synthetic') is not decision.get('synthetic')
                or result.get('evaluation_mode') != 'offline_replay'
                or result.get('age_origin') != 'offline_injected'
                or not isinstance(result.get('evaluation_monotonic_s'), (int, float))
                or not math.isfinite(result['evaluation_monotonic_s'])
                or evidence_mode == 'synthetic'
                and result.get('evidence') != 'synthetic-depth-derived'):
            raise ValueError('候选原空间证据或评估时钟无效')
        if (not source_frame or source_frame != decision.get('pose_source_frame_id')
                or source_frame != result.get('pose_source_frame_id')
                or result.get('action_candidate') != {
                    'advance': 'STRAIGHT', 'detour_left': 'DETOUR_LEFT',
                    'detour_right': 'DETOUR_RIGHT'}[action]
                or result.get('candidate_path_xz_m') != path):
            raise ValueError('候选与顶层空间帧、位姿帧、动作或路径不一致')
        scope = result.get('map_scope')
        if (not isinstance(path, list) or len(path) < 2
                or not isinstance(scope, dict) or not isinstance(epoch, int)
                or not decision.get('pose_source_frame_id')
                or decision.get('coordinate_frame') != 'task_ground_x_left_z_forward'
                or decision.get('age_origin') not in ('offline_injected', 'host_monotonic')
                or not all(isinstance(decision.get(k), str) and decision[k].strip()
                           for k in ('task_source', 'body_source', 'ground_source'))
                ):
            raise ValueError('候选路径缺来源、坐标、范围或期限')
        observed_deadline = result.get('path_evidence_valid_until_monotonic_s')
        declared_deadline = decision.get('valid_until_monotonic_s')
        if evidence_mode == 'synthetic':
            if (not isinstance(declared_deadline, (int, float))
                    or not isinstance(observed_deadline, (int, float))
                    or declared_deadline > observed_deadline + 1e-6):
                raise ValueError('候选动作期限晚于路径来源期限')
            path_deadline = min(declared_deadline, observed_deadline)
        else:
            if declared_deadline is not None:
                raise ValueError('录制候选不能带回放行动期限')
            path_deadline = observed_deadline
        if not isinstance(path_deadline, (int, float)) or not math.isfinite(path_deadline):
            raise ValueError('候选路径缺来源观测期限')
        available_ms = 1000 * (path_deadline
                               - result['evaluation_monotonic_s'])
        if remaining_ms is None or remaining_ms <= 0 or remaining_ms > min(500, available_ms) + 0.001:
            raise ValueError('候选剩余有效期超过上游原期限')
        if result.get('map_reference_epoch') != epoch:
            raise ValueError('候选路径与空间地图epoch不匹配')
        points = [[float(x), float(z)] for x, z in path]
        if not all(math.isfinite(x) and math.isfinite(z) for x, z in points):
            raise ValueError('路径坐标无效')
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1])
                     for a, b in zip(points, points[1:]))
        mapped_scope = {
            'xMinM': scope['x_min_m'], 'xMaxM': scope['x_max_m'],
            'zMinM': scope['z_min_m'], 'zMaxM': scope['z_max_m'],
            'cellM': scope['cell_m'], 'source': scope['source'],
            'cellSource': scope['cell_source'],
        }
        if (not all(isinstance(mapped_scope[key], (int, float))
                    and math.isfinite(mapped_scope[key])
                    for key in ('xMinM', 'xMaxM', 'zMinM', 'zMaxM', 'cellM'))
                or not all(isinstance(mapped_scope[key], str) and mapped_scope[key].strip()
                           for key in ('source', 'cellSource'))
                or mapped_scope['xMinM'] >= mapped_scope['xMaxM']
                or mapped_scope['zMinM'] >= mapped_scope['zMaxM']
                or mapped_scope['cellM'] <= 0):
            raise ValueError('候选路径范围无效')
    else:
        if path is not None:
            raise ValueError('非候选状态不得携带旧路径')
        points, length, mapped_scope = None, None, None
    verdict = result.get('verdict')
    if verdict not in ('通过候选', '绕行候选', '暂停', '空间不足', '受阻', '未知'):
        raise ValueError('空间结论无效')
    if candidate and (evidence_mode == 'synthetic'
                      and not decision.get('actionable_in_replay')
                      or evidence_mode == 'recorded'
                      and decision.get('actionable_in_replay')
                      or action.startswith('detour') and verdict != '绕行候选'):
        raise ValueError('候选决策与上游结论不一致')
    body = result.get('body') or {}
    scope = result.get('scope') or {}
    data = {
        'taskId': task_id, 'sourceRef': source_ref, 'evidenceMode': evidence_mode,
        'verdict': verdict, 'reason': result['reason'],
        'observedWidthM': result.get('narrowest_observed_width_m'),
        'edgeDistanceM': result.get('measured_edge_clearance_m'),
        'requiredWidthM': result.get('required_width_m'),
        'bodySource': body.get('source') or decision.get('body_source') or '未提供',
        'nearM': scope.get('near_m'), 'farM': scope.get('far_m'),
        'coordinateFrame': decision['coordinate_frame'] if candidate
        else result.get('coordinate_frame') or 'task_ground_x_left_z_forward',
        'sourceFrameId': source_frame,
    }
    if source_hash:
        data['sourceHash'] = source_hash
    if remaining_ms is not None:
        data['sourceRemainingMs'] = _remaining(remaining_ms, 500)
    if candidate:
        data['referenceEpoch'] = epoch
        data['developmentDecision'] = {
            'schema': 'spatial-development-decision.v1',
            'action': action, 'synthetic': decision['synthetic'],
            'actionableInReplay': decision['actionable_in_replay'],
            'movementPermission': False, 'sessionId': source_session,
            'sourceFrameId': source_frame,
            'poseSourceFrameId': decision['pose_source_frame_id'],
            'referenceEpoch': epoch,
            'coordinateFrame': decision['coordinate_frame'],
            'ageOrigin': decision['age_origin'],
            'validUntilMonotonicS': decision['valid_until_monotonic_s'],
            'pathObservedUntilMonotonicS': result.get('path_evidence_valid_until_monotonic_s'),
            'evaluationMonotonicS': result['evaluation_monotonic_s'],
            'taskSource': decision['task_source'],
            'bodySource': decision['body_source'],
            'groundSource': decision['ground_source'],
            'scope': mapped_scope,
            'candidatePathXZ': points,
            'pathLengthM': round(length, 3),
        }
    return data


def body_from_export(profile, task_id, source_ref, source_hash=None):
    if profile.get('schemaVersion') != 'body-profile/1':
        raise ValueError('人体档案版本不匹配')
    item = profile['spatialInput']
    records = {record['id']: record for record in profile.get('records', [])}
    selected = [records.get(record_id) for record_id in item['recordIds']]
    deadlines = [record.get('validUntil') for record in selected if record]
    parsed = []
    if selected and len(deadlines) == len(selected) and all(deadlines):
        try:
            parsed = [(datetime.fromisoformat(value.replace('Z', '+00:00')), value)
                      for value in deadlines]
            if any(value.tzinfo is None for value, _ in parsed):
                parsed = []
        except (ValueError, TypeError):
            parsed = []
    valid_until = min(parsed, key=lambda entry: entry[0])[1] if parsed else None
    status = item['status']
    reasons = list(item['reasons'])
    if status == 'ready_for_spatial_review' and (valid_until is None
                                                 or min(value for value, _ in parsed)
                                                 <= datetime.now(timezone.utc)):
        status = 'unavailable'
        reasons.append('活跃占用记录截止时间缺失或已过期')
    data = {
        'taskId': task_id, 'sourceRef': source_ref, 'status': status,
        'widthCm': item['widthCm'], 'depthCm': item['depthCm'],
        'safetyMarginCm': item['safetyMarginCm'],
        'conditionId': item['conditionId'], 'reasons': reasons,
        'exportedAt': profile['exportedAt'], 'recordIds': item['recordIds'],
        'validUntil': valid_until,
    }
    if source_hash:
        data['sourceHash'] = source_hash
    return data


def pose_from_tracker(pose, task_id, source_ref, *, remaining_ms=None, source_hash=None):
    if pose.get('tracking') not in ('initializing', 'tracking', 'lost'):
        raise ValueError('位姿追踪状态不支持')
    data = {
        'taskId': task_id, 'sourceRef': source_ref, 'sourceFrameId': pose['frame_id'],
        'tracking': pose['tracking'], 'referenceEpoch': pose['reference_epoch'],
        'reason': pose['reason'], 'coordinateFrame': 'rgb_optical_x_right_y_down_z_forward',
        'transform': pose.get('T_anchor_camera'),
        'sourceCapture': pose.get('source_capture'),
        'sourceRunId': pose['run_id'], 'sourceSessionId': pose['session_id'],
        'sourceStreamId': pose['stream_id'],
        'captureTimestampMs': pose['rgb_timestamp_ms'],
        'depthTimestampMs': pose['depth_timestamp_ms'],
        'captureClock': pose['clock'],
    }
    if remaining_ms is not None:
        data['sourceRemainingMs'] = _remaining(remaining_ms, 700)
    if source_hash:
        data['sourceHash'] = source_hash
    return data


def navigation_from_route(route, query, task_id, source_ref, source_hash=None):
    """路线几何与当前位置均来自同一已存开发路线和定位结果。"""
    navigation = query.get('navigation') or {}
    if (route.get('schema_version') != 1 or route.get('status') != 'development_recorded'
            or navigation.get('route_id') != route.get('route_id')
            or navigation.get('reference_epoch') != route.get('reference_epoch')):
        raise ValueError('路线包、定位和参考系不匹配')
    mapping = {
        'awaiting_start': 'locating', 'on_route': 'guiding',
        'deviated': 'searching', 'lost': 'lost',
    }
    state = navigation.get('state', 'lost')
    if state not in mapping:
        raise ValueError('路线阶段未定义')
    points = [[node['T_route_camera'][0][3], node['T_route_camera'][2][3]]
              for node in route['nodes']]
    transform = query.get('T_route_camera')
    position = [transform[0][3], transform[2][3]] if transform is not None else None
    data = {
        'taskId': task_id, 'status': mapping[state],
        'destination': '相机坐标投影/开发路线（未经实地复走验收）',
        'crs': 'LOCAL', 'route': points,
        'stage': f"{state}；{navigation.get('reason', '原因未提供')}；不作为行动指令",
        'steps': [], 'referenceEpoch': navigation['reference_epoch'],
        'sourceFrameId': navigation['frame_id'], 'sourceRef': source_ref,
        'sourceTimestampMs': navigation['rgb_timestamp_ms'],
        'sourceClock': navigation['clock'],
    }
    if position is not None and state != 'lost':
        data['position'] = position
    if data['status'] == 'guiding' and navigation.get('actionable') is not True:
        data['status'] = 'locating'
    if source_hash:
        data['sourceHash'] = source_hash
    return data


def guidance_from_message(message, task_id, source_ref):
    if message.get('schema_version') != 'interaction.v0.1':
        raise ValueError('引导事件版本不匹配')
    kind = message['type']
    payload = message.get('data') or {}
    state = {
        'guidance.event': 'generated',
        'output.cancel': 'cancel_requested',
        'output.cancel.result': ('cancelled'
                                 if message.get('status') == 'ok'
                                 and payload.get('device_stopped') is True
                                 and payload.get('queue_cleared') is True
                                 and payload.get('target_event_id')
                                 else 'cancel_unknown'),
    }.get(kind)
    if kind == 'playback.status':
        state = {
            'queued': 'queued', 'started': 'started', 'completed': 'completed',
            'cancelled': 'cancelled', 'failed': 'failed',
            'dropped_stale': 'dropped_stale',
        }.get(payload.get('state'))
    if state is None:
        raise ValueError('此消息没有可展示的输出状态')
    data = {
        'taskId': task_id, 'eventId': payload.get('source_event_id')
        or payload.get('event_id') or payload.get('target_event_id') or message['message_id'],
        'sourceRef': source_ref, 'state': state,
        'evidenceMode': message.get('evidence_mode', 'unknown'),
        'producerRole': (message.get('producer') or {}).get('role', 'unknown'),
    }
    if kind in ('output.cancel', 'output.cancel.result'):
        if not message.get('request_id'):
            raise ValueError('取消消息缺少请求编号')
        data['requestId'] = message['request_id']
    if kind == 'playback.status':
        for key, field in (('utterance_id', 'utteranceId'),
                           ('segment_index', 'segmentIndex'),
                           ('occurred_mono_ms', 'occurredMonotonicMs')):
            if key not in payload:
                raise ValueError('播放回执缺少分段或时钟来源')
            data[field] = payload[key]
    if payload.get('text'):
        data['text'] = payload['text']
    if payload.get('reason'):
        data['reason'] = str(payload['reason'])
    return data
