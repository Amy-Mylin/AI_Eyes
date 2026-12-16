"""固定机位 D435i HDR 补测；只记录成像，不作通行许可。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from compare_depth_quality import wait_for_exposure


SERIAL = '045322072127'
OUT = Path('/home/mylin/Desktop/Eyes/spatial_check/results/active_recovery_20261113')
OPTIONS = ('hdr_enabled', 'enable_auto_exposure', 'sequence_size', 'sequence_name',
           'sequence_id', 'exposure', 'gain', 'laser_power')
META = ('actual_exposure', 'gain_level', 'sequence_id', 'sequence_name',
        'sequence_size', 'frame_laser_power')
ROIS = {'chair_gap_center': (280, 80, 368, 310),
        'lower_floor_band': (80, 310, 560, 420)}


def option_value(sensor, rs, name):
    option = getattr(rs.option, name)
    if not sensor.supports(option):
        raise RuntimeError('设备不支持配置项 ' + name)
    return float(sensor.get_option(option))


def set_checked(sensor, rs, name, value):
    option = getattr(rs.option, name)
    sensor.set_option(option, float(value))
    actual = float(sensor.get_option(option))
    if abs(actual - value) > 0.01:
        raise RuntimeError(f'{name} 写后读不一致：{actual} != {value}')


def snapshot(sensor, rs):
    """逐序列读回后复位当前序列；任何不完整快照均拒绝补测。"""
    state = {name: option_value(sensor, rs, name) for name in OPTIONS}
    state['sequences'] = {}
    try:
        for sequence in (1, 2):
            set_checked(sensor, rs, 'sequence_id', sequence)
            state['sequences'][str(sequence)] = {
                'exposure': option_value(sensor, rs, 'exposure'),
                'gain': option_value(sensor, rs, 'gain')}
    finally:
        set_checked(sensor, rs, 'sequence_id', state['sequence_id'])
        # 选择序列槽会隐式关闭 AE，快照本身也须恢复这一副作用。
        set_checked(sensor, rs, 'enable_auto_exposure', state['enable_auto_exposure'])
    return state


def restore(sensor, rs, state):
    """逐项尝试恢复并复读，不因一项失败跳过其余项。"""
    errors = []
    def attempt(name, value):
        try:
            set_checked(sensor, rs, name, value)
        except Exception as exc:
            errors.append(f'{name}: {exc}')
    attempt('hdr_enabled', 0)
    attempt('enable_auto_exposure', 0)
    attempt('sequence_size', state['sequence_size'])
    attempt('sequence_name', state['sequence_name'])
    for sequence in (1, 2):
        attempt('sequence_id', sequence)
        for name in ('exposure', 'gain'):
            attempt(name, state['sequences'][str(sequence)][name])
    attempt('sequence_id', state['sequence_id'])
    for name in ('exposure', 'gain', 'laser_power'):
        attempt(name, state[name])
    attempt('hdr_enabled', state['hdr_enabled'])
    # HDR 开关写入会隐式关闭 AE，故 AE 必须最后恢复。
    attempt('enable_auto_exposure', state['enable_auto_exposure'])
    # HDR 打开时逐序列值仍可通过选择 ID 复核，随后恢复原 ID。
    observed = {}
    try:
        observed = snapshot(sensor, rs)
    except Exception as exc:
        errors.append('恢复复读失败: ' + str(exc))
    if observed:
        for name in OPTIONS:
            if abs(observed[name] - state[name]) > 0.01:
                errors.append(f'{name} 复读不符: {observed[name]} != {state[name]}')
        for sequence in ('1', '2'):
            for name in ('exposure', 'gain'):
                got = observed['sequences'][sequence][name]
                wanted = state['sequences'][sequence][name]
                if abs(got - wanted) > 0.01:
                    errors.append(f'序列{sequence} {name} 复读不符: {got} != {wanted}')
    return {'ok': not errors, 'errors': errors, 'observed': observed}


def metadata(frame, rs):
    result = {}
    for name in META:
        key = getattr(rs.frame_metadata_value, name, None)
        if key is not None and frame.supports_frame_metadata(key):
            result[name] = float(frame.get_frame_metadata(key))
    return result


def metric(array, scale):
    result = {}
    for name, (left, top, right, bottom) in ROIS.items():
        patch = array[top:bottom, left:right]
        valid = (patch > 0) & (patch != 65535) & (patch * scale >= .1) & (patch * scale < 8)
        result[name] = {'validFraction': float(valid.mean()),
                        'zeroFraction': float((patch == 0).mean()),
                        'samples': int(patch.size)}
    return result


def config(rs):
    cfg = rs.config()
    cfg.enable_device(SERIAL)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 15)
    for index in (1, 2):
        cfg.enable_stream(rs.stream.infrared, index, 640, 480, rs.format.y8, 15)
    return cfg


def collect(pipe, rs, name, count, scale, merger=None):
    """先复制原始帧到内存，停机后才写盘，避免 PNG 压缩阻塞采样。"""
    frames, buffers, merged = [], [], []
    previous = None
    deadline = time.monotonic() + 14
    while len(frames) < count:
        if time.monotonic() > deadline:
            raise TimeoutError(f'{name}: 14 秒内不足 {count} 个新深度帧')
        group = pipe.wait_for_frames(3000)
        observed = time.monotonic_ns()
        depth, color = group.get_depth_frame(), group.get_color_frame()
        irs = [group.get_infrared_frame(index) for index in (1, 2)]
        if not depth or not color or not all(irs):
            raise RuntimeError(name + ': 四路帧不完整')
        number = int(depth.get_frame_number())
        if number == previous:
            continue
        previous = number
        raw = np.asanyarray(depth.get_data()).copy()
        images = {'depth': raw, 'color': np.asanyarray(color.get_data()).copy(),
                  'ir1': np.asanyarray(irs[0].get_data()).copy(),
                  'ir2': np.asanyarray(irs[1].get_data()).copy()}
        row = {'index': len(frames), 'sdkDepthFrame': number,
               'sdkColorFrame': int(color.get_frame_number()),
               'sdkIrFrames': [int(ir.get_frame_number()) for ir in irs],
               'observedNs': observed, 'sdkDepthMs': depth.get_timestamp(),
               'sdkColorMs': color.get_timestamp(),
               'sdkIrMs': [ir.get_timestamp() for ir in irs],
               'sdkDomain': str(depth.get_frame_timestamp_domain()),
               'depthMetadata': metadata(depth, rs), 'roi': metric(raw, scale)}
        frames.append(row)
        buffers.append(images)
        if merger is not None:
            fused = merger.process(group).as_frameset().get_depth_frame()
            if fused:
                merged.append({'rawIndex': row['index'], 'sdkFrame': int(fused.get_frame_number()),
                               'sdkMs': fused.get_timestamp(),
                               'array': np.asanyarray(fused.get_data()).copy(),
                               'roi': metric(np.asanyarray(fused.get_data()), scale)})
    return {'name': name, 'frames': frames, 'buffers': buffers, 'merged': merged}


def warmup_hdr(pipe, rs):
    """HDR 两档曝光本来不同；弃 30 新帧并核实两类元数据。"""
    observed, previous, started = [], None, time.monotonic()
    while len(observed) < 30 or time.monotonic() - started < 2:
        if time.monotonic() - started > 8:
            raise TimeoutError('HDR 预热 8 秒未完成')
        depth = pipe.wait_for_frames(3000).get_depth_frame()
        if not depth or depth.get_frame_number() == previous:
            continue
        previous = depth.get_frame_number()
        observed.append({'sdkFrame': int(previous), 'metadata': metadata(depth, rs)})
    ids = {int(row['metadata']['sequence_id']) for row in observed
           if 'sequence_id' in row['metadata']}
    exposure = {int(row['metadata']['sequence_id']): row['metadata'].get('actual_exposure')
                for row in observed if 'sequence_id' in row['metadata']}
    # 此固件设置槽号为 1/2，帧元数据报告的槽号为 0/1。
    if ids != {0, 1} or not all(exposure.values()) or exposure[0] == exposure[1]:
        raise RuntimeError(f'HDR 预热缺少两类不同曝光序列元数据: ids={ids}, exposure={exposure}')
    return observed


def save_phase(phase, out):
    for index, images in enumerate(phase.pop('buffers')):
        for channel, array in images.items():
            filename = f'{phase["name"]}_{index:03d}_{channel}.npy'
            np.save(out / filename, array, allow_pickle=False)
            phase['frames'][index].setdefault('files', {})[channel] = filename
    for index, entry in enumerate(phase.pop('merged')):
        filename = f'hdr_merged_{index:03d}.npy'
        np.save(out / filename, entry.pop('array'), allow_pickle=False)
        entry['file'] = filename
        # 合并器存在内部缓存；记录相邻原片候选，不把它宣称为独立观测或确切配对。
        entry['sourceWindowCandidates'] = [
            {'rawIndex': row['index'], 'sdkDepthFrame': row['sdkDepthFrame'],
             'sdkDepthMs': row['sdkDepthMs'], 'observedNs': row['observedNs'],
             'sequenceId': row['depthMetadata'].get('sequence_id'),
             'actualExposure': row['depthMetadata'].get('actual_exposure')}
            for row in phase['frames'][max(0, entry['rawIndex'] - 1):entry['rawIndex'] + 1]]
        phase.setdefault('mergedFrames', []).append(entry)


def run(start):
    import pyrealsense2 as rs
    device = next((d for d in rs.context().query_devices()
                   if d.get_info(rs.camera_info.serial_number) == SERIAL), None)
    if device is None:
        raise RuntimeError('指定 D435i 未连接')
    sensor = device.first_depth_sensor()
    if not start:
        print(json.dumps({'ready': True, 'serial': SERIAL,
                          'options': {name: option_value(sensor, rs, name) for name in OPTIONS},
                          'streamStarted': False}, ensure_ascii=False))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    report = {'status': 'starting', 'serial': SERIAL, 'startedUtc': datetime.now(timezone.utc).isoformat(),
              'sourceSha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'reference': 'passage_20261113T081304Z_fa6170',
              'rois': ROIS, 'phases': [], 'cameraStopped': False,
              'interpretation': '静止场景深度可见率对照；未知保持未知，不给通行许可'}
    pipe, running, state, touched = rs.pipeline(), False, None, False
    try:
        state = snapshot(sensor, rs)
        report['originalOptions'] = state
        if state['hdr_enabled'] != 0:
            raise RuntimeError('原 HDR 已开启，基线不能作为非 HDR 对照')
        profile = pipe.start(config(rs)); running = True
        sensor = profile.get_device().first_depth_sensor()
        scale = float(sensor.get_depth_scale())
        report['depthScaleM'] = scale
        report['baselineWarmup'] = wait_for_exposure(pipe, rs)
        report['phases'].append(collect(pipe, rs, 'baseline', 30, scale))
        pipe.stop(); running = False
        touched = True
        set_checked(sensor, rs, 'enable_auto_exposure', 0)
        set_checked(sensor, rs, 'sequence_size', 2)
        set_checked(sensor, rs, 'sequence_name', 0)
        for sequence, exposure, gain in ((1, 8000, 25), (2, 18, 16)):
            set_checked(sensor, rs, 'sequence_id', sequence)
            set_checked(sensor, rs, 'exposure', exposure)
            set_checked(sensor, rs, 'gain', gain)
        set_checked(sensor, rs, 'hdr_enabled', 1)
        report['hdrOptions'] = {name: option_value(sensor, rs, name) for name in OPTIONS}
        profile = pipe.start(config(rs)); running = True
        report['hdrWarmup'] = warmup_hdr(pipe, rs)
        report['phases'].append(collect(pipe, rs, 'hdr_raw', 30, scale, rs.hdr_merge()))
        report['status'] = 'captured'
    except BaseException as exc:
        report['status'] = 'failed'
        report['failure'] = repr(exc)
        report['traceback'] = traceback.format_exc()
    finally:
        if running:
            try:
                pipe.stop()
            except Exception as exc:
                report['stopError'] = repr(exc)
        report['cameraStopped'] = not bool(report.get('stopError'))
        if state is not None:
            report['restoration'] = restore(sensor, rs, state) if touched else {'ok': True, 'unchanged': True}
        else:
            report['restoration'] = {'ok': False, 'errors': ['原始配置快照未完成']}
        if not report['cameraStopped'] or not report['restoration']['ok']:
            report['status'] = 'restore_failed'
        for phase in report['phases']:
            save_phase(phase, OUT)
        if report['status'] == 'captured':
            report['status'] = 'completed'
        report['finishedUtc'] = datetime.now(timezone.utc).isoformat()
        (OUT / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
        print(json.dumps({'result': str(OUT / 'result.json'), 'status': report['status'],
                          'restored': report['restoration']['ok'], 'cameraStopped': report['cameraStopped']},
                         ensure_ascii=False), flush=True)
    if report['status'] != 'completed':
        raise RuntimeError(report.get('failure', report['status']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', action='store_true', help='开始静音固定机位对照，默认只读预检')
    parser.add_argument('--restore-only', action='store_true', help='从本轮记录恢复参数并复核，不启流')
    args = parser.parse_args()
    if args.restore_only:
        import pyrealsense2 as rs
        path = OUT / 'result.json'
        report = json.loads(path.read_text(encoding='utf8'))
        device = next(d for d in rs.context().query_devices()
                      if d.get_info(rs.camera_info.serial_number) == SERIAL)
        report.setdefault('restorationAttempts', []).append(report['restoration'])
        report['restoration'] = restore(device.first_depth_sensor(), rs, report['originalOptions'])
        report['cameraStopped'] = True
        if report['restoration']['ok'] and all(len(p['frames']) == 30 for p in report['phases']):
            report['status'] = 'completed'
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
        print(json.dumps({'status': report['status'], 'restoration': report['restoration']},
                         ensure_ascii=False), flush=True)
        if not report['restoration']['ok']:
            sys.exit(1)
    else:
        run(args.start)
