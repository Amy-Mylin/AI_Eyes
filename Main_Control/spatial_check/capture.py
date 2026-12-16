"""D435i 固定机位分段记录。只有显式 --start 才开启本脚本自己的深度流。"""

import argparse
import json
import math
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image


STAGES = ('空地', '宽', '窄', '放回', '后方阻挡', '缺测', '恢复')


def load_setup(path, skip_measurements=False):
    setup = json.loads(path.read_text(encoding='utf-8'),
                       parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f'非法数字 {value}')))
    for key in ('camera_mount', 'body', 'ruler', 'scene', 'operator'):
        value = setup.get(key)
        if not isinstance(value, dict) or not value.get('source'):
            raise ValueError(f'setup.{key} 需有内容及 source')
    mount = setup['camera_mount']
    if not isinstance(mount.get('height_m'), (int, float)) or not math.isfinite(mount['height_m']) or mount['height_m'] <= 0:
        raise ValueError('需实测镜头中心离地高度')
    if not mount.get('orientation') or not mount.get('fixation'):
        raise ValueError('需记录固定朝向和安装方式')
    body = setup['body']
    for key in ('width_m', 'height_m', 'depth_m'):
        value = body.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value) or value <= 0):
            raise ValueError(f'人体 {key} 必须为正数或 null')
    for key in ('width_source', 'height_source', 'depth_source', 'clearance_source'):
        if not isinstance(body.get(key), str) or not body[key].strip():
            raise ValueError(f'需填写人体 {key}')
    clearance = body.get('clearance_m')
    if clearance is not None and (isinstance(clearance, bool) or not isinstance(clearance, (int, float))
                                  or not math.isfinite(clearance) or clearance < 0):
        raise ValueError('余量必须为非负数字或 null')
    if not skip_measurements and not setup['ruler'].get('instrument'):
        raise ValueError('需记录量具')
    if not setup['scene'].get('fixed_forward'):
        raise ValueError('需记录固定前向')
    return setup


def boot_id():
    path = Path('/proc/sys/kernel/random/boot_id')
    return path.read_text(encoding='utf-8').strip() if path.exists() else None


def intrinsics_record(profile):
    intr = profile.as_video_stream_profile().get_intrinsics()
    return {'width': intr.width, 'height': intr.height, 'fx': intr.fx, 'fy': intr.fy,
            'cx': intr.ppx, 'cy': intr.ppy, 'distortion_model': str(intr.model),
            'coefficients': list(intr.coeffs), 'source': '当前启用深度流 SDK profile'}


def read_ruler_width():
    while True:
        value = input('本段量具测得椅子边界净宽（米；0表示闭合，留空表示未测）：').strip()
        if not value:
            return None
        try:
            width = float(value)
        except ValueError:
            print('请输入米数，例如 0.64')
            continue
        if math.isfinite(width) and width >= 0:
            return width
        print('请输入有限非负数')


def select_stages(stages):
    if stages is None:
        return STAGES
    if not stages or len(stages) != len(set(stages)) or any(label not in STAGES for label in stages):
        raise ValueError('阶段必须是原七段中的不重复非空子集')
    return tuple(label for label in STAGES if label in stages)


def capture(out, setup, serial, seconds, fps, width, height, color,
            stages=None, skip_measurements=False):
    selected_stages = select_stages(stages)
    import pyrealsense2 as rs  # 仅 --start 路径导入设备 SDK。

    session_id = str(uuid.uuid4())
    out.mkdir(parents=True, exist_ok=False)
    manifest = {'schema': 'spatial-capture.v1', 'session_id': session_id,
                'boot_id': boot_id(), 'setup': setup, 'stages': [],
                'status': 'preparing', 'failure': None,
                'clock': '主机 time.monotonic_ns；SDK 时间域按每帧记录',
                'device_serial_requested': serial, 'stream_requested':
                {'width': width, 'height': height, 'fps': fps, 'format': 'z16'}}
    manifest_path = out / 'manifest.json'

    def save():
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

    pipeline = rs.pipeline()
    config = rs.config()
    if serial:
        config.enable_device(serial)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    if color:
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
    started = False
    active_stage = None
    last_seen_number = 0
    last_seen_timestamp = None
    last_seen_domain = None
    save()
    try:
        manifest['status'] = 'active'
        save()
        for label in selected_stages:
            while True:
                answer = input(f'准备「{label}」后输入 {label} 采集 {seconds:g} 秒；输入 skip {label} 跳过，q 结束：').strip()
                if answer in (label, f'skip {label}', 'q'):
                    break
                print('标签不匹配；本段未跳过，请重新输入')
            if answer == 'q':
                manifest['status'] = 'ended_by_operator'
                save()
                break
            if answer == f'skip {label}':
                reason = input('记录跳过原因：').strip() or '未填写原因；本轮不完整'
                manifest['stages'].append({'label': label, 'status': 'skipped', 'reason': reason})
                save()
                continue
            stage_dir = out / f'{len(manifest["stages"]):02d}_{label}'
            stage_dir.mkdir()
            stage = {'label': label, 'status': 'capturing', 'frames': [], 'frame_timeouts': 0,
                     'discarded_pre_stage_frames': 0, 'discarded_old_frames': 0,
                     'start_monotonic_ns': None, 'end_monotonic_ns': None, 'failure': None}
            manifest['stages'].append(stage)
            active_stage = stage
            save()
            if not started:
                profile = pipeline.start(config)
                started = True
                active = profile.get_stream(rs.stream.depth)
                sensor = profile.get_device().first_depth_sensor()
                scale = float(sensor.get_depth_scale())
                if not math.isfinite(scale) or scale <= 0:
                    raise ValueError('深度尺度无效')
                manifest['depth'] = {'intrinsics': intrinsics_record(active), 'scale_m': scale,
                                     'device_serial': profile.get_device().get_info(rs.camera_info.serial_number)}
                if color:
                    manifest['color'] = {'intrinsics': intrinsics_record(profile.get_stream(rs.stream.color)),
                                         'source': 'D435i RGB 同轮参考，不是 SC0874'}
                save()
                warmup_dir = out / 'warmup'
                warmup_dir.mkdir(exist_ok=True)
                manifest['warmup'] = []
                for index in range(5):
                    result = pipeline.wait_for_frames(timeout_ms=3000)
                    warm = result.get_depth_frame()
                    if warm:
                        name = f'{index:02d}.png'
                        Image.fromarray(np.asanyarray(warm.get_data()).copy()).save(warmup_dir / name)
                        manifest['warmup'].append({'file': f'warmup/{name}', 'frame_number': int(warm.get_frame_number()),
                                                   'host_monotonic_ns': time.monotonic_ns(), 'status': 'warmup_excluded'})
                        last_seen_number = int(warm.get_frame_number())
                        last_seen_timestamp = float(warm.get_timestamp())
                        last_seen_domain = str(warm.get_frame_timestamp_domain())
                        save()
            frames = stage['frames']
            # 操作员摆放期间流仍运行，先排空队列并记录基准序号/时间域。
            for _ in range(64):
                queued = pipeline.poll_for_frames()
                if not queued:
                    break
                old = queued.get_depth_frame()
                if old:
                    stage['discarded_pre_stage_frames'] += 1
                    last_seen_number = max(last_seen_number, int(old.get_frame_number()))
                    last_seen_timestamp = float(old.get_timestamp())
                    last_seen_domain = str(old.get_frame_timestamp_domain())
            stage['baseline_frame_number'] = last_seen_number
            stage['baseline_sdk_timestamp_ms'] = last_seen_timestamp if last_seen_timestamp is None or math.isfinite(last_seen_timestamp) else None
            stage['baseline_sdk_timestamp_domain'] = last_seen_domain
            stage['start_monotonic_ns'] = time.monotonic_ns()
            save()
            end_ns = stage['start_monotonic_ns'] + int(seconds * 1e9)
            while time.monotonic_ns() < end_ns:
                try:
                    result = pipeline.wait_for_frames(timeout_ms=3000)
                except RuntimeError as error:
                    # 断流本身是缺测证据，保留本段并允许同次运行继续采恢复。
                    message = str(error).lower()
                    if not ('timeout' in message or 'timed out' in message
                            or ('frame' in message and 'arrive' in message)):
                        raise
                    stage['frame_timeouts'] += 1
                    save()
                    continue
                frame = result.get_depth_frame()
                if not frame:
                    stage['frame_timeouts'] += 1
                    save()
                    continue
                frame_number = int(frame.get_frame_number())
                frame_timestamp = float(frame.get_timestamp())
                frame_domain = str(frame.get_frame_timestamp_domain())
                if (frame_number <= stage['baseline_frame_number']
                        or (frame_domain == stage['baseline_sdk_timestamp_domain']
                            and stage['baseline_sdk_timestamp_ms'] is not None
                            and frame_timestamp <= stage['baseline_sdk_timestamp_ms'])):
                    stage['discarded_old_frames'] += 1
                    save()
                    continue
                host_ns = time.monotonic_ns()
                raw = np.asanyarray(frame.get_data()).copy()
                if raw.dtype != np.uint16 or raw.shape != (height, width):
                    raise ValueError('当前帧不是请求的 Z16 分辨率')
                filename = f'{len(frames):05d}.png'
                Image.fromarray(raw).save(stage_dir / filename)
                record = {'file': filename, 'frame_number': frame_number,
                          'sdk_timestamp_ms': frame_timestamp if math.isfinite(frame_timestamp) else None,
                          'sdk_timestamp_domain': frame_domain,
                          'host_monotonic_ns': host_ns,
                          'valid_depth_pixels': int(np.count_nonzero((raw != 0) & (raw != 65535)))}
                if color:
                    rgb_frame = result.get_color_frame()
                    if rgb_frame:
                        color_name = f'{len(frames):05d}_d435i_rgb.png'
                        Image.fromarray(np.asanyarray(rgb_frame.get_data()).copy()).save(stage_dir / color_name)
                        record['d435i_rgb_file'] = color_name
                        color_timestamp = float(rgb_frame.get_timestamp())
                        record['d435i_rgb_frame_number'] = int(rgb_frame.get_frame_number())
                        record['d435i_rgb_sdk_timestamp_ms'] = (color_timestamp if math.isfinite(color_timestamp)
                                                                  else None)
                        record['d435i_rgb_sdk_timestamp_domain'] = str(rgb_frame.get_frame_timestamp_domain())
                frames.append(record)
                last_seen_number = frame_number
                last_seen_timestamp = frame_timestamp
                last_seen_domain = frame_domain
                save()
            stage['end_monotonic_ns'] = time.monotonic_ns()
            if frames:
                preview_m = raw.astype(np.float32) * scale
                preview = np.clip((preview_m - 0.3) / 3.7 * 255, 0, 255).astype(np.uint8)
                Image.fromarray(preview).save(stage_dir / 'depth_preview_0p3_4m.png')
            if skip_measurements:
                stage['ruler_clearance_m'] = None
                stage['ruler_source'] = '本轮未量尺，仅记录几何'
                stage['operator_note'] = ''
            else:
                stage['ruler_clearance_m'] = read_ruler_width()
                stage['ruler_source'] = setup['ruler']['source']
                stage['operator_note'] = input('本段摆放备注（可空）：').strip()
            stage['status'] = 'captured' if frames else 'no_frames'
            save()
            active_stage = None
        if manifest['status'] == 'active':
            manifest['status'] = 'completed' if all(s['status'] == 'captured' for s in manifest['stages']) else 'incomplete'
            save()
    except BaseException as error:
        manifest['status'] = 'failed'
        manifest['failure'] = f'{type(error).__name__}: {error}'
        if active_stage is not None:
            active_stage['status'] = 'failed'
            active_stage['end_monotonic_ns'] = time.monotonic_ns()
            active_stage['failure'] = f'{type(error).__name__}: {error}'
        save()
        raise
    finally:
        try:
            if started:
                pipeline.stop()  # 只停止本进程创建的 pipeline。
        except Exception as error:
            manifest['status'] = 'failed'
            manifest['stop_failure'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            save()
    print(f'已保存 {manifest_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', action='store_true', help='显式开启本脚本的深度采集；否则仅预检')
    parser.add_argument('--setup', type=Path, help='固定安装、人体、量具及操作员记录 JSON')
    parser.add_argument('--out', type=Path, help='新建采集目录，不覆盖既有记录')
    parser.add_argument('--serial', help='可选设备序列号')
    parser.add_argument('--seconds', type=float, default=3)
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--with-color', action='store_true', help='同时保存 D435i RGB 参考图，不是 SC0874')
    parser.add_argument('--stages', nargs='+', help='原七段中的不重复子集，按原顺序采集')
    parser.add_argument('--skip-measurements', action='store_true', help='本轮仅记录几何，不提问量具和备注')
    args = parser.parse_args()
    if not args.setup or not args.out:
        parser.error('须提供 --setup 和 --out')
    try:
        stages = select_stages(args.stages)
        setup = load_setup(args.setup, skip_measurements=args.skip_measurements)
    except ValueError as error:
        parser.error(str(error))
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 30:
        parser.error('--seconds 须在 0 到 30 秒之间')
    if args.fps <= 0 or args.width <= 0 or args.height <= 0:
        parser.error('流参数须为正数')
    if not args.start:
        print('预检通过；未导入设备 SDK，未启流。使用 --start 并由操作员逐段输入标签才采集。')
        return
    capture(args.out, setup, args.serial, args.seconds, args.fps, args.width, args.height,
            args.with_color, stages=stages, skip_measurements=args.skip_measurements)


if __name__ == '__main__':
    main()
