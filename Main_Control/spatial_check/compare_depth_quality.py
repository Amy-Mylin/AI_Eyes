"""固定宽位的两档发射功率对照，显式启动，结束后恢复原值。"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from capture import intrinsics_record


def wait_for_exposure(pipe, rs):
    """等待不同深度帧的曝光稳定，避免把开机适应过程计入正式对照。"""
    key = rs.frame_metadata_value.actual_exposure
    previous_frame = None
    history = []
    observations = []
    started = time.monotonic()
    deadline = started + 8
    fresh_count = 0
    while time.monotonic() < deadline:
        group = pipe.wait_for_frames(3000)
        depth = group.get_depth_frame()
        if not depth or depth.get_frame_number() == previous_frame:
            continue
        if previous_frame is not None and depth.get_frame_number() < previous_frame:
            history.clear()
            fresh_count = 0
        previous_frame = depth.get_frame_number()
        if not depth.supports_frame_metadata(key):
            raise RuntimeError('无法取得逐帧曝光，未开始正式对照')
        value = depth.get_frame_metadata(key)
        observations.append(dict(sdkFrame=previous_frame, actual_exposure=value))
        history.append(value)
        fresh_count += 1
        history = history[-5:]
        if (fresh_count >= 30 and time.monotonic() - started >= 2
                and len(history) == 5 and min(history) > 0 and max(history) <= 1.05 * min(history)):
            return observations
    raise RuntimeError('曝光在8秒内未稳定，未开始正式对照')


def run(start, with_infrared=False, original_only=False):
    import pyrealsense2 as rs
    device = next((d for d in rs.context().query_devices()
                   if d.get_info(rs.camera_info.serial_number) == '045322072127'), None)
    if device is None:
        raise RuntimeError('D435i未连接')
    sensor = device.first_depth_sensor()
    option = rs.option.laser_power
    original = sensor.get_option(option)
    maximum = sensor.get_option_range(option).max
    if not start:
        print(json.dumps(dict(ready=True, originalPower=original, comparisonPower=maximum,
                              streamStarted=False)))
        return
    if not original_only and original == maximum:
        raise RuntimeError('当前已是最高档，两档条件相同，需重新选择对照条件')
    out = Path('/home/mylin/Desktop/Eyes/spatial_check/results') / (
        'depth_quality_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    out.mkdir(exist_ok=False)
    report = dict(status='starting', originalPower=original, comparisonPower=maximum,
                  powerRestored=False, cameraStopped=False, phases=[],
                  source='固定宽位的实机参数对照，地面和整段通行另行核对')
    pipe = rs.pipeline()
    active = False
    changed = False
    try:
        config = rs.config()
        config.enable_device('045322072127')
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 15)
        if with_infrared:
            for index in (1, 2):
                config.enable_stream(rs.stream.infrared, index, 640, 480, rs.format.y8, 15)
        profile = pipe.start(config)
        active = True
        sensor = profile.get_device().first_depth_sensor()
        report['scale_m'] = sensor.get_depth_scale()
        report['intrinsics'] = intrinsics_record(profile.get_stream(rs.stream.depth))
        report['currentOptions'] = {
            name: sensor.get_option(getattr(rs.option, name))
            for name in ('emitter_enabled', 'enable_auto_exposure', 'exposure', 'gain', 'visual_preset')
            if sensor.supports(getattr(rs.option, name))}
        phases = [('original', original)]
        if not original_only:
            phases.append(('higher', maximum))
        for name, power in phases:
            changed = True
            sensor.set_option(option, power)
            phase = dict(name=name, power=sensor.get_option(option), frames=[], warmup=[])
            report['phases'].append(phase)
            phase['warmup'] = wait_for_exposure(pipe, rs)
            for index in range(15):
                frames = pipe.wait_for_frames(3000)
                dep, rgb = frames.get_depth_frame(), frames.get_color_frame()
                if not dep or not rgb:
                    raise RuntimeError('彩深组不完整')
                raw = np.asanyarray(dep.get_data()).copy()
                tag = f'{phase["name"]}_{index:03d}'
                Image.fromarray(raw).save(out / (tag + '.png'))
                Image.fromarray(np.asanyarray(rgb.get_data()).copy()).save(out / (tag + '_rgb.png'))
                patch = raw[80:310, 280:368]
                meters = patch.astype(float) * report['scale_m']
                usable = (patch != 65535) & (meters > .1) & (meters < 8)
                row = dict(file=tag + '.png', rgb=tag + '_rgb.png',
                    sdkFrame=dep.get_frame_number(), colorFrame=rgb.get_frame_number(),
                    observedNs=time.monotonic_ns(), sdkDepthMs=dep.get_timestamp(),
                    sdkColorMs=rgb.get_timestamp(), upperWindowValidFraction=float(usable.mean()))
                row['depthMetadata'] = {}
                for metadata_name in ('actual_exposure', 'gain_level', 'auto_exposure', 'frame_laser_power'):
                    key = getattr(rs.frame_metadata_value, metadata_name, None)
                    if key is not None and dep.supports_frame_metadata(key):
                        row['depthMetadata'][metadata_name] = dep.get_frame_metadata(key)
                if with_infrared:
                    row['infrared'] = []
                    for index in (1, 2):
                        ir = frames.get_infrared_frame(index)
                        if not ir:
                            raise RuntimeError('左右红外帧不完整')
                        ir_name = f'{tag}_ir{index}.png'
                        Image.fromarray(np.asanyarray(ir.get_data()).copy()).save(out / ir_name)
                        row['infrared'].append(dict(file=ir_name, sdkFrame=ir.get_frame_number(),
                            sdkTimestampMs=ir.get_timestamp()))
                phase['frames'].append(row)
        report['status'] = 'completed'
    except BaseException as error:
        report['status'] = 'failed'
        report['failure'] = str(error)
        raise
    finally:
        try:
            if changed:
                sensor.set_option(option, original)
            report['powerRestored'] = sensor.get_option(option) == original
        except Exception as error:
            report['restoreError'] = str(error)
        finally:
            try:
                if active:
                    pipe.stop()
                report['cameraStopped'] = True
            finally:
                (out / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), 'utf8')
                print(str(out), flush=True)
        if not report['powerRestored']:
            raise RuntimeError('原发射功率恢复失败，请查看本轮结果')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', action='store_true')
    parser.add_argument('--with-infrared', action='store_true')
    parser.add_argument('--original-only', action='store_true', help='只记录当前功率档，用于比较场景')
    args = parser.parse_args()
    run(args.start, args.with_infrared, args.original_only)
