"""统一传感器入口：逐帧 NDJSON 输出或保存标准记录。"""
import argparse
import copy
import json
import sys
from pathlib import Path

try:
    from .input import DoorDepthReplay, FramePacket, RealSenseInput, RecordedReplay, RecordWriter, ReplayClock, SceneCaptureReplay, SharedInput
except ImportError:
    from input import DoorDepthReplay, FramePacket, RealSenseInput, RecordedReplay, RecordWriter, ReplayClock, SceneCaptureReplay, SharedInput


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', type=Path, help='Scene_Capture 批次目录')
    p.add_argument('--recorded', type=Path, help='标准记录目录')
    p.add_argument('--door-depth', type=Path, help='盒端门实验稀疏深度样本目录')
    p.add_argument('--live', action='store_true', help='显式启动 D435i')
    p.add_argument('--motion', action='store_true', help='仅对实时 D435i 尝试开启 IMU')
    p.add_argument('--serial')
    p.add_argument('--verified-calibration', type=Path)
    p.add_argument('--write-record', type=Path)
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    if sum((bool(a.scene), bool(a.recorded), bool(a.door_depth), a.live)) != 1:
        p.error('必须且只能选一种来源')
    if a.scene:
        source = SceneCaptureReplay(a.scene, verified_calibration=a.verified_calibration)
    elif a.recorded:
        source = RecordedReplay(a.recorded)
    elif a.door_depth:
        source = DoorDepthReplay(a.door_depth)
    else:
        source = RealSenseInput(serial=a.serial, motion=a.motion)
    if not a.live:
        clock = ReplayClock()
        upstream = source
        def replay_packets():
            previous_session = None
            for packet in upstream:
                stamps = packet.meta['timestamps']
                source_ms = (stamps.get('depth_pair_ms') if stamps.get('pair_basis') == 'host_arrival'
                             else stamps.get('depth_ms'))
                if previous_session is not None and previous_session != packet.meta['session_id']:
                    clock.seek(source_ms if source_ms is not None else 0)
                previous_session = packet.meta['session_id']
                if source_ms is None:
                    meta = copy.deepcopy(packet.meta)
                    meta['replay_clock'] = {'epoch': clock.epoch,
                                            'status': 'unavailable_missing_source_time'}
                    yield FramePacket(meta, packet.rgb_bgr, packet.depth_z16)
                else:
                    yield clock.observe(packet)
        source = replay_packets()
    raw_iterator = iter(source)
    if a.limit is not None:
        from itertools import islice
        source = islice(raw_iterator, a.limit)
    else:
        source = raw_iterator
    writer = RecordWriter(a.write_record) if a.write_record else None
    bus = SharedInput(source)
    bus.subscribe(lambda packet: print(json.dumps(packet.meta, ensure_ascii=False, allow_nan=False), flush=True))
    if writer:
        bus.subscribe(writer.write)
    try:
        print(json.dumps(bus.run(), ensure_ascii=False), file=sys.stderr)
    finally:
        if hasattr(raw_iterator, 'close'):
            raw_iterator.close()
        if writer:
            writer.close()


if __name__ == '__main__':
    main()
