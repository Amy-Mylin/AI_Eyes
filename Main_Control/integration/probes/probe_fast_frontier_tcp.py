"""已存原Z16/已知模拟位姿的快停TCP核验；不导入设备，不改产品运行器。"""

import argparse
import asyncio
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('app', 'source', 'profile-calibration', 'ready', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--max-frames', type=int, default=8)
    parser.add_argument('--pace-s', type=float, default=.3)
    parser.add_argument('--drain-s', type=float, default=1.)
    parser.add_argument('--static-ttl-s', type=float, default=10.)
    parser.add_argument('--scene-duration-s', type=float, default=20.)
    args = parser.parse_args()
    spatial = args.app.resolve() / 'Main_Control/spatial_check'
    driver_path = spatial / 'replay_physical_realtime_tcp.py'
    spec = importlib.util.spec_from_file_location('physical_frontier_probe_driver', driver_path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    from fast_unknown_frontier import check

    make_config = driver.make_config
    def trial_config(*items, **options):
        config, depth, color = make_config(*items, **options)
        config['floor_reference']['static_floor_ttl_s'] = args.static_ttl_s
        for key in ('static_free_ttl_s', 'static_structure_ttl_s'):
            config['scene_static_limits'][key] = args.static_ttl_s
        return config, depth, color
    driver.make_config = trial_config

    source_holder = {}
    original_player = driver.ObstacleContractPlayer

    def player(*items, **options):
        source = original_player(*items, **options)
        source_holder['value'] = source
        return source

    driver.ObstacleContractPlayer = player
    original_provider = driver.ClassroomGuidanceProvider
    fast_rows = []

    class ProbeProvider(original_provider):
        def __init__(self, *items, **options):
            super().__init__(*items, **options)
            now_s = time.monotonic()
            self.config['scene_control']['declared_at_s'] = now_s
            self.config['scene_control']['valid_until_s'] = now_s+args.scene_duration_s
            self.probe_snapshot = None
            self.probe_history = []
            self.probe_seq = 0

        def process(self, frame, depth_path, **options):
            self.probe_seq += 1
            seq = self.probe_seq
            observed_ns = options['observed_ns']
            pose = options['pose_override']
            # 归档f3是文件索引；新一轮假采集使用与正常Capture相同的规范身份。
            fast_frame = copy.copy(frame)
            fast_frame.frame_id = f'{frame.session_id}:epoch{options["source_epoch"]}:{seq}'
            fast_pose = {**pose, 'frame_id': fast_frame.frame_id}
            point = (np.asarray(pose['T_anchor_camera']) @
                     np.asarray(frame.calibration['depth_to_color_matrix']))[:3, 3]
            self.probe_history.append((observed_ns, point.copy()))
            self.probe_history = [(stamp, value) for stamp, value in self.probe_history
                                  if 0 <= observed_ns-stamp <= 1_500_000_000]
            snapshot = self.probe_snapshot
            fact = None
            started_ns = time.monotonic_ns()
            # 已知模拟pose在读入本原帧时可用，严格保留本帧500ms；不模拟真实VIO费用。
            if snapshot is not None:
                fact = check(snapshot, fast_frame, fast_pose,
                    epoch=options['source_epoch'], boot_id=options['boot_id'],
                    capture_seq=seq, observed_ns=observed_ns,
                    now_ns=time.monotonic_ns(), pose_valid_until_ns=observed_ns+500_000_000,
                    history=self.probe_history)
            ready_ns = time.monotonic_ns()
            source = source_holder['value']
            requested = False
            if fact and fact.get('status') == 'approaching_unknown':
                source.bind_frame({'unknown_frontier': fact}, options['source_epoch'],
                                  seq, observed_ns)
                try:
                    requested = source.request('unknown_frontier', options['source_epoch'],
                        seq, fact['deadlineNs'], observed_ns=observed_ns)
                finally:
                    source.clear_frame()
            elif fact and fact.get('status') == 'frontier_clear':
                with source.lock:
                    source.completed_independent.pop('unknown_frontier', None)
                if source.active_key and source.active_key[0] == 'unknown_frontier':
                    source.cancel('本帧原证和新位姿前缘已清')
            elif (source.active_key and source.active_key[0] == 'unknown_frontier'
                  and (fact is None or fact.get('status') != 'current_conflict')):
                source.cancel('快前缘来源失效')
            fast_rows.append({'seq': seq, 'source_frame_id': fast_frame.frame_id,
                'archive_source_frame_id': frame.frame_id,
                'sdk_depth_frame_id': frame.depth_frame_id,
                'sdk_rgb_frame_id': frame.rgb_frame_id,
                'png_sha256': sha(Path(depth_path)), 'observed_ns': observed_ns,
                'fast_started_ns': started_ns, 'fast_ready_ns': ready_ns,
                'fast_processing_ms': (ready_ns-started_ns)/1e6,
                'fact': copy.deepcopy(fact), 'request_accepted': requested,
                'snapshot_keys': sorted(snapshot) if snapshot else [],
                'snapshot_binding': ({key: snapshot.get(key) for key in
                    ('session_id', 'source_epoch', 'reference_epoch', 'boot_id',
                     'device_serial', 'depth_intrinsics_sha256', 'color_intrinsics_sha256',
                     'depth_scale_m', 'depth_to_color_matrix', 'observed_ns',
                     'scene_valid_until_s', 'ground_contradiction_bound_m')}
                    if snapshot else None),
                'pose_binding': {key: fast_pose.get(key) for key in
                    ('frame_id', 'session_id', 'stream_id', 'source_epoch',
                     'reference_epoch', 'rgb_frame_id', 'depth_frame_id', 'clock')},
                'map_snapshot': copy.deepcopy(snapshot) if requested or seq <= 5 else None})
            result = super().process(frame, depth_path, **options)
            self.probe_snapshot = result.get('frontier_snapshot')
            return result

    driver.ClassroomGuidanceProvider = ProbeProvider
    args.fixed_ground_query = True
    asyncio.run(driver.run(args))
    (args.output / 'fast_frames.jsonl').write_text(''.join(
        json.dumps(row, ensure_ascii=False)+'\n' for row in fast_rows), encoding='utf8')
    provenance = {'mode': 'saved physical synthetic Z16, known synthetic pose, real NX monotonic/TCP',
        'actual_pose_worker_included': False, 'camera_opened': False,
        'sound_device_opened': False,
        'static_ttl_s': args.static_ttl_s, 'scene_duration_s': args.scene_duration_s,
        'driver_sha256': sha(driver_path), 'probe_sha256': sha(Path(__file__)),
        'fast_source_sha256': sha(spatial/'contract_candidate/fast_unknown_frontier.py'),
        'provider_sha256': sha(spatial/'contract_candidate/classroom_guidance_provider.py'),
        'producer_sha256': sha(spatial/'contract_candidate/producer.py')}
    (args.output / 'fast_probe_provenance.json').write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({'fast_rows': len(fast_rows), 'requested': sum(
        bool(row['request_accepted']) for row in fast_rows)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
