"""保存物理合成Z16在当前mono重新观察，走Provider→控制器→唯一私有静音TCP。"""

import argparse
import asyncio
import copy
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'contract_candidate'))
sys.path.insert(0, str(HERE.parent / 'route_navigation'))
sys.path.insert(0, str(HERE.parent / 'guidance_control'))
from classroom_guidance_provider import ClassroomGuidanceProvider
from connected_bypass_candidate import ConnectedBypassCandidate
from control import GuidanceControl
from navigation import Frame
from nuo_client import NuoClient
from policy import GuidancePolicy
from producer import CandidateCoordinator, ObstacleContractPlayer
from replay_provider_physical import make_config, fixed_ground_config, profile_intrinsics, sha
from connected_bypass_candidate import intrinsics_fingerprint


def envelope(typ, *, instance, session, clock_id, data, when_ms=None):
    when_ms = time.monotonic_ns() // 1_000_000 if when_ms is None else when_ms
    return {'schema_version': 'interaction.v0.1', 'type': typ,
            'message_id': f'{instance}-{typ}-{uuid.uuid4().hex[:10]}',
            'request_id': f'{instance}-{typ}-{uuid.uuid4().hex[:10]}',
            'session_id': session, 'timestamp_mono_ms': when_ms,
            'deadline_mono_ms': when_ms + 300,
            'clock_id': clock_id, 'evidence_mode': 'synthetic',
            'producer': {'role': 'test_fixture', 'instance_id': instance},
            'data': data}


async def run(args):
    source_dir = args.source.resolve()
    records = [json.loads(line) for line in (source_dir / 'frames.jsonl').open(encoding='utf-8')]
    if args.max_frames:
        records = records[:args.max_frames]
    if not records:
        raise ValueError('原Z16记录为空')
    ready = json.loads(args.ready.read_text(encoding='utf-8'))
    host = ready.get('host', '127.0.0.1')
    port = int(ready.get('port', 0))
    clock_id = ready.get('clock_id', ready.get('clockId'))
    if host != '127.0.0.1' or not 0 < port < 65536 or not clock_id:
        raise ValueError('只允许本机显式私有静音TCP端点')
    synthetic_memory_stop = (ready.get('stop_kind') == 'synthetic_memory_verified'
        and ready.get('evidence_mode') == 'synthetic'
        and ready.get('sink') == 'timed_memory_actual_published_pcm'
        and ready.get('sound_device_opened') is False
        and ready.get('microphone_opened') is False)
    profile = json.loads(args.profile_calibration.read_text(encoding='utf-8'))
    config, depth_intr, color_intr = make_config(records[0], profile, source_dir,
                                                 normal_scope=True)
    if args.fixed_ground_query:
        fixed_ground_config(config)
    anchor_ground = np.asarray(config['floor_reference']['T_anchor_ground'], dtype=float)
    session_began_s = time.monotonic()
    # 受控合成场景在本次软件会话重新声明；原PNG的逐帧500ms期限仍从当前观察开始。
    config['center_bound']['valid_until_s'] = session_began_s + 60.
    config['scene_control']['declared_at_s'] = session_began_s - 1.
    config['scene_control']['valid_until_s'] = session_began_s + 60.
    session = records[0]['spec']['session_id']
    instance = f'physical-rt-{uuid.uuid4().hex[:8]}'
    source = ObstacleContractPlayer(session=session, producer_id=instance,
                                    clock_id=clock_id, evidence_mode='synthetic')
    source.epoch = 1
    control = GuidanceControl(instance_id=instance, fixture_mode=True)
    coordinator = None
    received = []

    async def receipt(message):
        received.append(copy.deepcopy(message))
        await coordinator.on_receipt(message)

    client = NuoClient(host, port, instance_id=instance, clock_id=clock_id,
                       evidence_mode='synthetic', guidance_refresh=True,
                       on_receipt=receipt,
                       allow_synthetic_memory_stop=synthetic_memory_stop)
    coordinator = CandidateCoordinator(source, control, client)
    emitted = []
    original_publish = client.publish
    async def tracked_publish(rows):
        for item in rows:
            if item.get('type') in ('guidance.event', 'output.cancel'):
                emitted.append({'accepted_at_mono_ns': time.monotonic_ns(),
                                'message': copy.deepcopy(item)})
        await original_publish(rows)
    client.publish = tracked_publish
    policy_probe = GuidancePolicy()
    provider = ClassroomGuidanceProvider(config)
    calibration = {'session_id': session, 'device_serial': profile['serial'],
        'depth': depth_intr, 'color': color_intr,
        'depth_to_color_matrix': records[0]['spec']['rgb_from_depth']['matrix'],
        'depth_scale_m': profile['depth_scale_m'],
        'depth_intrinsics_sha256': intrinsics_fingerprint(depth_intr),
        'color_intrinsics_sha256': intrinsics_fingerprint(color_intr)}
    processed = []
    done = asyncio.Event()
    source_ready = asyncio.Event()

    async def pump_loop():
        while not done.is_set():
            await coordinator.pump()
            await coordinator.tick()
            try:
                await asyncio.wait_for(source_ready.wait(), timeout=.01)
                source_ready.clear()
            except asyncio.TimeoutError:
                pass
        await coordinator.pump()
        await coordinator.tick()

    pump_task = None
    began = time.monotonic_ns()
    try:
        await coordinator.connect_output()
        # coordinator会覆写on_receipt；恢复只读审计包装并照常交其入队。
        client.on_receipt = receipt
        await coordinator.pump()
        if not control.output_connected or not control.output_guidance_refresh:
            raise RuntimeError('私有输出未协商播放/refresh能力')
        now_ms = time.monotonic_ns() // 1_000_000
        started = await coordinator.handle(envelope('control.intent', instance=instance,
            session=session, clock_id=clock_id, when_ms=now_ms,
            data={'action': 'start_guidance', 'utterance_id': f'{instance}-start',
                  'source_kind': 'synthetic_fixture', 'asr_stage': 'final',
                  'final_transcript': '开始引导', 'user_confirmed': True,
                  'target_ref': {'kind': 'local'}}))
        if not any(row.get('type') == 'control.result' and row.get('data', {}).get('accepted')
                   for row in started):
            raise RuntimeError('合成开始意图未接受')
        pump_task = asyncio.create_task(pump_loop())
        next_due = time.monotonic()
        for index, record in enumerate(records):
            due = next_due + index * args.pace_s
            if time.monotonic() < due:
                await asyncio.sleep(due - time.monotonic())
            observed_ns = time.monotonic_ns()  # 原PNG进入本轮处理前的真实新观察时刻。
            path = source_dir / record['png']
            if sha(path) != record['png_sha256']:
                raise ValueError('原PNG SHA不匹配')
            raw = np.asarray(Image.open(path), dtype=np.uint16)
            old_spec, pose = record['spec'], record['pose']
            current_ground = (np.linalg.inv(anchor_ground) @
                np.asarray(pose['T_anchor_camera'], dtype=float) @
                np.asarray(old_spec['rgb_from_depth']['matrix'], dtype=float))
            frame = Frame(source_capture=old_spec['source_capture'], run_id='physical-rt-run',
                session_id=session, stream_id=old_spec['stream_id'],
                frame_id=old_spec['source_frame_id'],
                rgb_frame_id=pose['rgb_frame_id'], depth_frame_id=pose['depth_frame_id'],
                rgb_timestamp_ms=pose['rgb_timestamp_ms'],
                depth_timestamp_ms=old_spec['sdk_timestamp_ms'],
                clock=old_spec['sdk_timestamp_domain'],
                depth_clock=old_spec['sdk_timestamp_domain'],
                rgb=np.zeros((480, 640, 3), dtype=np.uint8), depth=raw,
                calibration={**calibration,
                    'synthetic_current_ground_matrix': (
                        current_ground.tolist() if args.fixed_ground_query else
                        old_spec['camera_to_world']['matrix']),
                    'synthetic_fixed_ground_query': args.fixed_ground_query})
            now_ns = time.monotonic_ns()
            result = await asyncio.to_thread(provider.process, frame, path,
                observed_ns=observed_ns, now_ns=now_ns,
                boot_id=old_spec['boot_id'], source_epoch=1,
                bridge={}, clock_id=clock_id, fixture=True, pose_override=pose)
            finished_ns = time.monotonic_ns()
            deadline_ns = observed_ns + 500_000_000
            row = {'seq': record['seq'], 'png_sha256': record['png_sha256'],
                   'observed_ns': observed_ns, 'finished_ns': finished_ns,
                   'task_snapshot': result.get('task_snapshot'),
                   'processing_ms': round((finished_ns - observed_ns) / 1e6, 3),
                   'remaining_ms': round((deadline_ns - finished_ns) / 1e6, 3),
                   'bypass_status': result['bypass']['status'],
                   'forward_blocked': result['policy_fact']['forward_blocked'],
                   'authorization': result['policy_fact']['authorization'],
                   'published': False, 'dropped_expired': False,
                   'missing': result['missing'][:3]}
            if finished_ns >= deadline_ns:
                row['dropped_expired'] = True
                source.queue.put_nowait({'type': 'guidance.policy_revoke',
                    'session_id': session, 'source_epoch': 1,
                    'timestamp_mono_ms': finished_ns // 1_000_000,
                    'reason': 'synthetic_current_frame_expired'})
                source_ready.set()
            else:
                fact = {**result['policy_fact'],
                    'deadline_clock_domain': 'host_monotonic_same_boot',
                    'bypass': {**result['policy_fact']['bypass'],
                               'deadline_clock_domain': 'host_monotonic_same_boot'}}
                row['fact_snapshot'] = fact
                message = envelope('guidance.policy_evidence', instance=instance,
                    session=session, clock_id=clock_id, when_ms=finished_ns // 1_000_000,
                    data={'fact': fact})
                message['deadline_mono_ms'] = deadline_ns // 1_000_000
                source.queue.put_nowait(message)
                source_ready.set()
                row['published'] = True
                decision = policy_probe.observe(fact, time.monotonic_ns() // 1_000_000,
                                                fixture=True)
                row['independent_policy_probe'] = {
                    key: decision.get(key) for key in ('kind', 'text', 'key',
                                                       'valid_until_mono_ms')}
            processed.append(row)
        await asyncio.sleep(args.drain_s)
    finally:
        done.set()
        source_ready.set()
        if pump_task is not None:
            await pump_task
        await client.close()
        source.close()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'frames.jsonl').write_text('\n'.join(
        json.dumps(row, ensure_ascii=False) for row in processed) + '\n', encoding='utf-8')
    (args.output / 'guidance.jsonl').write_text('\n'.join(
        json.dumps(row, ensure_ascii=False) for row in emitted) + '\n', encoding='utf-8')
    (args.output / 'outputs.jsonl').write_text('\n'.join(
        json.dumps(row, ensure_ascii=False) for row in coordinator.outputs) + '\n',
        encoding='utf-8')
    (args.output / 'receipts.jsonl').write_text('\n'.join(
        json.dumps(row, ensure_ascii=False) for row in received) + '\n',
        encoding='utf-8')
    summary = {'schema': 'physical-synthetic-current-mono-tcp.v1',
        'mode': 'synthetic_saved_unique_png_reobserved_at_current_monotonic',
        'source_frames_sha256': sha(source_dir / 'frames.jsonl'),
        'fixed_ground_query': args.fixed_ground_query,
        'synthetic_memory_stop_adapter': synthetic_memory_stop,
        'provider_sha256': sha(HERE / 'contract_candidate/classroom_guidance_provider.py'),
        'candidate_sha256': sha(HERE / 'connected_bypass_candidate.py'),
        'endpoint': {'host': host, 'port': port, 'clock_id': clock_id},
        'frames': len(processed), 'published': sum(row['published'] for row in processed),
        'dropped_expired': sum(row['dropped_expired'] for row in processed),
        'first_guidance': next((item for item in emitted
                                if item['message'].get('type') == 'guidance.event'), None),
        'guidance_events': sum(row.get('type') == 'guidance.event'
                               for row in (item['message'] for item in emitted)),
        'cancel_events': sum(row.get('type') == 'output.cancel'
                             for row in (item['message'] for item in emitted)),
        'playback_states': [row.get('data', {}).get('state')
                            for row in received
                            if row.get('type') == 'playback.status'],
        'delivery_errors': list(coordinator.delivery_errors),
        'source_queue_left': source.queue.qsize(),
        'control_mode': control.mode,
        'control_policy_active': control.policy_active,
        'control_evidence_producer': control.evidence_producer,
        'control_current_event_id': control.current_event_id,
        'run_wall_s': round((time.monotonic_ns() - began) / 1e9, 3),
        'limit': '保存唯一合成PNG逐帧在当前mono重观察；无真实相机/实际耳机。pose来自明示模拟世界，未包括VIO。'}
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                               encoding='utf-8')
    print(json.dumps({key: summary[key] for key in
                      ('frames', 'published', 'dropped_expired', 'guidance_events',
                       'cancel_events', 'playback_states', 'delivery_errors', 'run_wall_s')},
                     ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--profile-calibration', required=True, type=Path)
    parser.add_argument('--ready', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--pace-s', type=float, default=.3)
    parser.add_argument('--fixed-ground-query', action='store_true')
    parser.add_argument('--drain-s', type=float, default=3.0)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == '__main__':
    main()
