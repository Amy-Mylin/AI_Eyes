"""已存 RGB/Z16 原帧到私有 Nuo 合同端的隔离软件入口，不打开采集或音频设备。"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid
from unittest.mock import patch

import cv2
import numpy as np

from producer import CandidateCoordinator, ObstacleContractPlayer, make_candidate_runtime


DEFAULT_RELEASE = Path('/home/mylin/Desktop/Eyes/spatial_check/releases/'
                       'ground_alert_candidate_20261114/Main_Control/spatial_check')


class RecordingCoordinator(CandidateCoordinator):
    """短回放保留完整合同事件，避免高频状态覆盖环形运行审计。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.event_audit = []
        self.receipt_audit = []

    async def handle(self, message):
        outputs = await super().handle(message)
        self.event_audit.extend(x for x in outputs if x.get('type') in
                                ('guidance.event', 'output.cancel'))
        return outputs

    async def _withdraw(self, message):
        outputs = await super()._withdraw(message)
        self.event_audit.extend(x for x in outputs if x.get('type') in
                                ('guidance.event', 'output.cancel'))
        return outputs

    async def on_receipt(self, message):
        self.receipt_audit.append(message)
        await super().on_receipt(message)


async def wait_control_ack(coordinator, control, event, *, max_wait_s=2.5):
    """只等本条控制确认的原始终态回执，不把连接或入队当完播。"""
    if event is None:
        return {'state': 'not_emitted', 'verified': False, 'eventId': None,
                'waitedMs': 0}
    event_id = event['data']['event_id']
    deadline_ms = event['data']['valid_until_mono_ms']
    started_ns = time.monotonic_ns()
    saw_unverified_terminal = False
    while time.monotonic_ns() - started_ns < max_wait_s * 1e9:
        for receipt in coordinator.receipt_audit:
            if receipt.get('type') != 'playback.status':
                continue
            data = receipt.get('data') or {}
            if data.get('source_event_id') != event_id or data.get('state') not in (
                    'completed', 'cancelled', 'failed', 'dropped_stale'):
                continue
            # 接收回调先写审计再入队；控制器可能尚未消费这条原始终态。
            await coordinator.pump()
            key = f"{event_id}:{data.get('utterance_id')}:{data.get('segment_index')}"
            accepted = control.playback.get(key, {}).get('state') == data['state']
            if not accepted:
                saw_unverified_terminal = True
                continue
            verified = (accepted and data['state'] == 'completed' and
                        control.events.get(event_id, {}).get('terminal_confirmed') is True)
            return {'state': data['state'],
                    'verified': verified, 'eventId': event_id,
                    'waitedMs': round((time.monotonic_ns() - started_ns) / 1e6, 1)}
        if time.monotonic_ns() // 1_000_000 >= deadline_ms:
            break
        await asyncio.sleep(.01)
    return {'state': 'receipt_unverified' if saw_unverified_terminal else 'expired_without_terminal',
            'verified': False,
            'eventId': event_id,
            'waitedMs': round((time.monotonic_ns() - started_ns) / 1e6, 1)}


def hash_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_capture(capture, first, last):
    source_meta = None
    frames = {}
    event_file = capture / 'events.jsonl'
    with event_file.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            if row.get('kind') == 'source':
                source_meta = row
            elif row.get('kind') == 'observation' and first <= row.get('seq', -1) <= last:
                frames[row['seq']] = row
    if source_meta is None or len(frames) != last - first + 1:
        raise ValueError('原会话来源或连续观察记录不完整')
    for seq in range(first, last + 1):
        if not (capture / f'{seq:06d}.png').is_file() or not (capture / f'{seq:06d}.jpg').is_file():
            raise ValueError(f'原始彩深缺失：{seq}')
    return source_meta, frames, hash_file(event_file)


def prior_from_original(old, mapped_observed_ns):
    gap = old.get('gapEvidence')
    old_near = gap and gap.get('reason') == 'near_ground'
    candidate = None if old_near else copy.deepcopy(old.get('candidate'))
    if (isinstance(candidate, dict) and
            candidate.get('observed_ns') == old['observedNs'] and
            type(candidate.get('valid_until_ns')) is int):
        delta = mapped_observed_ns - old['observedNs']
        candidate['observed_ns'] = mapped_observed_ns
        candidate['valid_until_ns'] += delta
    return {'state': 'unknown' if old_near else old['state'],
            'candidate': candidate,
            'gap_evidence': None if old_near else gap,
            'metrics': old.get('metrics'),
            'text': '当前空间未确认' if old_near else old['text']}


def read_and_observe(runtime, capture, old, seq, mapped_observed_ns):
    raw = cv2.imread(str(capture / f'{seq:06d}.png'), cv2.IMREAD_UNCHANGED)
    color = cv2.imread(str(capture / f'{seq:06d}.jpg'), cv2.IMREAD_COLOR)
    if (raw is None or color is None or raw.dtype != np.uint16
            or raw.shape != (480, 640) or color.shape[:2] != (480, 640)):
        raise ValueError(f'原始图像格式无效：{seq}')
    result = runtime.observe(raw, color, prior_from_original(old, mapped_observed_ns), seq=seq,
                             observed_ns=mapped_observed_ns,
                             sdk_frame=old['original']['depthFrame'])
    if not result['stopRequired'] or result['footSpaceConfirmed']:
        raise AssertionError(f'错误通行许可：{seq}')
    return {'seq': seq, 'originalObservedNs': old['observedNs'],
            'originalEmittedNs': old['emittedNs'],
            'mappedObservedNs': mapped_observed_ns,
            'depthFrame': old['original']['depthFrame'],
            'nearGround': (result.get('nearGround') or {}).get('status', 'unknown'),
            'stopRequired': result['stopRequired'],
            'footSpaceConfirmed': result['footSpaceConfirmed']}


async def run(args):
    release = args.release.resolve()
    sys.path.insert(0, str(release))
    import recovery_runtime
    from near_ground import TRIAL_PROFILE
    from replay_ground_recovery import ForbiddenDevice, UnsupportedRetry
    guidance_dir = args.guidance_dir.resolve()
    sys.path.insert(0, str(guidance_dir))
    from control import GuidanceControl
    from nuo_client import NuoClient

    first, last = (int(value) for value in args.range.split(':'))
    if first < 0 or last < first:
        raise ValueError('帧区间无效')
    capture = args.capture.resolve()
    source_meta, frames, event_hash = load_capture(capture, first, last)
    host, port_text = args.endpoint.rsplit(':', 1)
    port = int(port_text)
    if not host or not 0 < port < 65536:
        raise ValueError('私有端点无效')

    instance_id = f'ground-replay-{uuid.uuid4().hex[:10]}'
    source = ObstacleContractPlayer(session=source_meta['session'],
        producer_id=instance_id, clock_id=args.clock_id, evidence_mode='synthetic')
    control = GuidanceControl(instance_id=instance_id, fixture_mode=True)
    client = NuoClient(host, port, instance_id=instance_id, clock_id=args.clock_id,
                       evidence_mode='synthetic', guidance_refresh=True,
                       on_receipt=lambda _message: asyncio.sleep(0))
    coordinator = RecordingCoordinator(source, control, client)
    runtime_rows = []
    internal_rows = []
    skipped = []
    run_started_ns = time.monotonic_ns()

    async def pump_loop(done):
        while not done.is_set():
            await coordinator.pump()
            await coordinator.tick()
            await asyncio.sleep(.01)
        await coordinator.pump()
        await coordinator.tick()

    pump_done = asyncio.Event()
    pump_task = None
    runtime = None
    try:
        await coordinator.connect_output()
        await coordinator.pump()
        if not control.output_connected or not control.output_guidance_refresh:
            raise RuntimeError('私有输出未协商 guidance_refresh')
        now_ms = time.monotonic_ns() // 1_000_000
        started = await coordinator.handle({
            'schema_version': 'interaction.v0.1', 'type': 'control.intent',
            'message_id': f'{instance_id}-start', 'request_id': f'{instance_id}-start',
            'session_id': source_meta['session'], 'timestamp_mono_ms': now_ms,
            'deadline_mono_ms': now_ms + 100, 'clock_id': args.clock_id,
            'evidence_mode': 'synthetic',
            'producer': {'role': 'test_fixture', 'instance_id': f'{instance_id}-user'},
            'data': {'action': 'start_guidance', 'utterance_id': f'{instance_id}-button',
                     'source_kind': 'synthetic_fixture', 'asr_stage': 'final',
                     'final_transcript': '开始引导', 'user_confirmed': True,
                     'target_ref': {'kind': 'local'}},
        })
        start_result = next(x for x in started if x['type'] == 'control.result')
        if (not start_result['data']['accepted'] or control.mode != 'active_local'
                or not control.local_observing
                or any(x['type'] == 'guidance.event' for x in started)):
            raise AssertionError('未进入安全局部观察')
        with patch.object(recovery_runtime, 'AutoReobserveSession', UnsupportedRetry):
            runtime = make_candidate_runtime(sensor=ForbiddenDevice(), rs=ForbiddenDevice(),
                intrinsics=source_meta['depthIntrinsics'], scale=source_meta['depthScaleM'],
                session=source_meta['session'], epoch=source_meta['sourceEpoch'],
                record=internal_rows.append, ground_profile=dict(TRIAL_PROFILE), source=source)
            coordinator.runtime = runtime
            anchor_ns = time.monotonic_ns() + 150_000_000
            original_anchor_ns = frames[first]['observedNs']
            mapped = {}
            for seq, old in frames.items():
                delta_ns = old['observedNs'] - original_anchor_ns
                mapped_observed_ns = anchor_ns + delta_ns
                mapped_emitted_ns = mapped_observed_ns + (old['emittedNs'] - old['observedNs'])
                mapped[seq] = (mapped_observed_ns, mapped_emitted_ns)
            pump_task = asyncio.create_task(pump_loop(pump_done))
            seq = first
            while seq <= last:
                now_ns = time.monotonic_ns()
                due_ns = mapped[seq][1]
                if now_ns < due_ns:
                    await asyncio.sleep(min((due_ns - now_ns) / 1e9, .02))
                    continue
                latest = seq
                while latest < last and mapped[latest + 1][1] <= now_ns:
                    latest += 1
                if latest > seq:
                    skipped.extend(range(seq, latest))
                seq = latest
                row = await asyncio.to_thread(read_and_observe, runtime, capture,
                    frames[seq], seq, mapped[seq][0])
                runtime_rows.append(row)
                seq += 1
            runtime.close()
            await coordinator.pump()
            await asyncio.sleep(.05)
            await coordinator.pump()
            now_ms = time.monotonic_ns() // 1_000_000
            ended = await coordinator.handle({
                'schema_version': 'interaction.v0.1', 'type': 'control.intent',
                'message_id': f'{instance_id}-end', 'request_id': f'{instance_id}-end',
                'session_id': source_meta['session'], 'timestamp_mono_ms': now_ms,
                'deadline_mono_ms': now_ms + 100, 'clock_id': args.clock_id,
                'evidence_mode': 'synthetic',
                'producer': {'role': 'test_fixture', 'instance_id': f'{instance_id}-user'},
                'data': {'action': 'end_guidance', 'utterance_id': f'{instance_id}-end-button',
                         'source_kind': 'synthetic_fixture', 'asr_stage': 'final',
                         'final_transcript': '结束', 'user_confirmed': True},
            })
            end_result = next(x for x in ended if x['type'] == 'control.result')
            end_event = next((x for x in ended if x['type'] == 'guidance.event'
                              and x['data']['priority'] == 'information'
                              and x['data']['text'] == '已结束。'), None)
            end_ack = await wait_control_ack(coordinator, control, end_event)
    finally:
        if runtime is not None:
            runtime.close()
        pump_done.set()
        if pump_task is not None:
            await pump_task
        await client.close()
        await coordinator.pump()

    outputs = coordinator.event_audit
    guidance = [x for x in outputs if x.get('type') == 'guidance.event'
                and x['data']['priority'] == 'emergency']
    cancels = [x for x in outputs if x.get('type') == 'output.cancel']
    state_counts = Counter(x['nearGround'] for x in runtime_rows)
    playback_states = Counter((x.get('data') or {}).get('state') for x in
        coordinator.receipt_audit if x.get('type') == 'playback.status')
    risk_event_id = guidance[0]['data']['event_id'] if guidance else None
    risk_playback_states = Counter((x.get('data') or {}).get('state') for x in
        coordinator.receipt_audit if x.get('type') == 'playback.status' and
        (x.get('data') or {}).get('source_event_id') == risk_event_id)
    result = {
        'schema': 'saved-rgbd-to-nuo-private.v1', 'mode': 'offline_wall_clock',
        'evidence_mode': 'synthetic', 'actualAudioPlayed': False,
        'captureSession': source_meta['session'], 'sourceEpoch': source_meta['sourceEpoch'],
        'frameRange': [first, last], 'originalEventsSha256': event_hash,
        'releaseRecoverySha256': hash_file(release / 'recovery_runtime.py'),
        'releaseNearGroundSha256': hash_file(release / 'near_ground.py'),
        'runnerSha256': hash_file(Path(__file__)),
        'sourceSha256': hash_file(Path(__file__).parent / 'producer.py'),
        'endpoint': {'host': host, 'port': port, 'clockId': args.clock_id},
        'startResult': start_result['data'], 'endResult': end_result['data'],
        'attemptedFrames': len(runtime_rows), 'skippedFrames': skipped,
        'statusCounts': dict(state_counts), 'rows': runtime_rows,
        'firstRisk': guidance[0] if guidance else None,
        'initialRiskEvents': len([x for x in guidance if not x['data'].get('refresh')]),
        'refreshEvents': len([x for x in guidance if x['data'].get('refresh') is True]),
        'cancelRequests': [{'requestId': x.get('request_id'),
                            'targetEventId': x['data']['target_event_id']}
                           for x in cancels],
        'playback': control.playback, 'dangerDelivery': control.danger_delivery,
        'playbackReceiptStates': dict(playback_states),
        'riskPlaybackReceiptStates': dict(risk_playback_states),
        'controlAcknowledgements': [{'action': 'end_guidance', 'text': '已结束。',
                                     **end_ack}],
        'receiptAudit': coordinator.receipt_audit,
        'outputStop': control.output_stop,
        'completedRiskIds': sorted(runtime.completed_risk_ids),
        'deliveryLog': client.delivery_log,
        'deliveryErrors': list(coordinator.delivery_errors),
        'sourceDropped': source.dropped,
        'runSeconds': round((time.monotonic_ns() - run_started_ns) / 1e9, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in
                      ('rows', 'playback', 'deliveryLog', 'receiptAudit')},
                     ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--range', required=True)
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--clock-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--release', type=Path, default=DEFAULT_RELEASE)
    parser.add_argument('--guidance-dir', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'guidance_control')
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == '__main__':
    main()
