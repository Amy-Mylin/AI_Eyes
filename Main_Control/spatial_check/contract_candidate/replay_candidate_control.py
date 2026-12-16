"""已保存真帧判断的主控合同连续对照；仅内存输出，不连接 Nuo。"""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'guidance_control'))
from control import GuidanceControl
from producer import CandidateCoordinator, ObstacleContractPlayer


class MemoryOutput:
    def __init__(self):
        self.messages = []

    async def publish(self, rows):
        self.messages.extend(x for x in rows if x.get('type') in
                             ('guidance.event', 'output.cancel'))


async def replay(saved):
    current_ns = [0]
    session = saved['session']
    source = ObstacleContractPlayer(session=session, producer_id='ground-contract-replay',
        clock_id='saved-box-monotonic', evidence_mode='synthetic',
        clock=lambda: current_ns[0])
    control = GuidanceControl(instance_id='ground-contract-replay', fixture_mode=True)
    output = MemoryOutput()
    coordinator = CandidateCoordinator(source, control, output, clock=lambda: current_ns[0])
    first = saved['messages'][0]
    current_ns[0] = first['timestamp_mono_ms'] * 1_000_000
    with patch('control.time.monotonic_ns', side_effect=lambda: current_ns[0]):
        for role, instance, data in (
            ('test_fixture', 'ground-contract-replay',
             {'scene_state': True, 'guidance_refresh': True}),
            ('interaction', 'memory-output',
             {'playback': True, 'guidance_refresh': True})):
            await coordinator.handle({
                'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                'status': 'ok', 'evidence_mode': 'synthetic',
                'timestamp_mono_ms': current_ns[0] // 1_000_000,
                'clock_id': source.clock_id,
                'producer': {'role': role, 'instance_id': instance}, 'data': data})
        route_attempt = await coordinator.handle({
            'schema_version': 'interaction.v0.1', 'type': 'control.intent',
            'message_id': 'offline-route-attempt', 'request_id': 'offline-route-attempt',
            'session_id': session, 'timestamp_mono_ms': current_ns[0] // 1_000_000,
            'deadline_mono_ms': current_ns[0] // 1_000_000 + 100,
            'clock_id': source.clock_id, 'evidence_mode': 'synthetic',
            'producer': {'role': 'test_fixture', 'instance_id': 'fixture-user'},
            'data': {'action': 'start_guidance', 'utterance_id': 'fixture-route-attempt',
                     'source_kind': 'synthetic_fixture', 'user_confirmed': True,
                     'asr_stage': 'final', 'final_transcript': '带我走未核路线',
                     'target_ref': {'kind': 'route', 'route_id': 'unverified-route',
                                    'name': '未核路线'}},
        })
        route_result = next(x for x in route_attempt if x['type'] == 'control.result')
        if route_result['data']['accepted'] or control.mode != 'idle':
            raise AssertionError('无路线及空间批准时错误启动导航')
        # 构造按钮输入只核正常开始观察的协议路径，不冒充真人已操作。
        started = await coordinator.handle({
            'schema_version': 'interaction.v0.1', 'type': 'control.intent',
            'message_id': 'offline-start', 'request_id': 'offline-start',
            'session_id': session, 'timestamp_mono_ms': current_ns[0] // 1_000_000,
            'deadline_mono_ms': current_ns[0] // 1_000_000 + 100,
            'clock_id': source.clock_id, 'evidence_mode': 'synthetic',
            'producer': {'role': 'test_fixture', 'instance_id': 'fixture-user'},
            'data': {'action': 'start_guidance', 'utterance_id': 'fixture-button-start',
                     'source_kind': 'synthetic_fixture', 'user_confirmed': True,
                     'asr_stage': 'final', 'final_transcript': '开始引导',
                     'target_ref': {'kind': 'local'}},
        })
        start_result = next(x for x in started if x['type'] == 'control.result')
        if (not start_result['data']['accepted'] or control.mode != 'active_local'
                or not control.local_observing
                or any(x['type'] == 'guidance.event' for x in started)):
            raise AssertionError('无通行许可时未进入安全局部观察')
        for old in saved['messages']:
            current_ns[0] = old['timestamp_mono_ms'] * 1_000_000
            if old['type'] == 'scene.result':
                message = {**old, 'evidence_mode': 'synthetic',
                           'producer': {'role': 'test_fixture',
                                        'instance_id': source.producer_id}}
                source.queue.put_nowait(message)
            else:
                with source.lock:
                    source.withdrawals.append(old)
            await coordinator.pump()
            await coordinator.tick()
        lifecycle = []
        for action in ('pause_guidance', 'end_guidance'):
            current_ns[0] += 66_000_000
            result = await coordinator.handle({
                'schema_version': 'interaction.v0.1', 'type': 'control.intent',
                'message_id': f'offline-{action}', 'request_id': f'offline-{action}',
                'session_id': session, 'timestamp_mono_ms': current_ns[0] // 1_000_000,
                'deadline_mono_ms': current_ns[0] // 1_000_000 + 100,
                'clock_id': source.clock_id, 'evidence_mode': 'synthetic',
                'producer': {'role': 'test_fixture', 'instance_id': 'fixture-user'},
                'data': {'action': action, 'utterance_id': f'fixture-{action}',
                         'source_kind': 'synthetic_fixture', 'user_confirmed': True,
                         'asr_stage': 'final',
                         'final_transcript': '暂停' if action == 'pause_guidance' else '结束'},
            })
            lifecycle.append(next(x['data'] for x in result if x['type'] == 'control.result'))
            await coordinator.pump()
    emitted = output.messages
    events = [x for x in emitted if x['type'] == 'guidance.event' and
              x['data']['priority'] == 'emergency']
    cancels = [x for x in emitted if x['type'] == 'output.cancel']
    return {
        'schema': 'ground-contract-control-offline.v1', 'simulationOnly': True,
        'source': saved['schema'], 'session': session,
        'riskSourceMessages': saved['riskMessageCount'],
        'initialEvents': len([x for x in events if not x['data'].get('refresh')]),
        'refreshes': len([x for x in events if x['data'].get('refresh') is True]),
        'cancelRequests': len(cancels),
        'eventIds': sorted({x['data']['event_id'] for x in events}),
        'cancelTargets': [x['data']['target_event_id'] for x in cancels],
        'firstEvent': events[0] if events else None,
        'startMode': start_result['data']['actual_mode'],
        'startObserving': True,
        'routeStartRejected': not route_result['data']['accepted'],
        'lifecycle': lifecycle,
        'deliveryErrors': list(coordinator.delivery_errors),
        'actualAudioPlayed': False,
    }


def main():
    import asyncio
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    saved = json.loads(args.input.read_text(encoding='utf-8'))
    if saved.get('schema') != 'ground-contract-candidate-replay.v1' or not saved.get('simulationOnly'):
        raise ValueError('只接受已保存的隔离近地回放结果')
    result = asyncio.run(replay(saved))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'firstEvent'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
