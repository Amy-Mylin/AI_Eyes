"""合成原Z16 Provider结果经正常控制意图与唯一队列生成完整合同消息。"""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'guidance_control'))
from control import GuidanceControl
from producer import CandidateCoordinator, ObstacleContractPlayer


class RecordingOutput:
    """仅收完整合同输出；真实私有TCP由调用者重放这些原消息。"""

    def __init__(self):
        self.messages = []

    async def publish(self, rows):
        self.messages.extend(row for row in rows if row.get('type') in
                             ('guidance.event', 'output.cancel'))


class OfflinePolicyRecorder:
    def __init__(self, *, session_id, source_epoch=1,
                 source_instance='fixture-raw-source', output_instance='fixture-output',
                 clock_id='recorded-fixture-clock'):
        self.now_ns = 0
        self.source = ObstacleContractPlayer(session=session_id,
            producer_id=source_instance, clock_id=clock_id,
            evidence_mode='synthetic', clock=lambda: self.now_ns)
        self.source.epoch = source_epoch
        self.control = GuidanceControl(instance_id=source_instance, fixture_mode=True,
                                       clock_id=clock_id)
        self.output = RecordingOutput()
        self.coordinator = CandidateCoordinator(self.source, self.control,
            self.output, clock=lambda: self.now_ns)
        self.output_instance = output_instance
        self.clock_id = clock_id
        self.session_id = session_id
        self.records = []

    def _envelope(self, typ, now_ms, role, instance, data):
        return {'schema_version': 'interaction.v0.1', 'type': typ,
            'status': 'ok', 'timestamp_mono_ms': now_ms,
            'clock_id': self.clock_id, 'evidence_mode': 'synthetic',
            'session_id': self.session_id,
            'producer': {'role': role, 'instance_id': instance},
            'data': data}

    async def start(self, *, before_first_observed_ms):
        now_ms = before_first_observed_ms
        self.now_ns = now_ms * 1_000_000
        for role, instance, data in (
                ('test_fixture', self.source.producer_id,
                 {'scene_state': True, 'guidance_refresh': True}),
                ('interaction', self.output_instance,
                 {'playback': True, 'guidance_refresh': True,
                  'single_segment_playback': True})):
            await self.coordinator.handle(self._envelope('capabilities.result',
                now_ms, role, instance, data))
        intent = self._envelope('control.intent', now_ms + 1,
            'test_fixture', 'fixture-button',
            {'action': 'start_guidance', 'utterance_id': 'fixture-start-1',
             'final_transcript': '开始引导', 'asr_stage': 'final',
             'source_kind': 'synthetic_fixture', 'user_confirmed': True,
             'target_ref': {'kind': 'local', 'route_id': None, 'name': None}})
        intent.update(message_id='fixture-start-message-1',
                      request_id='fixture-start-request-1',
                      deadline_mono_ms=now_ms + 400)
        self.now_ns += 1_000_000
        outputs = await self.coordinator.handle(intent)
        if not any(row.get('type') == 'control.result' and
                   row.get('data', {}).get('accepted') is True for row in outputs):
            raise RuntimeError('正常合成开始意图未被控制器接受')
        self.records.append({'kind': 'control_start', 'intent': intent,
                             'outputs': outputs})

    async def accept_provider_result(self, result):
        fact = result.get('policy_fact') or {}
        bypass = result.get('bypass') or {}
        if (result.get('schema') != 'classroom-guidance-provider.v1' or
                result.get('session_id') != self.session_id or
                fact.get('deadline_clock_domain') != 'recorded_monotonic_context' or
                fact.get('session_id') != self.session_id or
                bypass.get('evidence_type') != 'synthetic_fixture'):
            raise ValueError('只能记录原Z16经Provider产生的显式合成事实')
        now_ms = max(fact['observed_mono_ms'], self.now_ns // 1_000_000 + 1)
        self.now_ns = now_ms * 1_000_000
        if now_ms >= fact['valid_until_mono_ms']:
            self.records.append({'kind': 'dropped_stale', 'policy_fact': fact})
            return []
        message = self._envelope('guidance.policy_evidence', now_ms,
            'test_fixture', self.source.producer_id, {'fact': fact})
        self.source.queue.put_nowait(message)
        before = len(self.output.messages)
        await self.coordinator.pump()
        published = self.output.messages[before:]
        self.records.append({'kind': 'provider_result',
            'source_frame_id': result['source_frame_id'],
            'policy_fact': fact, 'missing': result.get('missing'),
            'published': published})
        return published


async def record_provider_results(results, *, session_id):
    """调用方给逐帧原Provider结果；返回完整风险/撤销envelope与逐帧审计。"""
    recorder = OfflinePolicyRecorder(session_id=session_id)
    results = list(results)
    if not results:
        return recorder
    first = results[0]['policy_fact']['observed_mono_ms']
    await recorder.start(before_first_observed_ms=first - 100)
    for result in results:
        await recorder.accept_provider_result(result)
    return recorder
