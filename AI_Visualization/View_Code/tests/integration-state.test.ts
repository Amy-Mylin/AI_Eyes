import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { StateStore } from '../server/store.ts';
import { perceptionFresh } from '../shared/freshness.ts';

const payloads = JSON.parse(readFileSync(new URL(
  '../../../Moxing/perception_lab/results/perception_v1_transport/display_v1_payloads.json',
  import.meta.url,
), 'utf8'));
const verification = JSON.parse(readFileSync(new URL(
  '../../../Moxing/perception_lab/results/perception_v1_transport/display_v1_verification.json',
  import.meta.url,
), 'utf8'));
const observations = readFileSync(new URL(
  '../../../Moxing/perception_lab/results/object_feed_video_v1/observations.jsonl',
  import.meta.url,
), 'utf8').trim().split(/\r?\n/).map((line) => JSON.parse(line));
const original = observations.find((item) => item.tick === 34);
const identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];

function harness(mode: 'test' | 'live' = 'test') {
  let now = Date.parse('2026-11-09T12:00:00.000Z');
  const store = new StateStore(() => now);
  const at = () => new Date(now).toISOString();
  const seq = new Map<string, number>();
  const event = (type: string, data: object, sourceId = 'compute', overrides = {}) => {
    const n = (seq.get(sourceId) ?? 0) + 1;
    seq.set(sourceId, n);
    return store.acceptEvent({
      version: 1, sessionId: 'test-real', sourceId, seq: n, at: at(), type, data,
      ...overrides,
    });
  };
  store.startSession({ sessionId: 'test-real', label: '隔离真实记录回放', mode });
  event('task', {
    taskId: 't1', mode: 'navigation', status: 'active',
    executor: 'isolated-test', title: '真实记录与合成状态分开',
  });
  return { store, event, at, advance: (ms: number) => { now += ms; }, now: () => now };
}

function realPerception() {
  const result = structuredClone(payloads.perception);
  result.data.taskId = 't1';
  result.data.sourceRemainingMs = 300 - original.consumer_age_ms;
  result.data.sourceSchema = 'object-observations.v1';
  result.data.sourceRunId = verification.run_id;
  result.data.sourceFrameNumber = verification.source_frame;
  result.data.sourcePtsS = verification.source_pts_s;
  result.data.sourceHash = verification.observations_sha256;
  result.data.objects = original.candidates.map((candidate: any) => {
    const old = result.data.objects.find((item: any) =>
      item.id === `${verification.run_id}_o${candidate.track_id}`);
    return {
      ...old, classId: candidate.class_id, confidence: candidate.confidence,
      boxPixels: candidate.xyxy, contoursPixels: candidate.contours,
      geometryStatus: candidate.geometry_status,
      classStatus: candidate.class_status, trackStatus: candidate.confirmation,
      association: candidate.association, observations: candidate.observations,
    };
  });
  return result.data;
}

test('真实同源帧保留332个原轮廓点，300ms来源预算扣传输且不续期', () => {
  const h = harness();
  const frame = { ...payloads.frame, sessionId: 'test-real', taskId: 't1',
    sourceId: 'camera', seq: 1, at: h.at() };
  h.store.acceptFrame(frame);
  const data = realPerception();
  assert.equal(data.objects.reduce((sum: number, item: any) =>
    sum + item.contoursPixels.reduce((n: number, ring: unknown[]) => n + ring.length, 0), 0), 332);
  h.event('perception', data, 'camera');
  const firstDeadline = h.store.snapshot().perception?.validUntil;
  assert.equal(perceptionFresh(h.store.snapshot(), h.now(), true), true);
  h.advance(100);
  h.event('perception', data, 'camera');
  assert.equal(h.store.snapshot().perception?.validUntil, firstDeadline);
  h.advance(91);
  assert.equal(perceptionFresh(h.store.snapshot(), h.now(), true), false);
  assert.throws(() => h.event('perception', data, 'camera'), /已过来源有效期/);
});

test('错源、错帧、错会话和未来发送时间拒绝；过期位姿不接受路线', () => {
  const h = harness();
  h.store.acceptFrame({ ...payloads.frame, sessionId: 'test-real', taskId: 't1',
    sourceId: 'camera', seq: 1, at: h.at() });
  const data = realPerception();
  assert.throws(() => h.event('perception', data, 'other'), /来源不匹配/);
  assert.throws(() => h.event('perception', { ...data, frameId: 'wrong' }, 'camera'), /帧不匹配/);
  assert.throws(() => h.event('perception', data, 'camera',
    { sessionId: 'wrong' }), /会话不匹配/);
  assert.throws(() => h.event('perception', data, 'camera',
    { at: new Date(h.now() + 1).toISOString() }), /发送时间在接收时钟未来/);
  h.event('pose', {
    taskId: 't1', sourceRef: '独立位姿测试', sourceFrameId: 'p1',
    tracking: 'tracking', referenceEpoch: 1, reason: 'ok',
    coordinateFrame: 'rgb_optical_x_right_y_down_z_forward',
    sourceRemainingMs: 700, transform: identity,
  }, 'pose');
  h.advance(701);
  assert.throws(() => h.event('navigation', {
    taskId: 't1', status: 'guiding', destination: 'test', crs: 'LOCAL',
    route: [], stage: 'test', steps: [], referenceEpoch: 1,
  }, 'route'), /参考系或来源帧与当前有效位姿不匹配/);
});

test('空间与位姿独立过期，同帧重送不续期；暂停和结束撤销旧依据', () => {
  const h = harness();
  const spatial = {
    taskId: 't1', sourceRef: '合成空间软件测试', sourceFrameId: 'd1',
    evidenceMode: 'synthetic', verdict: '通过候选', reason: '合成测试',
    observedWidthM: 0.6, edgeDistanceM: null, requiredWidthM: 0.5,
    bodySource: '合成尺寸', nearM: 1, farM: 2,
    coordinateFrame: 'depth-test', sourceRemainingMs: 500,
  };
  h.event('spatial', spatial, 'depth');
  const deadline = h.store.snapshot().spatial?.validUntil;
  h.advance(100);
  h.event('spatial', spatial, 'depth');
  assert.equal(h.store.snapshot().spatial?.validUntil, deadline);
  h.advance(401);
  assert.ok(h.now() >= Date.parse(h.store.snapshot().spatial!.validUntil!));
  assert.throws(() => h.event('spatial', spatial, 'depth'), /已过期/);
  h.event('task', {
    taskId: 't1', mode: 'navigation', status: 'paused',
    executor: 'isolated-test', title: '暂停',
  });
  assert.equal(h.store.snapshot().spatial, null);
  assert.throws(() => h.event('spatial', { ...spatial, sourceFrameId: 'd2' }, 'depth'),
    /暂停期间/);
  h.event('task', {
    taskId: 't1', mode: 'navigation', status: 'completed',
    executor: 'isolated-test', title: '结束',
  });
  assert.throws(() => h.event('task', {
    taskId: 't1', mode: 'navigation', status: 'active',
    executor: 'isolated-test', title: '错误恢复',
  }), /已结束任务不能恢复/);
});

test('生成、排队、实际开始、取消请求和确认分开且终态不回退', () => {
  const h = harness();
  const base = { taskId: 't1', eventId: 'e1', sourceRef: '引导软件测试' };
  for (const state of ['generated', 'queued', 'started', 'cancel_requested', 'cancelled']) {
    h.event('guidance', { ...base, state,
      ...(['cancel_requested', 'cancelled'].includes(state) ? { requestId: 'r1' } : {}) }, 'guide');
  }
  assert.deepEqual(h.store.snapshot().guidanceHistory.map((item) => item.state),
    ['generated', 'queued', 'started', 'cancel_requested', 'cancelled']);
  assert.throws(() => h.event('guidance', { ...base, state: 'started' }, 'guide'),
    /已确认取消|已经终结/);
  h.event('guidance', { ...base, eventId: 'e2', state: 'generated' }, 'guide');
  h.event('guidance', { ...base, eventId: 'e3', state: 'generated' }, 'guide');
  h.event('guidance', { ...base, eventId: 'e2', state: 'cancel_requested', requestId: 'r2' }, 'guide');
  assert.equal(h.store.snapshot().guidance?.eventId, 'e3');
  h.event('guidance', { ...base, eventId: 'e4', state: 'generated' }, 'guide');
  h.event('guidance', { ...base, eventId: 'e2', state: 'cancelled', requestId: 'r2' }, 'guide');
  assert.equal(h.store.snapshot().guidance?.eventId, 'e4');
});

test('有效期内暂停再恢复仍拒绝旧空间/位姿帧', () => {
  const h = harness();
  const pose = {
    taskId: 't1', sourceRef: '位姿软件测试', sourceFrameId: 'p1',
    tracking: 'tracking', referenceEpoch: 1, reason: 'ok',
    coordinateFrame: 'rgb_optical_x_right_y_down_z_forward',
    sourceRemainingMs: 700, transform: identity,
  };
  const space = {
    taskId: 't1', sourceRef: '空间软件测试', sourceFrameId: 'd1',
    evidenceMode: 'synthetic', verdict: '未知', reason: '有限范围未确认',
    observedWidthM: null, edgeDistanceM: null, requiredWidthM: null,
    bodySource: '未提供', nearM: null, farM: null,
    coordinateFrame: 'depth-test', sourceRemainingMs: 500,
  };
  h.event('pose', pose, 'pose');
  h.event('spatial', space, 'depth');
  h.advance(100);
  h.event('task', {
    taskId: 't1', mode: 'navigation', status: 'paused',
    executor: 'isolated-test', title: '暂停',
  });
  assert.equal(h.store.snapshot().pose, null);
  h.event('task', {
    taskId: 't1', mode: 'navigation', status: 'active',
    executor: 'isolated-test', title: '恢复',
  });
  h.advance(1);
  assert.throws(() => h.event('pose', pose, 'pose'), /暂停前位姿来源帧/);
  assert.throws(() => h.event('spatial', space, 'depth'), /暂停前空间来源帧/);
  h.event('pose', { ...pose, sourceFrameId: 'p2' }, 'pose');
  h.event('spatial', { ...space, sourceFrameId: 'd2' }, 'depth');
  assert.equal(h.store.snapshot().pose?.sourceFrameId, 'p2');
});

test('实时播放必须关联已生成事件；拒绝不污染取消请求', () => {
  const h = harness('live');
  const output = {
    taskId: 't1', eventId: 'e1', sourceRef: 'interaction.v0.1',
    state: 'completed', utteranceId: 'u1', segmentIndex: 0,
    occurredMonotonicMs: 100, evidenceMode: 'live', producerRole: 'interaction',
  };
  assert.throws(() => h.event('guidance', output, 'interaction'), /真实分段回执/);
  h.event('guidance', {
    taskId: 't1', eventId: 'e1', sourceRef: 'interaction.v0.1',
    state: 'generated', text: '提示一', evidenceMode: 'live',
    producerRole: 'main_control',
  }, 'main-control');
  h.event('guidance', output, 'interaction');
  h.event('guidance', {
    taskId: 't1', eventId: 'e2', sourceRef: 'interaction.v0.1',
    state: 'generated', text: '提示二', evidenceMode: 'live',
    producerRole: 'main_control',
  }, 'main-control');
  assert.throws(() => h.event('guidance', {
    taskId: 't1', eventId: 'e1', sourceRef: 'interaction.v0.1',
    state: 'cancel_requested', requestId: 'cancel1',
    evidenceMode: 'synthetic', producerRole: 'main_control',
  }, 'main-control'), /实时取消请求须来自主控/);
  h.event('guidance', {
    taskId: 't1', eventId: 'e2', sourceRef: 'interaction.v0.1',
    state: 'cancel_requested', requestId: 'cancel1',
    evidenceMode: 'live', producerRole: 'main_control',
  }, 'main-control');
  assert.throws(() => h.event('guidance', {
    taskId: 't1', eventId: 'wrong', sourceRef: 'interaction.v0.1',
    state: 'cancelled', requestId: 'cancel1',
    evidenceMode: 'live', producerRole: 'interaction',
  }, 'interaction'), /请求目标不匹配/);
  h.event('guidance', {
    taskId: 't1', eventId: 'e2', sourceRef: 'interaction.v0.1',
    state: 'cancelled', requestId: 'cancel1',
    evidenceMode: 'live', producerRole: 'interaction',
  }, 'interaction');
  assert.throws(() => h.event('guidance', {
    ...output, eventId: 'e2', utteranceId: 'u2', segmentIndex: 1,
    state: 'started',
  }, 'interaction'), /已确认取消/);
});

test('暂停只允许一次确认及其分段播放，旧行走声仍拒绝', () => {
  const h = harness('live');
  h.event('guidance', {
    taskId: 't1', eventId: 'walk1', sourceRef: 'interaction.v0.1',
    state: 'generated', text: '向前', evidenceMode: 'live',
    producerRole: 'main_control',
  }, 'main-control');
  h.event('task', {
    taskId: 't1', mode: 'navigation', status: 'paused',
    executor: 'isolated-test', title: '暂停',
  });
  h.event('guidance', {
    taskId: 't1', eventId: 'pause1', sourceRef: 'interaction.v0.1',
    state: 'generated', text: '已暂停', evidenceMode: 'live',
    producerRole: 'main_control',
  }, 'main-control');
  assert.throws(() => h.event('guidance', {
    taskId: 't1', eventId: 'pause2', sourceRef: 'interaction.v0.1',
    state: 'generated', text: '已暂停', evidenceMode: 'live',
    producerRole: 'main_control',
  }, 'main-control'), /一次/);
  h.event('guidance', {
    taskId: 't1', eventId: 'pause1', sourceRef: 'interaction.v0.1',
    state: 'started', utteranceId: 'u-pause', segmentIndex: 0,
    occurredMonotonicMs: 300, evidenceMode: 'live',
    producerRole: 'interaction',
  }, 'interaction');
  assert.throws(() => h.event('guidance', {
    taskId: 't1', eventId: 'walk1', sourceRef: 'interaction.v0.1',
    state: 'started', utteranceId: 'u-walk', segmentIndex: 0,
    occurredMonotonicMs: 301, evidenceMode: 'live',
    producerRole: 'interaction',
  }, 'interaction'), /暂停期间/);
});
