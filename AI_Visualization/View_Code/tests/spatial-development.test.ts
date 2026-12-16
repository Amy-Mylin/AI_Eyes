import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { StateStore } from '../server/store.ts';

const fixture = JSON.parse(readFileSync(new URL(
  '../../方案讨论/验证样本/空间开发候选上游投影.json', import.meta.url,
), 'utf8'));
const identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];

function setup(mode: 'test' | 'live' | 'replay' = 'test') {
  let clock = Date.parse('2026-11-10T10:00:00Z');
  const store = new StateStore(() => clock);
  store.startSession({ sessionId: 'display-review', label: '隔离空间回放', mode });
  const at = () => new Date(clock).toISOString();
  const send = (seq: number, type: string, data: object, sourceId = 'producer') =>
    store.acceptEvent({
      version: 1, sessionId: 'display-review', sourceId, seq, at: at(), type, data,
    });
  send(1, 'task', {
    taskId: 't1', mode: 'navigation', status: 'active',
    executor: 'isolated-test', title: '上游合成空间决策测试',
  });
  send(1, 'pose', {
    taskId: 't1', sourceRef: '同源合成位姿', sourceFrameId: 'f3',
    tracking: 'tracking', referenceEpoch: 1, reason: 'ok',
    coordinateFrame: 'rgb_optical_x_right_y_down_z_forward',
    sourceSessionId: 'synthetic-session', transform: identity, sourceRemainingMs: 500,
  }, 'pose');
  return { store, send, advance: (ms: number) => { clock += ms; }, now: () => clock };
}

test('上游左绕候选完整路径接收，同源未知撤销且过期不续期', () => {
  const h = setup();
  h.send(1, 'spatial', fixture.detour, 'spatial');
  const accepted = h.store.snapshot().spatial!;
  assert.equal(accepted.verdict, '绕行候选');
  assert.equal(accepted.developmentDecision?.action, 'detour_left');
  assert.equal(accepted.developmentDecision?.candidatePathXZ?.length, 47);
  assert.equal(accepted.developmentDecision?.pathLengthM, 2.271);
  assert.equal(accepted.developmentDecision?.scope.cellM, 0.05);
  assert.equal(accepted.developmentDecision?.movementPermission, false);
  const deadline = accepted.validUntil;
  h.advance(50);
  h.send(2, 'spatial', fixture.detour, 'spatial');
  assert.equal(h.store.snapshot().spatial?.validUntil, deadline);
  h.send(3, 'spatial', fixture.unknown, 'spatial');
  assert.equal(h.store.snapshot().spatial?.verdict, '未知');
  assert.equal(h.store.snapshot().spatial?.developmentDecision, undefined);
  assert.throws(() => h.send(4, 'spatial', fixture.detour, 'spatial'),
    /已被新未知/);
  h.advance(251);
  assert.throws(() => h.send(5, 'spatial', fixture.detour, 'spatial'),
    /已被新未知/);
});

test('候选缺位姿、错来源session/帧/epoch和非法live都拒绝', () => {
  const h = setup();
  const wrongSession = structuredClone(fixture.detour);
  wrongSession.developmentDecision.sessionId = 'wrong-session';
  assert.throws(() => h.send(1, 'spatial', wrongSession, 'spatial'), /不匹配/);
  const wrongPoseFrame = structuredClone(fixture.detour);
  wrongPoseFrame.developmentDecision.poseSourceFrameId = 'wrong';
  assert.throws(() => h.send(2, 'spatial', wrongPoseFrame, 'spatial'), /不匹配/);
  const wrongEpoch = structuredClone(fixture.detour);
  wrongEpoch.developmentDecision.referenceEpoch = 2;
  assert.throws(() => h.send(3, 'spatial', wrongEpoch, 'spatial'), /不匹配/);
  const missingScope = structuredClone(fixture.detour);
  delete missingScope.developmentDecision.scope;
  assert.throws(() => h.send(4, 'spatial', missingScope, 'spatial'));
  const missingDecision = structuredClone(fixture.detour);
  delete missingDecision.developmentDecision;
  assert.throws(() => h.send(5, 'spatial', missingDecision, 'spatial'),
    /缺少上游方向/);
  const live = setup('live');
  const forgedLive = structuredClone(fixture.detour);
  forgedLive.evidenceMode = 'live';
  assert.throws(() => live.send(1, 'spatial', forgedLive, 'spatial'), /不匹配/);
});

test('暂停立即清除候选，恢复时旧来源帧不能复活', () => {
  const h = setup();
  h.send(1, 'spatial', fixture.detour, 'spatial');
  h.advance(50);
  h.send(2, 'task', {
    taskId: 't1', mode: 'navigation', status: 'paused',
    executor: 'isolated-test', title: '暂停',
  });
  assert.equal(h.store.snapshot().spatial, null);
  h.send(3, 'task', {
    taskId: 't1', mode: 'navigation', status: 'active',
    executor: 'isolated-test', title: '恢复',
  });
  assert.throws(() => h.send(2, 'spatial', fixture.detour, 'spatial'),
    /暂停前空间来源帧|候选与原空间/);
});

test('同epoch的新位姿帧仍撤下旧候选', () => {
  const h = setup();
  h.send(1, 'spatial', fixture.detour, 'spatial');
  h.advance(1);
  h.send(2, 'pose', {
    taskId: 't1', sourceRef: '同源下一帧', sourceFrameId: 'f4',
    tracking: 'tracking', referenceEpoch: 1, reason: 'ok',
    coordinateFrame: 'rgb_optical_x_right_y_down_z_forward',
    sourceSessionId: 'synthetic-session', transform: identity, sourceRemainingMs: 500,
  }, 'pose');
  assert.equal(h.store.snapshot().spatial, null);
});

test('录制候选仅供观察，合成不可冒充录制，且直传预算不得超原期限', () => {
  const replay = setup('replay');
  const recorded = structuredClone(fixture.detour);
  recorded.evidenceMode = 'recorded';
  recorded.developmentDecision.synthetic = false;
  recorded.developmentDecision.actionableInReplay = false;
  recorded.developmentDecision.validUntilMonotonicS = null;
  replay.send(1, 'spatial', recorded, 'spatial');
  assert.equal(replay.store.snapshot().spatial?.verdict, '绕行候选');
  assert.equal(replay.store.snapshot().spatial?.developmentDecision?.actionableInReplay, false);
  const forged = structuredClone(fixture.detour);
  forged.evidenceMode = 'recorded';
  assert.throws(() => replay.send(2, 'spatial', forged, 'spatial'), /不匹配/);
  const excessive = structuredClone(fixture.detour);
  excessive.sourceRemainingMs = 500;
  excessive.developmentDecision.pathObservedUntilMonotonicS =
    excessive.developmentDecision.evaluationMonotonicS + 0.1;
  const isolated = setup();
  assert.throws(() => isolated.send(1, 'spatial', excessive, 'spatial'), /不匹配/);
});
