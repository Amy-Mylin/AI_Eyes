import assert from 'node:assert/strict';
import test from 'node:test';
import { EventEmitter, once } from 'node:events';
import { PassThrough } from 'node:stream';
import { readFileSync } from 'node:fs';
import type { AddressInfo } from 'node:net';
import type { ChildProcessWithoutNullStreams } from 'node:child_process';
import { ClassroomBridge } from '../server/classroom.ts';
import { createDashboardServer } from '../server/http.ts';

const jpeg = readFileSync(new URL('./fixtures/classroom-640x480.jpg', import.meta.url))
  .toString('base64');
class MockRunner extends EventEmitter {
  stdout = new PassThrough();
  stderr = new PassThrough();
  stdin = new PassThrough();
  writes: string[] = [];
  constructor() {
    super();
    this.stdin.on('data', (chunk) => this.writes.push(chunk.toString()));
  }
  send(value: object) {
    this.stdout.write(JSON.stringify(value) + '\n');
  }
  kill() {
    this.emit('close', 1);
    return true;
  }
}

function setup() {
  let time = 1_000;
  const runners: MockRunner[] = [];
  const bridge = new ClassroomBridge({
    spawnRunner: () => {
      const runner = new MockRunner();
      runners.push(runner);
      return runner as unknown as ChildProcessWithoutNullStreams;
    },
    now: () => time,
    log: () => {},
  });
  const status = (runner: MockRunner, state: string, session = 'box-session') =>
    runner.send({ kind: 'status', session, mode: 'replay', state, message: state });
  const pong = (runner: MockRunner, offset = 100, delay = 1) => {
    const ping = JSON.parse(runner.writes.at(-1)!);
    time += delay;
    runner.send({ kind: 'pong', id: ping.id, boxNs: (time + offset) * 1e6 });
  };
  const frame = (seq: number, epoch: number, options: Record<string, unknown> = {}) => {
    const observedNs = (time + 100) * 1e6;
    return {
      kind: 'frame', session: 'box-session', mode: 'replay',
      seq, sourceEpoch: epoch, observedNs, emittedNs: observedNs + 10e6,
      validUntilNs: observedNs + 500e6,
      color: jpeg, depth: jpeg, width: 640, height: 480,
      candidate: { span: [293, 261, 426, 261], sourceRef: `box-session:epoch${epoch}:${seq}` },
      text: '深度图中的可见空隙候选', state: 'candidate',
      recordDir: '/home/mylin/Desktop/Eyes/test-record',
      original: { frameIndex: seq, receivedNs: observedNs - 5e6 },
      ...options,
    };
  };
  return {
    bridge, runners, status, pong, frame,
    advance: (ms: number) => { time += ms; },
    now: () => time,
  };
}

test('本轮单椅声明需实机观察后由操作者单独触发', (t) => {
  const h = setup();
  h.bridge.control('start', 'live');
  const runner = h.runners[0];
  t.after(() => { h.bridge.shutdown(); runner.emit('close', 0); });
  assert.equal(runner.writes.some((row) => row.includes('confirm_scene')), false);
  assert.throws(() => h.bridge.control('confirm_scene', 'live'));
  runner.send({ kind: 'status', session: 'current', mode: 'live',
                state: 'calibrating', message: '观察中' });
  h.bridge.control('confirm_scene', 'live');
  assert.equal(JSON.parse(runner.writes.at(-1)!).action, 'confirm_scene');
  assert.throws(() => h.bridge.control('confirm_scene', 'replay'));
  runner.send({ kind: 'status', session: 'current', mode: 'live',
                state: 'paused', message: '暂停' });
  assert.throws(() => h.bridge.control('confirm_scene', 'live'));
});

test('立即ping、真实水平span、慢快握手不续旧帧且新帧恢复', (t) => {
  const h = setup();
  h.bridge.control('start', 'replay');
  const runner = h.runners[0];
  t.after(() => { h.bridge.shutdown(); runner.emit('close', 0); });
  assert.match(runner.writes[0], /"action":"ping"/);
  h.status(runner, 'starting');
  h.status(runner, 'running');
  h.pong(runner);
  runner.send(h.frame(1, 1));
  assert.equal(h.bridge.snapshot().current, true);
  assert.deepEqual(h.bridge.snapshot().frame?.candidate?.span, [293, 261, 426, 261]);
  const deadline = h.bridge.snapshot().deadlineMonoMs!;
  h.advance(30);
  h.bridge.ping();
  h.pong(runner, 100, 100);
  const earlier = h.bridge.snapshot().deadlineMonoMs!;
  assert.ok(earlier < deadline);
  h.bridge.ping();
  h.pong(runner, 100, 1);
  assert.equal(h.bridge.snapshot().deadlineMonoMs, earlier);
  h.advance(earlier - h.now());
  assert.equal(h.bridge.snapshot().current, false);
  assert.equal(h.bridge.snapshot().frame?.text, '');
  h.advance(1);
  runner.send(h.frame(2, 1));
  assert.equal(h.bridge.snapshot().current, true);
});

test('受阻也显示本帧测量，错帧、缺边和过期不会留下旧标注', (t) => {
  const h = setup();
  h.bridge.control('start', 'replay');
  const runner = h.runners[0];
  t.after(() => { h.bridge.shutdown(); runner.emit('close', 0); });
  h.status(runner, 'running');
  h.pong(runner);
  const evidence = { sourceRef: 'box-session:epoch1:1', span: [250, 280, 317, 280],
    baselinePx: 104.5, currentPx: 66, narrowFrames: 3, requiredFrames: 3,
    thresholdRatio: 0.65, reason: 'narrow' };
  const send = (seq: number, gapEvidence: object) => {
    h.advance(10);
    runner.send(h.frame(seq, 1, { state: 'blocked', candidate: null, gapEvidence }));
    return h.bridge.snapshot();
  };
  assert.deepEqual(send(1, evidence).frame?.gapEvidence, evidence);
  const wrong = send(2, evidence);
  assert.equal(wrong.current, true);
  assert.equal(wrong.frame?.gapEvidence, null);
  assert.equal(send(3, { ...evidence, sourceRef: 'box-session:epoch1:3', span: null }).frame?.gapEvidence, null);
  const last = send(4, { ...evidence, sourceRef: 'box-session:epoch1:4' });
  assert.equal(last.frame?.gapEvidence?.currentPx, 66);
  h.advance(last.deadlineMonoMs! - h.now());
  assert.equal(h.bridge.snapshot().frame?.gapEvidence, null);
});

test('后方观察窗只保留同帧有效原生ROI，缺字段、错帧和过期撤下', (t) => {
  const h = setup();
  h.bridge.control('start', 'replay');
  const runner = h.runners[0];
  t.after(() => { h.bridge.shutdown(); runner.emit('close', 0); });
  h.status(runner, 'running');
  h.pong(runner);
  const rearSurface = (seq: number, overrides: Record<string, unknown> = {}) => ({
    sourceRef: `box-session:epoch1:${seq}`,
    roi: [120, 180, 520, 480], distanceM: 0.74, state: 'surface',
    ...overrides,
  });
  runner.send(h.frame(1, 1, { rearSurface: rearSurface(1) }));
  assert.deepEqual(h.bridge.snapshot().frame?.rearSurface, rearSurface(1));
  h.advance(10);
  runner.send(h.frame(2, 1));
  assert.equal(h.bridge.snapshot().frame?.rearSurface, null);
  h.advance(10);
  runner.send(h.frame(3, 1, { rearSurface: rearSurface(2) }));
  assert.equal(h.bridge.snapshot().frame?.rearSurface, null);
  h.advance(10);
  runner.send(h.frame(4, 1, { rearSurface: rearSurface(4, { roi: [120, 180, 641, 480] }) }));
  assert.equal(h.bridge.snapshot().frame?.rearSurface, null);
  h.advance(10);
  runner.send(h.frame(5, 1, { rearSurface: rearSurface(5, { distanceM: null, state: 'unknown' }) }));
  const current = h.bridge.snapshot();
  assert.equal(current.frame?.rearSurface?.state, 'unknown');
  h.advance(current.deadlineMonoMs! - h.now());
  assert.equal(h.bridge.snapshot().current, false);
  assert.equal(h.bridge.snapshot().frame?.rearSurface, null);
});

test('空间摘要同帧生效，缺字段、错帧、暂停及过期时撤下', (t) => {
  const h = setup();
  h.bridge.control('start', 'replay');
  const runner = h.runners[0];
  t.after(() => { h.bridge.shutdown(); runner.emit('close', 0); });
  h.status(runner, 'running');
  h.pong(runner);
  const corridorEvidence = (seq: number) => ({
    sourceRef: `box-session:epoch1:${seq}`, profileId: 'profile-candidate-1',
    scope: [-0.4, 0.4, 0.5, 1.5], analysisHeightM: 1.7,
    observedCells: 8, totalCells: 12, completeHeightCells: 10,
    floorCells: 9, missingFloorCells: 3, missingHeightCells: 2,
    blockedCells: 2, measuredEdgeSeparationM: null,
    status: 'unknown', movementPermission: false,
  });
  runner.send(h.frame(1, 1, { corridorEvidence: corridorEvidence(1) }));
  assert.deepEqual(h.bridge.snapshot().frame?.corridorEvidence, corridorEvidence(1));
  h.advance(10);
  runner.send(h.frame(2, 1));
  assert.equal(h.bridge.snapshot().frame?.corridorEvidence, null);
  h.advance(10);
  runner.send(h.frame(3, 1, { corridorEvidence: corridorEvidence(2) }));
  assert.equal(h.bridge.snapshot().frame?.corridorEvidence, null);
  h.advance(10);
  runner.send(h.frame(4, 1, { corridorEvidence: corridorEvidence(4) }));
  const current = h.bridge.snapshot();
  assert.deepEqual(current.frame?.corridorEvidence, corridorEvidence(4));
  h.advance(current.deadlineMonoMs! - h.now());
  assert.equal(h.bridge.snapshot().frame?.corridorEvidence, null);
  h.advance(10);
  runner.send(h.frame(5, 1, { corridorEvidence: corridorEvidence(5) }));
  assert.deepEqual(h.bridge.snapshot().frame?.corridorEvidence, corridorEvidence(5));
  h.bridge.control('pause');
  assert.equal(h.bridge.snapshot().frame?.corridorEvidence, null);
  h.status(runner, 'paused');
  assert.equal(h.bridge.snapshot().frame?.corridorEvidence, null);
});

test('保存的走廊彩深图经 Python frame 输出后可由正常桥接入口接收', (t) => {
  const message = JSON.parse(readFileSync(new URL('./fixtures/classroom-gap-recorded.json', import.meta.url), 'utf8'));
  const h = setup();
  h.bridge.control('start', 'replay');
  const runner = h.runners[0];
  t.after(() => { h.bridge.shutdown(); runner.emit('close', 0); });
  h.status(runner, 'running', message.session);
  h.pong(runner, message.emittedNs / 1e6 - h.now());
  runner.send(message);
  const snapshot = h.bridge.snapshot();
  assert.equal(snapshot.current, true);
  assert.equal(snapshot.frame?.gapEvidence?.baselinePx, 146);
  assert.equal(snapshot.frame?.gapEvidence?.currentPx, 57);
  assert.equal(snapshot.frame?.gapEvidence?.reason, 'occlusion');
  assert.deepEqual(snapshot.frame?.gapEvidence?.span, [270, 301, 328, 301]);
  assert.equal(snapshot.audio, null);
});

test('未收到pong仍每两秒保活，迟到握手不使旧结果恢复', (t) => {
  const h = setup();
  h.bridge.control('start', 'replay');
  const runner = h.runners[0];
  t.after(() => { h.bridge.shutdown(); runner.emit('close', 0); });
  h.status(runner, 'running');
  const first = JSON.parse(runner.writes[0]);
  h.advance(2_000);
  h.bridge.ping();
  h.advance(2_000);
  h.bridge.ping();
  assert.equal(runner.writes.filter(x => JSON.parse(x).action === 'ping').length, 3);
  runner.send({kind: 'pong', id: first.id, boxNs: 5_100_000_000});
  assert.equal(h.bridge.snapshot().current, false);
  h.bridge.ping();
  h.pong(runner);
  runner.send(h.frame(1, 1));
  assert.equal(h.bridge.snapshot().current, true);
});

test('迟到旧pong不会覆盖较新的有效校时', (t) => {
  const h = setup();
  h.bridge.control('start', 'replay');
  const runner = h.runners[0];
  t.after(() => { h.bridge.shutdown(); runner.emit('close', 0); });
  h.status(runner, 'running');
  const old = JSON.parse(runner.writes[0]);
  h.advance(2_000);
  h.bridge.ping();
  h.pong(runner);
  runner.send(h.frame(1, 1));
  const valid = h.bridge.snapshot();
  runner.send({kind: 'pong', id: old.id, boxNs: 1_100_000_000});
  assert.equal(h.bridge.snapshot().current, true);
  assert.equal(h.bridge.snapshot().deadlineMonoMs, valid.deadlineMonoMs);
});

test('播放器回执同会话单调；暂停结束不复活旧声音', () => {
  const h = setup();
  h.bridge.control('start', 'replay');
  const runner = h.runners[0];
  h.status(runner, 'running');
  const audio = (seq: number, epoch: number, state: string, phrase: string,
    session = 'box-session') => runner.send({ kind: 'audio', session, mode: 'replay',
    sourceEpoch: epoch, seq, state, phrase, text: phrase, boxNs: 1_000_000_000 + seq });
  audio(1, 1, 'started', 'candidate');
  assert.equal(h.bridge.snapshot().audio?.phrase, 'candidate');
  audio(2, 1, 'started', 'candidate', 'wrong-session');
  assert.equal(h.bridge.snapshot().audio?.seq, 1);
  h.bridge.control('pause');
  assert.equal(h.bridge.snapshot().audio, null);
  audio(2, 1, 'completed', 'candidate');
  assert.equal(h.bridge.snapshot().audio, null);
  h.status(runner, 'paused');
  audio(3, 1, 'started', 'paused');
  assert.equal(h.bridge.snapshot().audio?.phrase, 'paused');
  h.bridge.control('resume');
  assert.equal(h.bridge.snapshot().audio, null);
  h.status(runner, 'calibrating');
  audio(4, 1, 'completed', 'paused');
  assert.equal(h.bridge.snapshot().audio, null);
  audio(5, 2, 'started', 'resumed');
  assert.equal(h.bridge.snapshot().audio?.phrase, 'resumed');
  h.status(runner, 'running');
  audio(6, 1, 'started', 'candidate');
  assert.equal(h.bridge.snapshot().audio?.phrase, 'resumed');
  h.bridge.control('stop');
  assert.equal(h.bridge.snapshot().audio, null);
  audio(7, 2, 'started', 'ended');
  assert.equal(h.bridge.snapshot().audio?.phrase, 'ended');
  audio(8, 2, 'cancelled', 'candidate');
  assert.equal(h.bridge.snapshot().audio?.phrase, 'ended');
  h.status(runner, 'ended');
  runner.emit('close', 0);
});

test('语音恢复须新轮真实回执及重新观察；语音结束及时撤旧展示', (t) => {
  const h = setup();
  h.bridge.control('start', 'replay');
  const runner = h.runners[0];
  t.after(() => { h.bridge.shutdown(); runner.emit('close', 0); });
  h.status(runner, 'running');
  h.pong(runner);
  runner.send(h.frame(1, 1));
  h.bridge.control('pause');
  h.status(runner, 'paused');
  const audio = (seq: number, epoch: number, phrase: string,
    state = 'started', session = 'box-session') => runner.send({
      kind: 'audio', session, mode: 'replay', sourceEpoch: epoch,
      seq, state, phrase, text: phrase, boxNs: 1_000_000_000 + seq,
    });
  audio(1, 2, 'resumed', 'started', 'wrong-session');
  audio(1, 1, 'resumed');
  h.status(runner, 'running');
  assert.equal(h.bridge.snapshot().phase, 'paused');
  // 实录顺序：resumed起播→calibrating→running→新epoch帧。
  audio(2, 2, 'resumed');
  assert.equal(h.bridge.snapshot().phase, 'resuming');
  assert.equal(h.bridge.snapshot().current, false);
  h.status(runner, 'running');
  assert.equal(h.bridge.snapshot().phase, 'resuming');
  h.status(runner, 'calibrating');
  h.status(runner, 'running');
  assert.equal(h.bridge.snapshot().current, false);
  h.bridge.ping();
  h.pong(runner);
  h.advance(1);
  runner.send(h.frame(2, 2));
  const resumed = h.bridge.snapshot();
  assert.equal(resumed.current, true, JSON.stringify({ phase: resumed.phase,
    reportedState: resumed.reportedState, message: resumed.message,
    clockStatus: resumed.clockStatus, frameState: resumed.frame?.state,
    deadline: resumed.deadlineMonoMs, now: h.now() }));
  assert.equal(h.bridge.snapshot().audio?.phrase, 'resumed');
  audio(3, 2, 'paused');
  h.status(runner, 'paused');
  // 迟到的同轮继续完播不能在第二次暂停后再恢复。
  audio(4, 2, 'resumed', 'completed');
  assert.equal(h.bridge.snapshot().phase, 'paused');
  audio(5, 3, 'resumed');
  h.status(runner, 'calibrating');
  h.status(runner, 'running');
  h.bridge.ping();
  h.pong(runner);
  runner.send(h.frame(3, 2));
  assert.equal(h.bridge.snapshot().current, false);
  h.advance(1);
  runner.send(h.frame(4, 3));
  assert.equal(h.bridge.snapshot().current, true);
  audio(6, 3, 'paused');
  h.status(runner, 'paused');
  audio(7, 3, 'ended');
  assert.equal(h.bridge.snapshot().phase, 'stopping');
  assert.equal(h.bridge.snapshot().audio?.phrase, 'ended');
  audio(8, 3, 'ended', 'completed');
  h.status(runner, 'ended');
  assert.equal(h.bridge.snapshot().phase, 'ended');
  assert.equal(h.bridge.snapshot().audio?.state, 'completed');
});

test('SSH异常退出清除旧started播放器回执', () => {
  const h = setup();
  h.bridge.control('start', 'replay');
  const runner = h.runners[0];
  h.status(runner, 'running');
  runner.send({ kind: 'audio', session: 'box-session', mode: 'replay',
    sourceEpoch: 1, seq: 1, state: 'started', phrase: 'candidate',
    text: '候选', boxNs: 1_000_000_000 });
  assert.equal(h.bridge.snapshot().audio?.state, 'started');
  runner.emit('close', 255);
  assert.equal(h.bridge.snapshot().audio, null);
});

test('建立参考时暂停立即撤，继续需重新标定及新epoch', () => {
  const h = setup();
  h.bridge.control('start', 'replay');
  const runner = h.runners[0];
  h.status(runner, 'calibrating');
  h.bridge.control('pause');
  h.status(runner, 'running');
  assert.equal(h.bridge.snapshot().phase, 'pausing');
  h.status(runner, 'paused');
  assert.equal(h.bridge.snapshot().reportedState, 'paused');
  h.bridge.control('resume');
  h.status(runner, 'running');
  assert.notEqual(h.bridge.snapshot().phase, 'running');
  h.status(runner, 'calibrating');
  h.status(runner, 'running');
  h.bridge.ping();
  h.pong(runner);
  runner.send(h.frame(1, 1));
  assert.equal(h.bridge.snapshot().current, true);
  h.bridge.control('pause');
  assert.equal(h.bridge.snapshot().current, false);
  h.status(runner, 'paused');
  h.bridge.control('resume');
  h.status(runner, 'calibrating');
  h.status(runner, 'running');
  h.bridge.ping();
  h.pong(runner);
  h.advance(1);
  runner.send(h.frame(2, 1));
  assert.equal(h.bridge.snapshot().current, false);
  h.advance(1);
  runner.send(h.frame(3, 2));
  assert.equal(h.bridge.snapshot().current, true);
  h.bridge.shutdown();
  runner.emit('close', 0);
});

test('错会话/乱序/错epoch及无效源引用撤旧候选', () => {
  const h = setup();
  h.bridge.control('start', 'replay');
  const runner = h.runners[0];
  h.status(runner, 'running');
  h.pong(runner);
  runner.send(h.frame(1, 1));
  assert.equal(h.bridge.snapshot().current, true);
  runner.send(h.frame(2, 1, { session: 'wrong' }));
  assert.equal(h.bridge.snapshot().current, false);
  h.bridge.ping();
  h.pong(runner);
  h.advance(1);
  runner.send(h.frame(3, 2));
  assert.equal(h.bridge.snapshot().current, true);
  runner.send(h.frame(2, 2));
  assert.equal(h.bridge.snapshot().current, false);
  h.bridge.ping();
  h.pong(runner);
  h.advance(1);
  runner.send(h.frame(4, 1));
  assert.equal(h.bridge.snapshot().current, false);
  h.bridge.ping();
  h.pong(runner);
  h.advance(1);
  runner.send(h.frame(5, 3, {
    candidate: { span: [293, 261, 426, 261], sourceRef: 'old-frame' },
  }));
  assert.equal(h.bridge.snapshot().current, false);
  h.bridge.shutdown();
  runner.emit('close', 0);
});

test('SSH error/close可重启，旧子进程迟到消息无效；stop等待结束', () => {
  const h = setup();
  h.bridge.control('start', 'replay');
  const old = h.runners[0];
  old.emit('error', new Error('ENOENT'));
  assert.equal(h.bridge.snapshot().processActive, false);
  h.bridge.control('start', 'replay');
  const current = h.runners[1];
  h.status(old, 'running');
  assert.equal(h.bridge.snapshot().session, null);
  h.status(current, 'running', 'new-session');
  h.bridge.control('stop');
  assert.equal(h.bridge.snapshot().phase, 'stopping');
  h.status(current, 'running', 'new-session');
  assert.equal(h.bridge.snapshot().phase, 'stopping');
  h.status(current, 'ended', 'new-session');
  assert.equal(h.bridge.snapshot().phase, 'ended');
  current.emit('close', 0);
  assert.equal(h.bridge.snapshot().processActive, false);
});

test('stdin断管后仍占用本轮进程位，直到close才能再开始', () => {
  const h = setup();
  h.bridge.control('start', 'replay');
  const runner = h.runners[0];
  let kills = 0;
  runner.kill = () => { kills += 1; return true; };
  runner.stdin.emit('error', new Error('EPIPE'));
  assert.equal(h.bridge.snapshot().phase, 'stopping');
  assert.equal(h.bridge.snapshot().processActive, true);
  assert.ok(kills >= 1);
  assert.throws(() => h.bridge.control('start', 'replay'), /进程尚未结束/);
  runner.emit('close', 1);
  assert.equal(h.bridge.snapshot().processActive, false);
  h.bridge.control('start', 'replay');
  h.bridge.shutdown();
  h.runners[1].emit('close', 0);
});

test('隔离HTTP只接受loopback Host与同源Origin，不接收任意操作字段', async () => {
  const h = setup();
  const { server, shutdown } = createDashboardServer({
    token: 'isolated-classroom-token',
    distPath: 'E:/AI_Eyes/AI_Visualization/View_Code/dist', classroom: h.bridge,
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  try {
    assert.equal((await fetch(base + '/api/classroom')).status, 200);
    const post = (origin: string, data: object) => fetch(base + '/api/classroom/control', {
      method: 'POST', headers: { 'Content-Type': 'application/json', Origin: origin },
      body: JSON.stringify(data),
    });
    assert.equal((await post('http://evil.test', { action: 'start', mode: 'replay' })).status, 403);
    assert.equal((await post(base, { action: 'start', mode: 'other' })).status, 422);
    assert.equal((await post(base, { action: 'start', mode: 'replay', script: '/tmp/x' })).status, 422);
    assert.equal((await post(base, { action: 'start', mode: 'replay' })).status, 200);
    assert.equal(h.runners.length, 1);
    assert.equal((await post(base, { action: 'start', mode: 'replay' })).status, 409);
  } finally {
    const closed = once(server, 'close');
    shutdown();
    server.closeAllConnections();
    await closed;
    h.runners[0]?.emit('close', 0);
  }
});
