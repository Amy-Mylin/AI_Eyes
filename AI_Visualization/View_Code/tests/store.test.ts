import assert from 'node:assert/strict';
import test from 'node:test';
import { StateStore } from '../server/store.ts';
import { eventSchema } from '../shared/protocol.ts';

const epoch = Date.parse('2026-10-23T12:00:00Z');
const at = new Date(epoch).toISOString();
const png =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jqS8AAAAASUVORK5CYII=';
function setup() {
  let clock = epoch;
  const store = new StateStore(() => clock);
  store.startSession({ sessionId: 's1', label: '隔离自动化测试', mode: 'test' });
  let seq = 0;
  const send = (type: string, data: object, sourceId = 'producer', extra = {}) =>
    store.acceptEvent({
      version: 1,
      sessionId: 's1',
      sourceId,
      seq: ++seq,
      at,
      type,
      data,
      ...extra,
    });
  send('task', {
    taskId: 't1',
    mode: 'navigation',
    status: 'active',
    executor: 'test',
    title: 'test',
  });
  const frame = (frameId: string, seqNumber: number, overrides = {}) =>
    store.acceptFrame({
      version: 1,
      sessionId: 's1',
      sourceId: 'camera',
      seq: seqNumber,
      at,
      frameId,
      taskId: 't1',
      width: 1,
      height: 1,
      mimeType: 'image/png',
      dataBase64: png,
      displayAllowed: true,
      ...overrides,
    });
  return {
    store,
    send,
    frame,
    advance: (value: number) => {
      clock += value;
    },
  };
}

test('空服务不伪造设备、画面、模型或播放成功', () => {
  const state = new StateStore().snapshot();
  assert.equal(state.session, null);
  assert.deepEqual(state.sources, {});
  assert.equal(state.frame, null);
  assert.equal(state.metrics, null);
  assert.deepEqual(state.speech, []);
});

test('拒绝乱序、旧会话、旧任务和过期时钟，不覆盖当前状态', () => {
  const { store, send, advance } = setup();
  const heartbeat = { role: 'glasses', name: 'device', status: 'ready' };
  send('heartbeat', heartbeat);
  assert.throws(() => send('heartbeat', heartbeat, 'producer', { seq: 1 }), /序号/);
  assert.throws(() => send('heartbeat', heartbeat, 'producer', { sessionId: 'wrong' }), /会话/);
  assert.throws(
    () =>
      send('speech', {
        taskId: 'old',
        utteranceId: 'u1',
        text: '不要展示',
        purpose: 'system',
        displayAllowed: true,
      }),
    /任务/,
  );
  advance(61_000);
  assert.throws(() => send('heartbeat', heartbeat), /采集时间/);
  assert.equal(store.snapshot().task?.taskId, 't1');
  assert.equal(store.snapshot().speech.length, 0);
});

test('语音生成不等于播放，回执需要对应语音及新鲜的播放端心跳', () => {
  const { store, send, advance } = setup();
  send('speech', {
    taskId: 't1',
    utteranceId: 'u1',
    text: '已生成',
    purpose: 'navigation',
    displayAllowed: true,
  });
  assert.equal(store.snapshot().speech[0].playback, undefined);
  const playback = { taskId: 't1', utteranceId: 'u1', state: 'started', output: 'glasses' };
  assert.throws(() => send('playback', playback), /播放回执/);
  send('heartbeat', { role: 'glasses', name: 'device', status: 'ready' });
  send('playback', playback);
  assert.equal(store.snapshot().speech[0].playback?.state, 'started');
  send('playback', { ...playback, state: 'completed' });
  assert.throws(() => send('playback', playback), /已结束/);
  assert.throws(() => send('playback', { ...playback, utteranceId: 'unknown' }), /没有对应语音/);
  send('speech', {
    taskId: 't1',
    utteranceId: 'u2',
    text: '第二句',
    purpose: 'navigation',
    displayAllowed: true,
  });
  advance(11_000);
  assert.throws(() => send('playback', { ...playback, utteranceId: 'u2' }), /心跳过期/);
});

test('图片缓存有界，识别结果必须引用现存画面，帧 ID 不能覆盖复用', () => {
  const { store, send, frame } = setup();
  for (let i = 1; i <= 4; i++) frame(`f${i}`, i);
  assert.equal(store.image('f1', 's1'), undefined);
  assert.ok(store.image('f4', 's1'));
  assert.equal(store.image('f4', 'wrong'), undefined);
  assert.throws(() => frame('f4', 5), /不可复用/);
  const data = {
    taskId: 't1',
    frameId: 'f1',
    objects: [],
    severity: 'uncertain',
    summary: 'test',
    evidence: [],
  };
  assert.throws(() => send('perception', data), /画面已不存在/);
  send('perception', { ...data, frameId: 'f4' }, 'camera');
  assert.equal(store.snapshot().perception?.frameId, 'f4');
});

test('拒绝未授权图片、签名伪造和延迟到达的旧帧', () => {
  const { frame, store } = setup();
  assert.throws(() => frame('a', 1, { displayAllowed: false }));
  assert.throws(
    () => frame('b', 2, { dataBase64: Buffer.from('not image').toString('base64') }),
    /签名/,
  );
  assert.throws(() => frame('b2', 2, { width: 2 }), /图片尺寸/);
  frame('c', 3);
  assert.throws(() => frame('d', 4, { at: new Date(epoch - 1000).toISOString() }), /旧帧/);
  assert.equal(store.snapshot().frame?.frameId, 'c');
});

test('任务和会话切换清空历史判断，结束共享立即撤销图片读取', () => {
  const { store, send, frame } = setup();
  frame('f1', 1);
  send('assistance', {
    taskId: 't1',
    requestId: 'r1',
    status: 'ended',
    videoSharing: false,
    audioConnected: false,
  });
  assert.equal(store.snapshot().frame, null);
  assert.equal(store.image('f1', 's1'), undefined);
  send('task', { taskId: 't2', mode: 'vision', status: 'active', executor: 'test', title: 'new' });
  assert.equal(store.snapshot().assistance, null);
  assert.throws(
    () =>
      send('task', {
        taskId: 't1',
        mode: 'vision',
        status: 'active',
        executor: 'test',
        title: 'old',
      }),
    /不可复用/,
  );
  store.startSession({ sessionId: 's2', label: 'new', mode: 'test' });
  assert.equal(store.snapshot().task, null);
  assert.deepEqual(store.snapshot().sources, {});
  assert.throws(
    () => store.startSession({ sessionId: 's1', label: 'old', mode: 'test' }),
    /不可复用/,
  );
});

test('未授权文本在服务端脱敏，读取接口没有原文', () => {
  const { store, send } = setup();
  send('dialogue', {
    taskId: 't1',
    messageId: 'm1',
    speaker: 'user',
    text: '私密内容',
    status: 'final',
    displayAllowed: false,
  });
  send('speech', {
    taskId: 't1',
    utteranceId: 'u1',
    text: '另一段私密内容',
    purpose: 'companion',
    displayAllowed: false,
  });
  assert.ok(!JSON.stringify(store.snapshot()).includes('私密内容'));
});

test('坐标、识别框与枚举严格校验，未知字段不会静默通过', () => {
  const event = {
    version: 1,
    sessionId: 's',
    sourceId: 'src',
    seq: 1,
    at,
    type: 'navigation',
    data: {
      taskId: 't',
      status: 'guiding',
      destination: 'test',
      crs: 'WGS84',
      route: [[200, 99]],
      stage: 'test',
    },
  };
  assert.equal(eventSchema.safeParse(event).success, false);
  assert.equal(
    eventSchema.safeParse({ ...event, data: { ...event.data, route: [[118, 24]] } }).success,
    true,
  );
  assert.equal(eventSchema.safeParse({ ...event, random: true }).success, false);
  const { send, frame } = setup();
  frame('f1', 1);
  assert.throws(() =>
    send('perception', {
      taskId: 't1',
      frameId: 'f1',
      severity: 'info',
      summary: 'test',
      evidence: [],
      objects: [{ id: 'o', label: 'bad', kind: 'path', box: [0.9, 0, 0.5, 1] }],
    }),
  );
});
