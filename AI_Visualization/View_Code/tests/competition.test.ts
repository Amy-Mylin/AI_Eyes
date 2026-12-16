import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import {
  audioRelation, currentFrameVisible, displayAudioRelation, frameKey, mapDeadline,
} from '../src/competitionState.ts';

const root = new URL('../dist/competition/', import.meta.url);
const history = JSON.parse(readFileSync(fileURLToPath(
  new URL('history.json', root)), 'utf8'));

test('三帧历史从同源存档保留未知、完播、取消和深度坐标', () => {
  assert.equal(history.schema, 'ai-eyes-competition-history.v1');
  assert.deepEqual(history.frames.map((item: { seq: number }) => item.seq),
    [3435, 3439, 3580]);
  const [unknown, played, cancelled] = history.frames;
  assert.equal(unknown.state, 'unknown');
  assert.equal(unknown.audioEvent, null);
  assert.equal(unknown.bbox, null);
  assert.equal(played.depthM, 1.176);
  assert.deepEqual(played.bbox, [323, 320, 357, 395]);
  assert.equal(played.audioEvent.sourceSeq, 3439);
  assert.equal(played.audioEvent.terminal.state, 'completed');
  assert.equal(played.audioEvent.terminal.text, '停！');
  assert.equal(played.latencyMs, 212.3);
  assert.equal(played.playedMs, 392.8);
  assert.equal(cancelled.audioEvent.sourceSeq, 3580);
  assert.equal(cancelled.audioEvent.terminal.state, 'cancelled');
  assert.equal(cancelled.playedMs, 64.2);
  assert.equal(played.overlay, '/competition/f3439_rgb_audited_overlay.png');
  assert.equal(cancelled.overlay, null);
  assert.equal(history.scene.separateFromWearableSession, true);
});

test('最近回执只保留原来源；缺源序号、错会话/epoch和未来帧待确认', () => {
  const frame = { session: 's1', sourceEpoch: 2, seq: 12 };
  const audio = { session: 's1', sourceEpoch: 2, sourceSeq: 12,
    state: 'completed', text: '停！', phrase: 'blocked', seq: 4 };
  assert.equal(audioRelation(frame, audio), 'current');
  assert.equal(audioRelation({ ...frame, seq: 13 }, audio), 'recent');
  assert.equal(audioRelation(frame, { ...audio, sourceSeq: 13 }), 'unconfirmed');
  assert.equal(audioRelation(frame, { ...audio, sourceSeq: undefined }), 'unconfirmed');
  assert.equal(audioRelation(frame, { ...audio, session: 'other' }), 'unconfirmed');
  assert.equal(audioRelation(frame, { ...audio, sourceEpoch: 1 }), 'unconfirmed');
  assert.equal(displayAudioRelation(frame, audio, false), 'recent');
  assert.equal(displayAudioRelation(frame, audio, true), 'current');
});

test('GET传输年龄和同帧最早截止阻止旧结果复活', () => {
  const first = mapDeadline(1000, 1100, 1600);
  assert.equal(first, 1500);
  assert.equal(mapDeadline(1200, 1250, 1800, first), 1500);
  assert.equal(mapDeadline(1200, 1250, null, first), null);
  const frame = { session: 's1', sourceEpoch: 1, seq: 4 };
  assert.equal(currentFrameVisible({
    connected: true, current: true, now: 1500, deadline: first,
    frame, decodedKey: frameKey(frame),
  }), false);
  assert.equal(currentFrameVisible({
    connected: true, current: true, now: 1400, deadline: first,
    frame, decodedKey: frameKey(frame),
  }), true);
});

test('两JPEG未同key解码、断线及服务撤销均不显示当前标注', () => {
  const frame = { session: 's2', sourceEpoch: 3, seq: 9 };
  for (const input of [
    { connected: true, current: true, decodedKey: 's2:3:8' },
    { connected: false, current: true, decodedKey: frameKey(frame) },
    { connected: true, current: false, decodedKey: frameKey(frame) },
  ]) {
    assert.equal(currentFrameVisible({
      ...input, now: 1000, deadline: 1200, frame,
    }), false);
  }
  const next = { ...frame, seq: 10 };
  assert.equal(currentFrameVisible({
    connected: true, current: true, now: 1000, deadline: 1200,
    frame: next, decodedKey: frameKey(next),
  }), true);
});
