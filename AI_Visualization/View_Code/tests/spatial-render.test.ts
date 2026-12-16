import assert from 'node:assert/strict';
import test from 'node:test';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { SystemEvidencePanel } from '../src/App.tsx';
import { emptySnapshot } from '../shared/protocol.ts';
import { readFileSync } from 'node:fs';

const fixture = JSON.parse(readFileSync(new URL(
  '../../方案讨论/验证样本/空间开发候选上游投影.json', import.meta.url,
), 'utf8'));
const start = Date.parse('2026-11-10T10:00:00Z');
const at = (ms: number) => new Date(ms).toISOString();
const state = emptySnapshot();
state.serverAt = at(start);
state.session = { sessionId: 'display-review', label: '开发测试',
  mode: 'test', startedAt: at(start) };
state.pose = {
  taskId: 't1', sourceRef: '同源位姿', sourceFrameId: 'f3',
  tracking: 'tracking', referenceEpoch: 1, reason: 'ok',
  coordinateFrame: 'rgb_optical_x_right_y_down_z_forward',
  sourceSessionId: 'synthetic-session',
  transform: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
  at: at(start), receivedAt: at(start), sourceId: 'pose',
  validUntil: at(start + 500),
};
state.spatial = {
  ...fixture.detour, at: at(start), receivedAt: at(start),
  sourceId: 'spatial', validUntil: at(start + 300),
};
const render = (now: number) => renderToStaticMarkup(
  React.createElement(SystemEvidencePanel, {
    state: { ...state, serverAt: at(now) }, now, connected: true, privateView: true,
  }),
);

test('React空间卡到期即撤路径与方向，未知清除并可由新证据恢复', () => {
  const before = render(start + 100);
  assert.match(before, /镜头左侧候选/);
  assert.match(before, /polyline/);
  assert.match(before, /网格 0.05 米/);
  assert.match(before, /开发测试，非行动许可/);
  const expired = render(start + 300);
  assert.doesNotMatch(expired, /polyline/);
  assert.doesNotMatch(expired, /镜头左侧候选/);
  state.spatial = {
    ...fixture.unknown, at: at(start + 310), receivedAt: at(start + 310),
    sourceId: 'spatial', validUntil: at(start + 310),
  };
  const unknown = render(start + 310);
  assert.match(unknown, /上游最近报告/);
  assert.doesNotMatch(unknown, /polyline/);
  state.spatial = {
    ...fixture.detour, sourceFrameId: 'f5',
    developmentDecision: {
      ...fixture.detour.developmentDecision,
      sourceFrameId: 'f5', poseSourceFrameId: 'f5',
    },
    at: at(start + 320), receivedAt: at(start + 320),
    sourceId: 'spatial', validUntil: at(start + 620),
  };
  state.pose = { ...state.pose!, sourceFrameId: 'f5',
    at: at(start + 320), receivedAt: at(start + 320), validUntil: at(start + 820) };
  assert.match(render(start + 321), /polyline/);
});
