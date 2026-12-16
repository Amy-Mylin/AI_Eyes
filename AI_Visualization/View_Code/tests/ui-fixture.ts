import { readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { randomBytes } from 'node:crypto';
import type { AddressInfo } from 'node:net';
import { createDashboardServer } from '../server/http.ts';

// 仅人工浏览器回归使用；独立随机端口，绝不向正式 4317 服务写入测试数据。
if (!process.argv.includes('--confirm-isolated')) {
  throw new Error('仅限隔离UI验证，请显式传入 --confirm-isolated');
}
const token = randomBytes(24).toString('hex');
const { server, shutdown } = createDashboardServer({
  token,
  distPath: fileURLToPath(new URL('../dist', import.meta.url)),
});
const png = await readFile(fileURLToPath(new URL('../../素材/引入微光-logo.png', import.meta.url)));
await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
const metaPath = fileURLToPath(new URL('../.local/ui-test.json', import.meta.url));
await writeFile(metaPath, JSON.stringify({ url, pid: process.pid }));
console.log(`隔离UI验证：${url}，测试图片为项目Logo，不是设备画面。`);
async function post(path: string, data: unknown) {
  const response = await fetch(url + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
    body: JSON.stringify(data),
  });
  if (!response.ok)
    throw new Error(`测试夹具请求失败 ${response.status}: ${await response.text()}`);
}
await post('/api/session', {
  sessionId: 'ui-isolated',
  label: '隔离UI测试，非真实出行',
  mode: 'test',
});
let seq = 0;
let frame = 0;
const envelope = () => ({
  version: 1,
  sessionId: 'ui-isolated',
  sourceId: 'fixture',
  at: new Date().toISOString(),
});
async function event(type: string, data: object) {
  await post('/api/events', { ...envelope(), seq: ++seq, type, data });
}
await event('task', {
  taskId: 'ui-task',
  mode: 'navigation',
  status: 'active',
  executor: '隔离UI测试',
  title: '组件回归校验',
});
await event('dialogue', {
  taskId: 'ui-task',
  messageId: 'q',
  speaker: 'user',
  text: '界面校验：显示问题与关联画面',
  status: 'final',
  displayAllowed: true,
});
await event('dialogue', {
  taskId: 'ui-task',
  messageId: 'a',
  speaker: 'assistant',
  text: '界面校验：这是项目Logo测试图片。本段文字只验证显示链路，不是AI识别回答。',
  status: 'final',
  displayAllowed: true,
});
await event('heartbeat', { role: 'glasses', name: '测试播放端（非硬件）', status: 'ready' });
await event('speech', {
  taskId: 'ui-task',
  utteranceId: 'ui-speech',
  text: '界面校验：字幕和播放回执应分别显示。',
  purpose: 'system',
  displayAllowed: true,
});
await event('playback', {
  taskId: 'ui-task',
  utteranceId: 'ui-speech',
  state: 'completed',
  output: 'glasses',
});
await event('help', {
  taskId: 'ui-task',
  kind: 'report',
  status: 'requested',
  title: '界面校验：上报状态',
  detail: '仅验证组件，未向任何平台发送请求。',
});
const refresh = async () => {
  await event('heartbeat', { role: 'glasses', name: '测试播放端（非硬件）', status: 'ready' });
  await event('navigation', {
    taskId: 'ui-task',
    status: 'paused',
    destination: '测试目的地',
    crs: 'LOCAL',
    route: [
      [0, 0],
      [10, 0],
      [10, 10],
    ],
    position: [5, 0],
    stage: '组件测试，不能用于行走',
    steps: [],
  });
  await event('assistance', {
    taskId: 'ui-task',
    requestId: 'ui-help',
    status: 'connected',
    volunteerAlias: '测试别名',
    endpoint: 'app',
    videoSharing: true,
    audioConnected: true,
    detail: '组件测试，没有真实通话。',
  });
  const frameId = `ui-${++frame}`;
  await post('/api/frames', {
    ...envelope(),
    seq: frame,
    taskId: 'ui-task',
    frameId,
    width: png.readUInt32BE(16),
    height: png.readUInt32BE(20),
    mimeType: 'image/png',
    displayAllowed: true,
    dataBase64: png.toString('base64'),
  });
  await event('perception', {
    taskId: 'ui-task',
    frameId,
    severity: 'uncertain',
    summary: '界面校验：本图为Logo，不代表真实场景识别',
    evidence: ['用于检查图片和识别框是否按同一帧显示'],
    objects: [{ id: 'check', label: '测试标注', kind: 'target', box: [0.2, 0.2, 0.6, 0.6] }],
    nextAction: '测试模式，不提供行走建议',
  });
};
await refresh();
let busy = false;
const timer = setInterval(async () => {
  if (busy) return;
  busy = true;
  try {
    await refresh();
  } finally {
    busy = false;
  }
}, 1000);
const stop = () => {
  clearInterval(timer);
  shutdown();
};
process.on('SIGINT', stop);
process.on('SIGTERM', stop);
