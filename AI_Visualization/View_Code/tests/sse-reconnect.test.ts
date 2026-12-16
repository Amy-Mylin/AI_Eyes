import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { once } from 'node:events';
import type { AddressInfo } from 'node:net';
import { createDashboardServer } from '../server/http.ts';
import { perceptionFresh } from '../shared/freshness.ts';
import type { Snapshot } from '../shared/protocol.ts';

const png =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jqS8AAAAASUVORK5CYII=';

async function firstSnapshot(
  response: Response, keepOpen = false,
): Promise<{ snapshot: Snapshot; reader: ReadableStreamDefaultReader<Uint8Array> }> {
  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let text = '';
  for (;;) {
    const part = await reader.read();
    if (part.done) throw Error('SSE 在快照前关闭');
    text += decoder.decode(part.value);
    const match = text.match(/event: snapshot\ndata: ([^\n]+)\n\n/);
    if (match) {
      if (!keepOpen) await reader.cancel();
      return { snapshot: JSON.parse(match[1]) as Snapshot, reader };
    }
  }
}

test('观察者断开重连不改服务状态，不续期旧帧；新来源帧恢复', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'eyes-sse-reconnect-'));
  await writeFile(join(dir, 'index.html'), '<!doctype html><title>test</title>');
  const token = 'isolated-sse-reconnect-token';
  const { server, shutdown } = createDashboardServer({ token, distPath: dir });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  const post = async (path: string, body: object) => {
    const response = await fetch(base + path, {
      method: 'POST', headers: {
        'Content-Type': 'application/json', Authorization: `Bearer ${token}`,
      }, body: JSON.stringify(body),
    });
    assert.equal(response.status, 200, await response.text());
  };
  const snapshot = async () => (await (await fetch(base + '/api/snapshot')).json()) as Snapshot;
  const makeEvent = (sourceId: string, seq: number, type: string, data: object) => ({
    version: 1, sessionId: 'sse-session', sourceId, seq,
    at: new Date().toISOString(), type, data,
  });
  try {
    await post('/api/session', {
      sessionId: 'sse-session', label: '隔离观察断线', mode: 'replay',
    });
    const observer = new AbortController();
    const stream = await fetch(base + '/api/stream', { signal: observer.signal });
    const initial = await firstSnapshot(stream, true);
    assert.equal(initial.snapshot.session?.sessionId, 'sse-session');
    await post('/api/events', makeEvent('controller', 1, 'task', {
      taskId: 't1', mode: 'navigation', status: 'active',
      executor: 'isolated-test', title: '断线独立性',
    }));
    await post('/api/frames', {
      version: 1, sessionId: 'sse-session', sourceId: 'camera', seq: 1,
      at: new Date().toISOString(), frameId: 'f1', taskId: 't1',
      width: 1, height: 1, mimeType: 'image/png',
      dataBase64: png, displayAllowed: true,
    });
    await post('/api/events', makeEvent('camera', 1, 'perception', {
      taskId: 't1', frameId: 'f1', objects: [], severity: 'uncertain',
      summary: '真实结果时效逻辑测试', evidence: [],
      sourceRemainingMs: 180,
    }));
    const before = await snapshot();
    assert.equal(perceptionFresh(before, Date.now(), true), true);
    const originalDeadline = before.perception?.validUntil;
    observer.abort();
    await assert.rejects(initial.reader.read());
    const afterDisconnect = await snapshot();
    assert.equal(afterDisconnect.revision, before.revision);
    assert.equal(afterDisconnect.task?.status, 'active');
    assert.equal(afterDisconnect.frame?.frameId, 'f1');
    assert.equal(perceptionFresh(afterDisconnect, Date.now(), false), false);
    await new Promise((resolve) => setTimeout(resolve, 220));
    const { snapshot: reconnect } = await firstSnapshot(await fetch(base + '/api/stream'));
    assert.equal(reconnect.perception?.validUntil, originalDeadline);
    assert.equal(perceptionFresh(reconnect, Date.now(), true), false);
    assert.equal(reconnect.task?.status, 'active');
    await post('/api/frames', {
      version: 1, sessionId: 'sse-session', sourceId: 'camera', seq: 2,
      at: new Date().toISOString(), frameId: 'f2', taskId: 't1',
      width: 1, height: 1, mimeType: 'image/png',
      dataBase64: png, displayAllowed: true,
    });
    await post('/api/events', makeEvent('camera', 2, 'perception', {
      taskId: 't1', frameId: 'f2', objects: [], severity: 'uncertain',
      summary: '新原始帧已恢复', evidence: [], sourceRemainingMs: 250,
    }));
    const restored = await snapshot();
    assert.equal(restored.perception?.frameId, 'f2');
    assert.equal(perceptionFresh(restored, Date.now(), true), true);
  } finally {
    const closed = once(server, 'close');
    shutdown();
    server.closeAllConnections();
    await closed;
    await rm(dir, { recursive: true });
  }
});
