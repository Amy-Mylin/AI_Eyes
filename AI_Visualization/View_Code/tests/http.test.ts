import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { once } from 'node:events';
import type { AddressInfo } from 'node:net';
import { createDashboardServer } from '../server/http.ts';

test('隔离 HTTP 集成：鉴权、真实协议传输、SSE、重连快照、媒体撤回和静态页面', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'micro-light-test-'));
  await writeFile(join(dir, 'index.html'), '<!doctype html><title>test</title>');
  const token = 'only-for-this-isolated-test';
  const { server, shutdown } = createDashboardServer({ token, distPath: dir });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  const post = (path: string, body: unknown, auth = true) =>
    fetch(base + path, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(auth ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify(body),
    });
  const abort = new AbortController();
  try {
    assert.equal((await fetch(base + '/api/health')).status, 200);
    assert.equal((await post('/api/session', {}, false)).status, 401);
    assert.equal(
      (await post('/api/session', { sessionId: 's', label: 'isolated', mode: 'test' })).status,
      200,
    );
    const stream = await fetch(base + '/api/stream', { signal: abort.signal });
    const reader = stream.body!.getReader();
    const first = new TextDecoder().decode((await reader.read()).value);
    assert.match(first, /event: snapshot/);
    assert.match(first, /"mode":"test"/);
    const envelope = { version: 1, sessionId: 's', sourceId: 'test', at: new Date().toISOString() };
    assert.equal(
      (
        await post('/api/events', {
          ...envelope,
          seq: 1,
          type: 'task',
          data: { taskId: 't', mode: 'vision', status: 'active', executor: 'test', title: 'test' },
        })
      ).status,
      200,
    );
    // 固定测试图片仅在隔离端口发送，主服务不会加载测试资料。
    const png =
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jqS8AAAAASUVORK5CYII=';
    assert.equal(
      (
        await post('/api/frames', {
          ...envelope,
          seq: 1,
          frameId: 'f',
          taskId: 't',
          width: 1,
          height: 1,
          mimeType: 'image/png',
          dataBase64: png,
          displayAllowed: true,
        })
      ).status,
      200,
    );
    const snapshot = await (await fetch(base + '/api/snapshot')).json();
    assert.equal(snapshot.frame.frameId, 'f');
    assert.equal(snapshot.task.taskId, 't');
    assert.equal((await fetch(base + snapshot.frame.url)).headers.get('content-type'), 'image/png');
    assert.equal((await fetch(base + '/api/frames/f?session=wrong')).status, 404);
    assert.equal(
      (
        await post('/api/events', {
          ...envelope,
          seq: 2,
          type: 'assistance',
          data: {
            taskId: 't',
            requestId: 'r',
            status: 'ended',
            videoSharing: false,
            audioConnected: false,
          },
        })
      ).status,
      200,
    );
    assert.equal((await fetch(base + snapshot.frame.url)).status, 404);
    assert.equal((await post('/api/events', { invalid: true })).status, 422);
    assert.equal((await fetch(base)).status, 200);
    assert.match(
      (await fetch(base)).headers.get('content-security-policy')!,
      /frame-ancestors 'none'/,
    );
    assert.equal((await fetch(base + '/missing.png')).status, 404);
    await reader.cancel();
  } finally {
    abort.abort();
    const closed = once(server, 'close');
    shutdown();
    server.closeAllConnections();
    await closed;
    // 该目录由 mkdtemp 在本测试中独占创建。
    await rm(dir, { recursive: true });
  }
});
