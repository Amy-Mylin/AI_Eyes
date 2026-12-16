import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { timingSafeEqual } from 'node:crypto';
import { readFile, stat } from 'node:fs/promises';
import { extname, resolve, sep } from 'node:path';
import { ZodError } from 'zod';
import { InputError, StateStore } from './store.ts';
import { serveCampusSource } from './campusFiles.ts';
import { ClassroomBridge } from './classroom.ts';
import { spawnClassroomRunner } from './classroomRunner.ts';

type Options = {
  token: string; distPath: string; store?: StateStore;
  classroom?: ClassroomBridge;
};
const types: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
  '.json': 'application/json',
};

function json(response: ServerResponse, status: number, data: unknown) {
  response.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  response.end(JSON.stringify(data));
}

async function body(request: IncomingMessage, limit: number) {
  if (!request.headers['content-type']?.startsWith('application/json')) {
    throw new InputError(415, '请使用 application/json');
  }
  if (Number(request.headers['content-length']) > limit)
    throw new InputError(413, '请求体超过上限');
  const parts: Buffer[] = [];
  let size = 0;
  for await (const part of request) {
    size += part.length;
    if (size > limit) throw new InputError(413, '请求体超过上限');
    parts.push(part);
  }
  try {
    return JSON.parse(Buffer.concat(parts).toString('utf8'));
  } catch {
    throw new InputError(400, 'JSON 无法解析');
  }
}

export function createDashboardServer({
  token, distPath, store = new StateStore(),
  classroom = new ClassroomBridge({ spawnRunner: spawnClassroomRunner }),
}: Options) {
  const viewers = new Set<ServerResponse>();
  let dirty = false;
  let shuttingDown = false;
  const send = (client: ServerResponse) => {
    // 慢客户端直接重连获取最新快照，不让显示大屏拖住采集链路。
    if (client.destroyed || client.writableLength > 256_000) {
      viewers.delete(client);
      client.destroy();
      return;
    }
    client.write(`event: snapshot\ndata: ${JSON.stringify(store.snapshot())}\n\n`);
  };
  const flush = setInterval(() => {
    if (!dirty) return;
    dirty = false;
    for (const client of viewers) send(client);
  }, 100);
  const keepalive = setInterval(() => {
    for (const client of viewers) send(client);
  }, 5_000);
  flush.unref();
  keepalive.unref();

  const server = createServer(async (request, response) => {
    response.setHeader('X-Content-Type-Options', 'nosniff');
    response.setHeader('Referrer-Policy', 'no-referrer');
    response.setHeader('X-Frame-Options', 'DENY');
    const url = new URL(request.url ?? '/', 'http://localhost');
    try {
      if (url.pathname === '/api/classroom'
        || url.pathname === '/api/classroom/control') {
        const host = request.headers.host;
        const localPort = request.socket.localPort;
        const peer = request.socket.remoteAddress;
        const allowedHost = host === `127.0.0.1:${localPort}`
          || host === `localhost:${localPort}`
          || host === `[::1]:${localPort}`;
        const loopback = peer === '127.0.0.1' || peer === '::1'
          || peer === '::ffff:127.0.0.1';
        const expectedOrigin = `http://${host}`;
        const origin = request.headers.origin;
        if (!allowedHost || !loopback || origin && origin !== expectedOrigin) {
          throw new InputError(403, '教室入口仅允许同源本机访问');
        }
        if (url.pathname === '/api/classroom' && request.method === 'GET') {
          json(response, 200, classroom.snapshot());
          return;
        }
        if (url.pathname === '/api/classroom/control' && request.method === 'POST') {
          if (origin !== expectedOrigin)
            throw new InputError(403, '教室控制需要同源Origin');
          const input = await body(request, 1_024);
          if (!input || typeof input !== 'object' || Array.isArray(input)
            || Object.keys(input).some((key) => !['action', 'mode'].includes(key))
            || !['start', 'pause', 'resume', 'stop', 'confirm_scene'].includes(input.action)
            || input.mode !== undefined && !['live', 'replay'].includes(input.mode)) {
            throw new InputError(422, '教室操作字段无效');
          }
          json(response, 200, classroom.control(input.action, input.mode));
          return;
        }
        throw new InputError(405, '教室入口请求方法不支持');
      }
      if (request.method === 'GET' && url.pathname === '/api/health') {
        json(response, 200, {
          status: 'ok', protocolVersion: 1, role: 'visualization-only',
          campusDetailsVersion: 1, classroomVersion: 1,
          competitionVersion: 1,
        });
        return;
      }
      if (request.method === 'GET' && url.pathname === '/api/snapshot') {
        json(response, 200, store.snapshot());
        return;
      }
      if (request.method === 'GET' && url.pathname === '/api/stream') {
        if (viewers.size >= 12) throw new InputError(503, '大屏连接已达到上限');
        response.writeHead(200, {
          'Content-Type': 'text/event-stream',
          'Cache-Control': 'no-cache, no-transform',
          Connection: 'keep-alive',
          'X-Accel-Buffering': 'no',
        });
        response.write('retry: 2000\n\n');
        viewers.add(response);
        send(response);
        response.on('close', () => viewers.delete(response));
        return;
      }
      if (request.method === 'GET' && url.pathname.startsWith('/api/frames/')) {
        const picture = store.image(
          decodeURIComponent(url.pathname.slice(12)),
          url.searchParams.get('session'),
        );
        if (!picture) throw new InputError(404, '画面已过期或会话不匹配');
        response.writeHead(200, { 'Content-Type': picture.mime, 'Cache-Control': 'no-store' });
        response.end(picture.bytes);
        return;
      }
      if (request.method === 'GET'
        && await serveCampusSource(url.pathname, distPath, response)) return;
      if (
        request.method === 'POST' &&
        ['/api/session', '/api/events', '/api/frames'].includes(url.pathname)
      ) {
        const provided = Buffer.from(request.headers.authorization ?? '');
        const expected = Buffer.from(`Bearer ${token}`);
        if (provided.length !== expected.length || !timingSafeEqual(provided, expected)) {
          throw new InputError(401, '接入令牌缺失或不正确');
        }
        const input = await body(request, url.pathname === '/api/frames' ? 4_300_000 : 128_000);
        const result =
          url.pathname === '/api/session'
            ? store.startSession(input)
            : url.pathname === '/api/events'
              ? store.acceptEvent(input)
              : store.acceptFrame(input);
        dirty = true;
        json(response, 200, { ok: true, ...result });
        return;
      }
      if (url.pathname.startsWith('/api/')) throw new InputError(404, '接口不存在或请求方法不正确');
      if (request.method !== 'GET' && request.method !== 'HEAD')
        throw new InputError(405, '请求方法不支持');
      const relative = decodeURIComponent(url.pathname).replace(/^\/+/, '');
      const root = resolve(distPath);
      let file = resolve(root, relative || 'index.html');
      if (file !== root && !file.startsWith(root + sep)) throw new InputError(403, '路径不允许');
      try {
        if (!(await stat(file)).isFile()) throw new Error('not file');
      } catch {
        if (extname(relative)) throw new InputError(404, '文件不存在');
        file = resolve(root, 'index.html');
      }
      let bytes: Buffer;
      try {
        bytes = await readFile(file);
      } catch {
        throw new InputError(503, '前端尚未构建，请先运行 npm run build');
      }
      response.writeHead(200, {
        'Content-Type': types[extname(file)] ?? 'application/octet-stream',
        'Cache-Control': extname(file) === '.html' ? 'no-cache' : 'public, max-age=3600',
        'Content-Security-Policy':
          "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'",
      });
      response.end(request.method === 'HEAD' ? undefined : bytes);
    } catch (error) {
      if (request.method === 'POST') {
        store.reject();
        dirty = true;
      }
      if (error instanceof ZodError) {
        json(response, 422, {
          ok: false,
          error: '数据不符合协议',
          issues: error.issues.map((issue) => ({
            path: issue.path.join('.'),
            message: issue.message,
          })),
        });
      } else if (error instanceof InputError) {
        json(response, error.status, { ok: false, error: error.message });
      } else {
        json(response, 500, { ok: false, error: '服务处理失败，请查看本地服务状态' });
      }
    }
  });
  server.requestTimeout = 15_000;
  server.headersTimeout = 10_000;
  server.on('close', () => {
    clearInterval(flush);
    clearInterval(keepalive);
  });
  const shutdown = () => {
    if (shuttingDown) return;
    shuttingDown = true;
    for (const client of viewers) client.end();
    classroom.shutdown();
    server.close();
    server.closeIdleConnections();
  };
  return { server, store, shutdown };
}
