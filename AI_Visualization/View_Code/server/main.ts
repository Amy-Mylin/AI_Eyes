import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { randomBytes } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { createDashboardServer } from './http.ts';

const root = fileURLToPath(new URL('../', import.meta.url));
const local = fileURLToPath(new URL('../.local/', import.meta.url));
await mkdir(local, { recursive: true });
let token = process.env.AI_EYES_INGEST_TOKEN;
if (!token) {
  const tokenFile = `${local}/ingest-token`;
  try {
    token = (await readFile(tokenFile, 'utf8')).trim();
  } catch {
    token = randomBytes(32).toString('hex');
    await writeFile(tokenFile, token, { mode: 0o600 });
  }
}
if (token.length < 24) throw new Error('接入令牌至少需要24个字符');
const port = Number(process.env.PORT ?? 4317);
if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('PORT 必须是有效端口');
const host = process.env.HOST ?? '127.0.0.1';
const { server, shutdown } = createDashboardServer({ token, distPath: `${root}/dist` });
server.on('error', (error) => {
  console.error(`大屏启动失败：${error.message}`);
  process.exitCode = 1;
});
server.listen(port, host, () => {
  console.log(`引入微光大屏：http://${host}:${port}`);
  console.log('默认等待真实数据；接入凭证保存在 View_Code/.local/ingest-token，请勿公开。');
});
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
