// 故意把第二张保存帧延迟900毫秒送达，核原截止点不随发送时刻后移。
import { createHash, randomBytes } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { createDashboardServer } from '../../AI_Visualization/View_Code/server/http.ts';

const folder = process.argv[2];
if (!folder) throw new Error('需要公共入口结果目录');
const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function main() {
  const bytes = await readFile(`${folder}/dashboard_real.jsonl`);
  const rows = bytes.toString('utf8').split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));
  const frameRows = rows.filter((row) => row.kind === 'frame').slice(0, 2);
  const poses = rows.filter((row) => row.kind === 'event' && row.type === 'pose').slice(0, 2);
  if (frameRows.length !== 2 || poses.length !== 2) throw new Error('前两张源帧或位姿缺失');
  const token = randomBytes(32).toString('hex');
  const { server, shutdown } = createDashboardServer({ token,
    distPath: fileURLToPath(new URL('../../AI_Visualization/View_Code/dist/', import.meta.url)) });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  if (!address || typeof address === 'string') throw new Error('隔离端口缺失');
  const base = `http://127.0.0.1:${address.port}`;
  const sessionId = `runtime-late-${randomBytes(5).toString('hex')}`;
  const sourceId = 'integration-late-recorded';
  let eventSeq = 0;
  let frameSeq = 0;
  const post = async (path: string, payload: unknown) => {
    const response = await fetch(base + path, { method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
      body: JSON.stringify(payload) });
    return { status: response.status, body: await response.json() };
  };
  const event = (type: string, data: unknown, at: string) => ({ version: 1, sessionId,
    sourceId, seq: ++eventSeq, at, type, data });
  const frame = async (row: any, at: string) => {
    const { imagePath, ...data } = row.data;
    const picture = await readFile(imagePath);
    return post('/api/frames', { version: 1, sessionId, sourceId, seq: ++frameSeq,
      at, ...data, taskId: 'runtime-late-review', width: 640, height: 480, mimeType: 'image/png',
      displayAllowed: true, dataBase64: picture.toString('base64') });
  };
  let receipt;
  try {
    await post('/api/session', { sessionId, label: '延迟帧负例', mode: 'replay' });
    const started = Date.now() + 50;
    await post('/api/events', event('task', { taskId: 'runtime-late-review', mode: 'navigation',
      status: 'active', executor: 'integration-runtime', title: '延迟回放负例' }, new Date().toISOString()));
    await delay(Math.max(0, started - Date.now()));
    const firstAt = new Date(started + frameRows[0].replay_offset_ms).toISOString();
    const firstFrame = await frame(frameRows[0], firstAt);
    const firstPose = await post('/api/events', event('pose', {
      ...poses[0].data, taskId: 'runtime-late-review' }, firstAt));
    if (firstFrame.status !== 200 || firstPose.status !== 200) {
      throw new Error('第一张正常帧未被接收');
    }
    const secondAtMs = started + frameRows[1].replay_offset_ms;
    await delay(Math.max(0, secondAtMs + 900 - Date.now()));
    const secondAt = new Date(secondAtMs).toISOString();
    const secondFrame = await frame(frameRows[1], secondAt);
    const secondPose = await post('/api/events', event('pose', {
      ...poses[1].data, taskId: 'runtime-late-review' }, secondAt));
    const final = await (await fetch(base + '/api/snapshot')).json();
    if (secondPose.status === 200 || final.pose?.sourceFrameId === frameRows[1].data.frameId) {
      throw new Error('迟到位姿被续期为当前有效');
    }
    receipt = { schema: 'integration-runtime-http-late.v1', evidence: 'recorded_replay_with_injected_delivery_delay',
      inputSha256: createHash('sha256').update(bytes).digest('hex'),
      delayAfterMappedSecondFrameMs: 900, firstFrameStatus: firstFrame.status,
      firstPoseStatus: firstPose.status, secondFrameStatus: secondFrame.status,
      secondPoseStatus: secondPose.status, secondPoseError: secondPose.body.error,
      finalPoseFrameId: final.pose?.sourceFrameId ?? null,
      sourceFrameId: frameRows[1].data.frameId, originalAt: secondAt,
      deliveryLagMs: Date.now() - secondAtMs, originalLiveClaim: false };
  } finally {
    shutdown();
  }
  await writeFile(`${folder}/http_late_negative.json`, JSON.stringify(receipt, null, 2), 'utf8');
  console.log(JSON.stringify(receipt));
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
