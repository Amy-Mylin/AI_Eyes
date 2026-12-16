// 用大屏现有 HTTP server 接收公共入口结果；只在本机随机端口运行。
import { createHash, randomBytes } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { createDashboardServer } from '../../AI_Visualization/View_Code/server/http.ts';

type Row = Record<string, any>;
const sourceDir = process.argv[2];
if (!sourceDir) throw new Error('需要公共入口结果目录');
const limitArg = process.argv.find((arg) => arg.startsWith('--limit-frames='));
const delayArg = process.argv.find((arg) => arg.startsWith('--delay-second-ms='));
const frameLimit = limitArg ? Number(limitArg.slice('--limit-frames='.length)) : null;
const delayedSecondMs = delayArg ? Number(delayArg.slice('--delay-second-ms='.length)) : 0;
if ((frameLimit !== null && (!Number.isInteger(frameLimit) || frameLimit < 2))
    || !Number.isFinite(delayedSecondMs) || delayedSecondMs < 0) throw new Error('输送参数无效');
const readRows = async (name: string): Promise<Row[]> => (await readFile(`${sourceDir}/${name}`, 'utf8'))
  .split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));
const digest = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex');
const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function main() {
  const before = {
    real: digest(await readFile(`${sourceDir}/dashboard_real.jsonl`)),
    fixtureMain: digest(await readFile(`${sourceDir}/dashboard_fixture_main.jsonl`)),
    fixtureRetry: digest(await readFile(`${sourceDir}/dashboard_fixture_retry.jsonl`)),
    summary: digest(await readFile(`${sourceDir}/summary.json`)),
  };
  const real = await readRows('dashboard_real.jsonl');
  const fixtureMain = await readRows('dashboard_fixture_main.jsonl');
  const fixtureRetry = await readRows('dashboard_fixture_retry.jsonl');
  const token = randomBytes(32).toString('hex');
  const { server, shutdown } = createDashboardServer({ token,
    distPath: fileURLToPath(new URL('../../AI_Visualization/View_Code/dist/', import.meta.url)) });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  if (!address || typeof address === 'string') throw new Error('隔离服务端口不可用');
  const base = `http://127.0.0.1:${address.port}`;
  const staleErrors = new Set(['位姿来源时间无效或已过期', '路线参考系与当前有效位姿不匹配']);
  const post = async (path: string, payload: unknown, allowStale = false) => {
    const response = await fetch(base + path, { method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
      body: JSON.stringify(payload) });
    const body = await response.json();
    if (!response.ok) {
      if (allowStale && response.status === 409 && staleErrors.has(body.error)) {
        return { accepted: false, status: response.status, error: body.error };
      }
      throw new Error(`${path} ${response.status}: ${JSON.stringify(body)}`);
    }
    return { accepted: true, status: response.status, body };
  };
  const snapshot = async () => {
    const response = await fetch(base + '/api/snapshot');
    if (!response.ok) throw new Error(`snapshot ${response.status}`);
    return response.json();
  };
  const receipts: Record<string, unknown>[] = [];
  try {
    for (const [label, rows, mode] of [
      ['recorded', real, 'replay'], ['fixture-main', fixtureMain, 'test'],
      ['fixture-retry', fixtureRetry, 'test'],
    ] as const) {
      const sessionId = `runtime-${label}-${randomBytes(5).toString('hex')}`;
      const sourceId = `integration-${label}`;
      const taskId = label === 'recorded' ? 'runtime-real-review' : 'runtime-grid-fixture';
      await post('/api/session', { sessionId, label: `公共入口${label}`, mode });
      let eventSeq = 0;
      let frameSeq = 0;
      let acceptedFrames = 0;
      let acceptedEvents = 0;
      let expectedStaleRejected = 0;
      const staleRejections: Row[] = [];
      let firstRoute: Row | null = null;
      let firstFrame: Row | null = null;
      let maxTransportLagMs = 0;
      const event = (type: string, data: unknown, at: string) => ({ version: 1, sessionId, sourceId,
        seq: ++eventSeq, at, type, data });
      await post('/api/events', event('task', { taskId, mode: 'navigation', status: 'active',
        executor: 'integration-runtime', title: label === 'recorded'
          ? '已存真实RGB-D公共入口；身体方向与空间许可缺失'
          : '独立合成网格控制夹具；无真实播放' }, new Date().toISOString()));
      acceptedEvents++;
      const replayStart = Date.now();
      for (const row of rows) {
        if (label === 'recorded' && frameLimit !== null && acceptedFrames >= frameLimit
            && row.kind === 'frame') break;
        const mappedAt = label === 'recorded'
          ? new Date(replayStart + row.replay_offset_ms).toISOString()
          : new Date().toISOString();
        if (label === 'recorded') {
          const target = replayStart + row.replay_offset_ms;
          if (row.kind === 'frame' && acceptedFrames === 1 && delayedSecondMs > 0) {
            await delay(Math.max(0, target + delayedSecondMs - Date.now()));
          }
          const wait = target - Date.now();
          if (wait > 0) await delay(wait);
          maxTransportLagMs = Math.max(maxTransportLagMs, Date.now() - target);
        }
        if (row.kind === 'frame') {
          const { imagePath, ...data } = row.data;
          const picture = await readFile(imagePath);
          await post('/api/frames', { version: 1, sessionId, sourceId,
            seq: ++frameSeq, at: mappedAt,
            ...data, width: 640, height: 480, mimeType: 'image/png',
            displayAllowed: true, dataBase64: picture.toString('base64') });
          acceptedFrames++;
          if (!firstFrame) firstFrame = { frameId: data.frameId,
            sourceSessionId: data.sourceSessionId, sourcePtsS: data.sourcePtsS,
            sourceClock: data.sourceClock, imageSha256: digest(picture) };
        } else {
          const accepted = await post('/api/events', event(row.type, row.data, mappedAt),
            label === 'recorded' && ['pose', 'navigation'].includes(row.type));
          if (!accepted.accepted) {
            expectedStaleRejected++;
            staleRejections.push({ type: row.type, sourceFrameId: row.data?.sourceFrameId,
              error: accepted.error, mappedAt });
            continue;
          }
          acceptedEvents++;
          if (label === 'recorded' && row.type === 'navigation' && !firstRoute) {
            const current = await snapshot();
            firstRoute = { sourceFrameId: row.data.sourceFrameId,
              routeStatus: current.navigation?.status, routePoints: current.navigation?.route?.length,
              poseFrameId: current.pose?.sourceFrameId, stage: current.navigation?.stage };
          }
        }
      }
      const final = await snapshot();
      const receipt: Record<string, unknown> = {
        label, mode, sessionId, inputRows: rows.length,
        acceptedFrames, acceptedEvents, expectedStaleRejected, staleRejections,
        counters: final.counters,
        firstFrame, firstRoute, maxTransportLagMs,
        finalPose: final.pose ? { tracking: final.pose.tracking,
          reason: final.pose.reason, referenceEpoch: final.pose.referenceEpoch } : null,
        finalTask: final.task ? { status: final.task.status, title: final.task.title } : null,
        finalNavigation: final.navigation,
        guidanceHistory: final.guidanceHistory,
      };
      if (final.counters.frames !== acceptedFrames
          || final.counters.rejected !== expectedStaleRejected) {
        throw new Error(`${label} HTTP 接收计数不符`);
      }
      if (label === 'recorded' && frameLimit === null
          && (!firstRoute || firstRoute.poseFrameId !== firstRoute.sourceFrameId
              || final.task?.status !== 'completed' || final.pose !== null || final.navigation !== null)) {
        throw new Error('真实同帧路线或EOF撤销未进入HTTP快照');
      }
      if (label === 'recorded' && frameLimit === 3 && delayedSecondMs >= 900
          && (expectedStaleRejected < 1 || final.pose?.sourceFrameId !== real.find(
            (row) => row.kind === 'frame' && row.data.frameId === 'f00002')?.data.frameId)) {
        throw new Error('三帧延迟后未拒旧位姿并恢复新位姿');
      }
      receipts.push(receipt);
    }
  } finally {
    shutdown();
  }
  const after = {
    real: digest(await readFile(`${sourceDir}/dashboard_real.jsonl`)),
    fixtureMain: digest(await readFile(`${sourceDir}/dashboard_fixture_main.jsonl`)),
    fixtureRetry: digest(await readFile(`${sourceDir}/dashboard_fixture_retry.jsonl`)),
    summary: digest(await readFile(`${sourceDir}/summary.json`)),
  };
  if (JSON.stringify(before) !== JSON.stringify(after)) throw new Error('HTTP回放期间输入文件变化');
  const result = { schema: 'integration-runtime-http-receipt.v1', evidence: 'isolated_http_receive',
    inputSha256: before, transportClock: 'mapped_recorded_offsets_to_current_replay_session',
    originalSourceTimePreserved: true, originalLiveClaim: false,
    frameLimit, delayedSecondMs, receipts,
    limits: 'HTTP接收和快照；未做浏览器视觉、真实声音或震动验收' };
  const receiptName = frameLimit === null ? 'http_receipt.json' : 'http_receipt_delayed_three.json';
  await writeFile(`${sourceDir}/${receiptName}`, JSON.stringify(result, null, 2), 'utf8');
  console.log(JSON.stringify({ real: receipts[0], fixtureMain: {
    acceptedEvents: receipts[1].acceptedEvents,
    guidanceHistory: (receipts[1].guidanceHistory as unknown[])?.length },
    fixtureRetry: { acceptedEvents: receipts[2].acceptedEvents,
      guidanceHistory: (receipts[2].guidanceHistory as unknown[])?.length },
    inputSha256: before }));
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
