// 现有大屏HTTP接收同批模型观测的历史回放；不把旧帧续为live。
import { createHash, randomBytes } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { createDashboardServer } from '../../AI_Visualization/View_Code/server/http.ts';
import { StateStore } from '../../AI_Visualization/View_Code/server/store.ts';

const sourceFile = process.argv[2];
if (!sourceFile) throw new Error('需要三帧真实模型结果JSON');
const sha = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex');

async function main() {
  const sourceBytes = await readFile(sourceFile);
  const source = JSON.parse(sourceBytes.toString('utf8'));
  if (source.schema !== 'integration-real-rgb-object-short.v1' || source.rows.length < 3) {
    throw new Error('真实短回放结果不符');
  }
  let now = Date.now();
  const token = randomBytes(32).toString('hex');
  const { server, shutdown } = createDashboardServer({ token,
    distPath: fileURLToPath(new URL('../../AI_Visualization/View_Code/dist/', import.meta.url)),
    store: new StateStore(() => now) });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  if (!address || typeof address === 'string') throw Error('隔离端口无效');
  const base = `http://127.0.0.1:${address.port}`;
  const sessionId = `rgb-object-${randomBytes(5).toString('hex')}`;
  const sourceId = 'rgb-object-recorded';
  const taskId = 'runtime-real-review';
  let eventSeq = 0;
  let frameSeq = 0;
  const snapshots: Record<string, unknown>[] = [];
  const post = async (path: string, body: unknown) => {
    const response = await fetch(base + path, { method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
      body: JSON.stringify(body) });
    const result = await response.json();
    if (!response.ok) throw Error(`${path} ${response.status}: ${JSON.stringify(result)}`);
  };
  const event = (type: string, data: unknown) => ({ version: 1, sessionId, sourceId,
    seq: ++eventSeq, at: new Date(now).toISOString(), type, data });
  const snapshot = async () => (await (await fetch(base + '/api/snapshot')).json());
  const replayStart = now;
  const firstRgbMs = source.rows[0].source_rgb_timestamp_ms;
  try {
    await post('/api/session', { sessionId, label: '同批真实RGB物体候选历史回放', mode: 'replay' });
    await post('/api/events', event('task', { taskId, mode: 'vision', status: 'active',
      executor: 'integration-object-feed', title: '165408原RGB模型候选；空间距离未知' }));
    for (const row of source.rows) {
      const mappedSourceMs = replayStart + row.source_rgb_timestamp_ms - firstRgbMs;
      now = mappedSourceMs;
      const picture = await readFile(row.rgb_path);
      if (sha(picture) !== row.rgb_sha256) throw Error('原RGB文件SHA不符');
      await post('/api/frames', { version: 1, sessionId, sourceId,
        seq: ++frameSeq, at: new Date(now).toISOString(), taskId,
        frameId: row.frame_id, width: 640, height: 480,
        mimeType: 'image/png', displayAllowed: true,
        dataBase64: picture.toString('base64'),
        sourceRunId: '20261109_165408', sourceSessionId: row.source_session,
        sourceStreamId: 'd435i-rgbd', sourcePtsS: (row.source_rgb_timestamp_ms - firstRgbMs) / 1000,
        sourceClock: row.source_rgb_clock, sourceHash: row.rgb_sha256 });
      for (const projected of row.dashboard_events) {
        if (projected.type !== 'pose') continue;
        await post('/api/events', event('pose', projected.data));
      }
      const observation = row.dashboard_events.find((item: any) => item.type === 'perception');
      if (observation) {
        now = mappedSourceMs + row.processing_wall_ms;
        await post('/api/events', event('perception', observation.data));
      }
      const current = await snapshot();
      snapshots.push({ frameId: row.frame_id, originalRgbFrameNumber: row.source_rgb_frame_number,
        originalRgbTimestampMs: row.source_rgb_timestamp_ms,
        originalRgbClock: row.source_rgb_clock, mappedSourceMs,
        modelProcessingWallMs: row.processing_wall_ms,
        objectFeedState: row.perception.state,
        objectFeedAgeMs: row.perception.age_ms ?? null,
        objectFeedSourcePtsS: row.perception.source_pts_s ?? null,
        dashboardFrameId: current.frame?.frameId ?? null,
        dashboardPerceptionFrameId: current.perception?.frameId ?? null,
        dashboardObjectCount: current.perception?.objects?.length ?? null,
        dashboardPerceptionFresh: current.perceptionFresh ?? null });
    }
    now += 1;
    await post('/api/events', event('task', { taskId, mode: 'vision', status: 'completed',
      executor: 'integration-object-feed', title: '已存三帧回放结束；当前识别撤销' }));
    const final = await snapshot();
    if (snapshots.some((row, index) => source.rows[index].perception.available
          ? row.dashboardPerceptionFrameId !== row.frameId || row.dashboardObjectCount !== 0
          : row.dashboardPerceptionFrameId !== null)
        || final.perception !== null || final.frame !== null || final.counters.rejected !== 0) {
      throw Error('真实同帧空候选、旧帧拒用或结束撤销不符');
    }
    const receipt = { schema: 'integration-object-feed-http-receipt.v1',
      evidence: 'real_recorded_rgb_model_result_replay', sessionId,
      sourceSha256: sha(sourceBytes), serverClockMode: 'injected_replay_clock',
      originalLiveClaim: false, snapshots,
      final: { taskStatus: final.task?.status, frame: final.frame,
        perception: final.perception, counters: final.counters },
      limits: '已存模型结果的历史HTTP回放；非当前live模型延迟或实景空间判断' };
    await writeFile(sourceFile.replace(/result\.json$/, 'http_receipt.json'),
      JSON.stringify(receipt, null, 2), 'utf8');
    console.log(JSON.stringify({ frames: snapshots.length,
      sameFrameValidEmpty: source.rows.filter((row: any) => row.perception.available).length,
      staleNotDisplayed: source.rows.filter((row: any) => !row.perception.available).length,
      finalTask: final.task?.status }));
  } finally {
    shutdown();
  }
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
