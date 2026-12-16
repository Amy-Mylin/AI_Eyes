// 复用大屏现有server/API接收合成首交空间结果；仅本机隔离端口。
import { createHash, randomBytes } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { createDashboardServer } from '../../AI_Visualization/View_Code/server/http.ts';
import { StateStore } from '../../AI_Visualization/View_Code/server/store.ts';

const folder = process.argv[2];
if (!folder) throw new Error('需要空间回放结果目录');
const sha = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex');

async function main() {
  const dashboardBytes = await readFile(`${folder}/dashboard.jsonl`);
  const resultBytes = await readFile(`${folder}/result.json`);
  const rows = dashboardBytes.toString('utf8').split(/\r?\n/).filter(Boolean)
    .map((line) => JSON.parse(line));
  const result = JSON.parse(resultBytes.toString('utf8'));
  if (result.schema !== 'integration-spatial-guidance-replay.v1' || rows.length === 0) {
    throw new Error('空间结果或展示合同不匹配');
  }
  const before = { dashboard: sha(dashboardBytes), result: sha(resultBytes) };
  const token = randomBytes(32).toString('hex');
  let virtualNow = Date.now();
  const { server, shutdown } = createDashboardServer({ token,
    distPath: fileURLToPath(new URL('../../AI_Visualization/View_Code/dist/', import.meta.url)),
    store: new StateStore(() => virtualNow) });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  if (!address || typeof address === 'string') throw new Error('隔离端口缺失');
  const base = `http://127.0.0.1:${address.port}`;
  const sessionId = `spatial-fixture-${randomBytes(5).toString('hex')}`;
  const sourceId = 'spatial-development-fixture';
  let eventSeq = 0;
  let frameSeq = 0;
  let acceptedFrames = 0;
  let acceptedEvents = 0;
  let firstDetour: Record<string, unknown> | null = null;
  let maxHttpPostWallMs = 0;
  const httpWallTransfers: Record<string, unknown>[] = [];
  const post = async (path: string, payload: unknown) => {
    const started = Date.now();
    const response = await fetch(base + path, { method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
      body: JSON.stringify(payload) });
    const data = await response.json();
    maxHttpPostWallMs = Math.max(maxHttpPostWallMs, Date.now() - started);
    if (!response.ok) throw new Error(`${path} ${response.status}: ${JSON.stringify(data)}`);
  };
  const snapshot = async () => (await (await fetch(base + '/api/snapshot')).json());
  let receipt: Record<string, unknown>;
  try {
    await post('/api/session', { sessionId, label: '合成首交空间公开决策回放', mode: 'test' });
    const replayStart = Date.now();
    for (const row of rows) {
      // 测试会话按原间隔推进同一个注入时钟；HTTP墙钟耗时单列，不把历史帧续成live。
      virtualNow = replayStart + row.replay_offset_ms;
      const mappedAt = new Date(virtualNow).toISOString();
      const wallStarted = Date.now();
      if (row.kind === 'frame') {
        const { imagePath, ...data } = row.data;
        const picture = await readFile(imagePath);
        await post('/api/frames', { version: 1, sessionId, sourceId, seq: ++frameSeq,
          at: mappedAt, ...data, mimeType: 'image/png', displayAllowed: true,
          dataBase64: picture.toString('base64') });
        acceptedFrames++;
      } else {
        await post('/api/events', { version: 1, sessionId, sourceId,
          seq: ++eventSeq, at: mappedAt, type: row.type, data: row.data });
        acceptedEvents++;
        if (!firstDetour && row.type === 'spatial'
            && ['detour_left', 'detour_right'].includes(row.data.developmentDecision?.action)) {
          const current = await snapshot();
          firstDetour = { frameId: row.data.sourceFrameId,
            action: current.spatial?.developmentDecision?.action,
            verdict: current.spatial?.verdict,
            movementPermission: current.spatial?.developmentDecision?.movementPermission,
            pathPoints: current.spatial?.developmentDecision?.candidatePathXZ?.length,
            evidenceMode: current.spatial?.evidenceMode };
        }
      }
      httpWallTransfers.push({ kind: row.kind, type: row.type ?? null,
        sourceFrameId: row.source_frame_id ?? null, stage: row.stage ?? null,
        sourceReplayOffsetMs: row.source_replay_offset_ms,
        publishReplayOffsetMs: row.publish_replay_offset_ms,
        wallStartedUtc: new Date(wallStarted).toISOString(), wallDurationMs: Date.now() - wallStarted });
    }
    const final = await snapshot();
    if (final.counters.frames !== result.sequence.length || final.counters.rejected !== 0
        || final.task?.status !== 'completed' || final.pose !== null
        || !firstDetour || firstDetour.verdict !== '绕行候选'
        || firstDetour.movementPermission !== false
        || firstDetour.evidenceMode !== 'synthetic') {
      throw new Error('空间HTTP同源、夹具边界或结束撤销不符');
    }
    receipt = { schema: 'integration-spatial-http-receipt.v1', evidence: 'synthetic_fixture_http_receive',
      sessionId, inputSha256: before, acceptedFrames, acceptedEvents,
      counters: final.counters, firstDetour, finalTaskStatus: final.task?.status,
      finalSpatial: final.spatial, finalPose: final.pose,
      guidanceHistory: final.guidanceHistory, maxHttpPostWallMs, httpWallTransfers,
      serverClockMode: 'injected_replay_clock',
      originalAndMappedFrames: result.sequence.map((item: any) => ({
        sourceFrameId: item.source_frame_id,
        originalHostFrameS: item.original_frame_s,
        originalHostEvaluationS: item.original_evaluation_s,
        originalSdkTimestampMs: item.original_sdk_timestamp_ms,
        originalSdkDomain: item.original_sdk_timestamp_domain,
        originalDecisionDeadlineS: item.original_decision_deadline_s,
        mappedFrameMs: item.replay_frame_ms,
        mappedEvaluationMs: item.replay_evaluation_ms,
        mappedActionDeadlineMs: item.replay_action_deadline_ms,
      })),
      sourceTimePolicy: 'original_sdk_and_host_times_preserved; test_store_and_transport_at_share_injected_replay_clock',
      wallClockEndToEndLatencyMeasured: false,
      actualAudioVibration: false, browserVisualChecked: false };
  } finally {
    shutdown();
  }
  const after = { dashboard: sha(await readFile(`${folder}/dashboard.jsonl`)),
    result: sha(await readFile(`${folder}/result.json`)) };
  if (JSON.stringify(before) !== JSON.stringify(after)) throw new Error('HTTP接收期间来源结果变化');
  await writeFile(`${folder}/http_receipt.json`, JSON.stringify(receipt, null, 2), 'utf8');
  console.log(JSON.stringify({ frames: receipt.acceptedFrames, events: receipt.acceptedEvents,
    firstDetour: receipt.firstDetour, task: receipt.finalTaskStatus,
    maxHttpPostWallMs: receipt.maxHttpPostWallMs }));
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
