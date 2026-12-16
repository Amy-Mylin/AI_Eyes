import { readFile, writeFile } from 'node:fs/promises';
import { randomBytes } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { createDashboardServer } from '../server/http.ts';
import { perceptionFresh } from '../shared/freshness.ts';

const read = async (relative: string) => JSON.parse(await readFile(
  fileURLToPath(new URL(relative, new URL('../../../', import.meta.url))), 'utf8'));
const display = await read('Moxing/perception_lab/results/perception_v1_transport/display_v1_payloads.json');
const verification = await read('Moxing/perception_lab/results/perception_v1_transport/display_v1_verification.json');
const observations = (await readFile(fileURLToPath(new URL(
  '../../../Moxing/perception_lab/results/object_feed_video_v1/observations.jsonl',
  import.meta.url,
)), 'utf8')).trim().split(/\r?\n/).map((line) => JSON.parse(line));
const original = observations.find((item) => item.tick === 34);
const depth = await read('Big_idea/验证记录/20261109-深度区域观察/深度观察.json');
const moving = await read('Main_Control/integration/results/moving_replay_current_all.json');
if (!original || original.source_frame !== verification.source_frame
  || Math.abs(original.source_pts_s - verification.source_pts_s) > 0.001
  || display.frame.frameId !== verification.frame_id) throw Error('真实感知帧来源不匹配');
const tracked = moving.frames.find((item) => item.pose_tracking === 'tracking');
if (!tracked) throw Error('真实 RGB-D 回放没有可显示的定位帧');

const token = randomBytes(32).toString('hex');
const { server, shutdown } = createDashboardServer({
  token, distPath: fileURLToPath(new URL('../dist', import.meta.url)),
});
await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
const address = server.address();
if (!address || typeof address === 'string') throw Error('隔离端口不可用');
const base = `http://127.0.0.1:${address.port}`;
const sessionId = `saved-${randomBytes(6).toString('hex')}`;
const taskId = 'saved-review';
const sequences = new Map<string, number>();
const next = (source: string) => {
  const value = (sequences.get(source) ?? 0) + 1;
  sequences.set(source, value);
  return value;
};
async function post(path: string, payload: object) {
  const response = await fetch(base + path, {
    method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
    body: JSON.stringify(payload),
  });
  const body = await response.json();
  if (!response.ok) throw Error(`${path} ${response.status}: ${body.error}`);
  return body;
}
function event(sourceId: string, type: string, data: object) {
  return { version: 1, sessionId, sourceId, seq: next(sourceId),
    at: new Date().toISOString(), type, data };
}
try {
  await post('/api/session', { sessionId, label: '已存真实记录分来源回放', mode: 'replay' });
  await post('/api/events', event('review-controller', 'task', {
    taskId, mode: 'navigation', status: 'active', executor: 'saved-record-replay',
    title: '真实记录回看；不同采集场景分别标注',
  }));
  const sourceId = 'n06v02-camera';
  await post('/api/frames', {
    ...display.frame, sessionId, taskId, sourceId, seq: 1,
    at: new Date().toISOString(), sourceRunId: verification.run_id,
    sourcePtsS: verification.source_pts_s,
    sourceClock: 'decoder_media_seconds', sourceHash: verification.source_sha256,
  });
  const objects = original.candidates.map((candidate) => {
    const displayObject = display.perception.data.objects.find(
      (item) => item.id === `${verification.run_id}_o${candidate.track_id}`);
    if (!displayObject) throw Error('候选追踪编号与真实画面不匹配');
    return {
      ...displayObject, classId: candidate.class_id, confidence: candidate.confidence,
      boxPixels: candidate.xyxy, contoursPixels: candidate.contours,
      geometryStatus: candidate.geometry_status, classStatus: candidate.class_status,
      trackStatus: candidate.confirmation, association: candidate.association,
      observations: candidate.observations,
    };
  });
  await post('/api/events', event(sourceId, 'perception', {
    ...display.perception.data, taskId, objects,
    sourceRemainingMs: 300 - original.consumer_age_ms,
    sourceSchema: 'object-observations.v1', sourceRunId: verification.run_id,
    sourceFrameNumber: verification.source_frame, sourcePtsS: verification.source_pts_s,
    sourceHash: verification.observations_sha256,
  }));
  await post('/api/events', event('depth-other-scene', 'spatial', {
    taskId, sourceRef: '20261109-深度区域观察/关门、开门；与N06V02不同现场',
    sourceHash: depth.records[0].source_sha256['depth-090.png'],
    evidenceMode: 'recorded', verdict: '未知',
    reason: '仅有深度表面区域记录；未测地面、人体及连续通道',
    observedWidthM: null, edgeDistanceM: null, requiredWidthM: null,
    bodySource: '未提供', nearM: null, farM: null,
    coordinateFrame: 'D435i depth original image pixels',
  }));
  const pose = tracked.pose_result;
  await post('/api/events', event('rgbd-other-scene', 'pose', {
    taskId, sourceRef: '20261109_165408动态RGB-D；与N06V02不同现场',
    sourceFrameId: pose.frame_id, tracking: pose.tracking,
    referenceEpoch: pose.reference_epoch, reason: pose.reason,
    coordinateFrame: pose.coordinate_frame,
    sourceRemainingMs: Math.min(700, pose.valid_until_ms - pose.rgb_timestamp_ms),
    transform: pose.T_anchor_camera,
    sourceCapture: pose.source_capture, sourceRunId: pose.run_id,
    sourceSessionId: pose.session_id, sourceStreamId: pose.stream_id,
    captureTimestampMs: pose.rgb_timestamp_ms,
    depthTimestampMs: pose.depth_timestamp_ms, captureClock: pose.clock,
    sourceHash: moving.source_sha256.sensor_input,
  }));
  const accepted = await (await fetch(base + '/api/snapshot')).json();
  if (process.argv.includes('--once')) {
    await new Promise((resolve) => setTimeout(resolve, 230));
    const after = await (await fetch(base + '/api/snapshot')).json();
    const evidence = {
      schema: 'visualization-isolated-replay.v1',
      port: address.port, sessionMode: accepted.session.mode,
      frameId: accepted.frame.frameId,
      originalContourPoints: accepted.perception.objects.reduce(
        (n, item) => n + item.contoursPixels.reduce((m, ring) => m + ring.length, 0), 0),
      perceptionValidUntil: accepted.perception.validUntil,
      snapshotAt: accepted.serverAt,
      afterAt: after.serverAt,
      perceptionFreshAtReceive: perceptionFresh(accepted, Date.parse(accepted.serverAt), true),
      perceptionFreshAfterDelay: perceptionFresh(after, Date.parse(after.serverAt), true),
      poseFreshAfterDelay: Date.parse(after.serverAt) < Date.parse(after.pose.validUntil),
      depthOtherSceneVerdict: accepted.spatial.verdict,
      poseOtherSceneTracking: accepted.pose.tracking,
      guidance: accepted.guidance,
      bodyProfile: accepted.bodyProfile,
      sourceHash: verification.observations_sha256,
    };
    const output = fileURLToPath(new URL('../../方案讨论/验证样本/隔离服务真实记录接收.json', import.meta.url));
    if (!evidence.perceptionFreshAtReceive || evidence.perceptionFreshAfterDelay) {
      throw Error('隔离回放的感知有效期未按来源预算撤销');
    }
    await writeFile(output, JSON.stringify(evidence, null, 2), 'utf8');
    console.log(JSON.stringify(evidence, null, 2));
    shutdown();
  } else {
    console.log(`记录回放已在隔离端口 ${base}；按 Ctrl+C 停止。不同来源现场分开标注。`);
    process.once('SIGINT', shutdown);
    process.once('SIGTERM', shutdown);
  }
} catch (error) {
  shutdown();
  throw error;
}
