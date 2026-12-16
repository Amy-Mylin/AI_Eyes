import { mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import { createHash, randomBytes } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { dirname, join, resolve } from 'node:path';
import { createDashboardServer } from '../server/http.ts';

const root = new URL('../../../', import.meta.url);
const inputArg = process.argv.find((arg) => arg.startsWith('--input='));
const inputPath = inputArg
  ? resolve(fileURLToPath(root), inputArg.slice('--input='.length))
  : fileURLToPath(new URL('Main_Control/integration/results/moving_replay_current_all.json', root));
const sha256 = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex');
const replayBytes = await readFile(inputPath);
const replaySha256 = sha256(replayBytes);
const moving = JSON.parse(replayBytes.toString('utf8'));
const sourceArg = process.argv.find((arg) => arg.startsWith('--source='));
const sourceKind = sourceArg?.slice('--source='.length) ?? 'pc-recorded';
const receiptArg = process.argv.find((arg) => arg.startsWith('--receipt-dir='));
const receiptSlug = receiptArg?.slice('--receipt-dir='.length);
const isOrin = moving.source_capture?.startsWith('/home/mylin/Desktop/Eyes/control_stack/');
if (isOrin && (sourceKind !== 'orin-nx-cpu' || !receiptSlug)
  || !isOrin && sourceKind !== 'pc-recorded'
  || receiptSlug && !/^[a-zA-Z0-9_-]{1,80}$/.test(receiptSlug)) {
  throw Error('Orin输入必须指定 --source=orin-nx-cpu 和唯一 --receipt-dir=字母数字目录');
}
const captureBytes = await readFile(fileURLToPath(new URL(
  'Scene_Capture/captures/20261109_165408/capture.json', root,
)));
const captureSha256 = sha256(captureBytes);
const capture = JSON.parse(captureBytes.toString('utf8'));
if (moving.schema !== 'integration-real-replay.v1'
  || moving.frames.length !== capture.samples.length
  || moving.frames.length !== 112) throw Error('动态记录数量或版本不匹配');
const hasRoute = moving.frames.some((row) => row.saved_route_navigation);
const routeArg = process.argv.find((arg) => arg.startsWith('--route-package='));
const selectedRoutePath = hasRoute
  ? routeArg
    ? resolve(fileURLToPath(root), routeArg.slice('--route-package='.length))
    : fileURLToPath(new URL('Main_Control/route_navigation/evidence/development_route.json', root))
  : null;
if (routeArg && !hasRoute) throw Error('输入没有路线查询，不能指定冻结路线');
const routeSource = routeArg ? 'explicit_file' : 'workspace_default';
const routeBytes = selectedRoutePath ? await readFile(selectedRoutePath) : null;
const routeSha256 = routeBytes ? sha256(routeBytes) : null;
const routeGeometryMatched = !hasRoute
  || moving.source_sha256.route_package === routeSha256;
if (routeArg && !routeGeometryMatched) {
  throw Error('显式路线文件 SHA-256 与结果声明不符，拒绝启动隔离服务');
}
const routePackage = routeBytes && routeGeometryMatched
  ? JSON.parse(routeBytes.toString('utf8')) : null;
if (moving.source_sha256.capture_manifest !== captureSha256) {
  throw Error('原采集清单哈希与集成结果声明不一致');
}
if (hasRoute && !routeGeometryMatched) {
  console.warn('当前路线包版本与集成记录不匹配；仅回放记录内的定位阶段，撤下路线几何。');
}
if (routePackage && routePackage.source_capture !== moving.frames[0].run_id) {
  throw Error('保存路线与当前真实记录来源不匹配');
}
const limitArg = process.argv.find((arg) => arg.startsWith('--limit='));
const limit = limitArg ? Number(limitArg.slice('--limit='.length)) : moving.frames.length;
const sampleArg = process.argv.find((arg) => arg.startsWith('--sample-frame='));
const sampleFrameId = sampleArg?.slice('--sample-frame='.length);
const sampleIndex = sampleFrameId
  ? moving.frames.findIndex((row) => row.sample_id === sampleFrameId) : -1;
const delayArg = process.argv.find((arg) => arg.startsWith('--inject-delay-ms='));
const injectedDelay = delayArg ? Number(delayArg.slice('--inject-delay-ms='.length)) : 0;
if (!Number.isInteger(limit) || limit < 1 || limit > moving.frames.length
  || !Number.isInteger(injectedDelay) || injectedDelay < 0 || injectedDelay > 5000
  || sampleFrameId && (sampleIndex < 0 || limitArg || delayArg
    || !moving.frames[sampleIndex].saved_route_navigation)) {
  throw Error('回放数量或故意延迟参数无效');
}
let originSummary: any = null;
let originValidation: any = null;
let originSummarySha256: string | null = null;
let originValidationSha256: string | null = null;
let bundleManifestSha256: string | null = null;
let verifiedMirrorRgbCount = 0;
const mirrorRgbHashes = new Map<string, string>();
if (isOrin) {
  const summaryBytes = await readFile(join(dirname(inputPath), 'orin_replay_summary.json'));
  const validationBytes = await readFile(join(dirname(inputPath), 'validation.json'));
  const bundleBytes = await readFile(fileURLToPath(new URL(
    'Main_Control/integration/bundles/bundle_manifest.json', root,
  )));
  originSummarySha256 = sha256(summaryBytes);
  originValidationSha256 = sha256(validationBytes);
  bundleManifestSha256 = sha256(bundleBytes);
  originSummary = JSON.parse(summaryBytes.toString('utf8'));
  originValidation = JSON.parse(validationBytes.toString('utf8'));
  const bundle = JSON.parse(bundleBytes.toString('utf8'));
  const listed = new Map<string, string>(bundle.files.map(
    (item: { path: string; sha256: string }) => [item.path, item.sha256],
  ));
  if (originSummary.schema !== 'ai-eyes-orin-file-replay-result.v1'
    || originValidation.schema !== 'integration-orin-replay-validation.v1'
    || originValidation.status !== 'orin_recorded_file_replay_pass'
    || originValidation.remote_sha256.result !== replaySha256
    || originValidation.remote_sha256.summary !== originSummarySha256
    || originSummary.source_session !== moving.source_session
    || originValidation.source_session !== moving.source_session
    || originSummary.evidence !== 'recorded_offline_replay_on_orin'
    || originValidation.evidence !== 'one_cpu_file_replay_on_orin'
    || bundle.source_session !== moving.source_session
    || !routeGeometryMatched
    || Object.keys(originSummary.source_sha256).length !== Object.keys(moving.source_sha256).length
    || Object.entries(originSummary.source_sha256).some(
      ([key, value]) => moving.source_sha256[key] !== value)
    || moving.source_capture !== '/home/mylin/Desktop/Eyes/control_stack/' + bundle.capture_relpath
    || listed.get(bundle.capture_relpath + '/capture.json') !== captureSha256
    || listed.get(bundle.route_relpath) !== routeSha256
    || originSummary.source_sha256.capture_manifest !== captureSha256
    || originSummary.source_sha256.route_package !== routeSha256
    || originSummary.frames !== moving.frames.length
    || originSummary.route_query_count !== 36
    || originSummary.route_actionable_count !== 0
    || originSummary.guidance_event_count !== 0) {
    throw Error('Orin摘要、验证、原Linux来源或bundle清单不匹配');
  }
  for (const [index, row] of moving.frames.entries()) {
    const sample = capture.samples[index];
    const pose = row.pose_result;
    if (row.sample_id !== sample.id
      || row.rgb_frame_number !== sample.rgb_frame
      || row.depth_frame_number !== sample.depth_frame
      || Math.abs(row.capture_timestamp_ms - sample.depth_timestamp_ms) > 0.001
      || row.capture_time_domain !== sample.depth_clock
      || pose.frame_id !== sample.id || pose.run_id !== row.run_id
      || pose.session_id !== moving.source_session
      || Math.abs(pose.rgb_timestamp_ms - sample.rgb_timestamp_ms) > 0.001
      || pose.clock !== sample.rgb_clock) {
      throw Error(`Orin与本地镜像第${index}帧号/时间域不一致`);
    }
    const imagePath = `Scene_Capture/captures/20261109_165408/rgb/${row.sample_id}.png`;
    const bundlePath = `${bundle.capture_relpath}/rgb/${row.sample_id}.png`;
    const expectedImageSha = listed.get(bundlePath);
    if (!expectedImageSha || sha256(await readFile(fileURLToPath(new URL(imagePath, root))))
      !== expectedImageSha) {
      throw Error(`Orin与本地镜像第${index}帧RGB哈希不一致`);
    }
    mirrorRgbHashes.set(row.sample_id, expectedImageSha);
    verifiedMirrorRgbCount += 1;
  }
}
const outputName = sampleFrameId ? '隔离服务单帧路线接收.json'
  : injectedDelay ? '隔离服务位姿延迟检查.json'
  : hasRoute ? '隔离服务112帧路线接收.json' : '隔离服务112帧位姿接收.json';
const receiptBase = fileURLToPath(new URL('../../方案讨论/验证样本/', import.meta.url));
const receiptDir = receiptSlug ? join(receiptBase, receiptSlug) : receiptBase;
const output = join(receiptDir, outputName);
if (receiptSlug) {
  try {
    await stat(receiptDir);
    throw Error('回执目录已存在，拒绝复用：' + receiptDir);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
  }
}
try {
  await stat(output);
  throw Error('回执已存在，拒绝覆盖：' + output);
} catch (error) {
  if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
}
if (process.argv.includes('--preflight')) {
  console.log(JSON.stringify({
    sourceKind, sourceCapture: moving.source_capture, resultSha256: replaySha256,
    summarySha256: originSummarySha256, validationSha256: originValidationSha256,
    bundleManifestSha256, verifiedMirrorRgbCount, receiptDir, output,
    selectedRoutePath, routeSource, selectedRouteSha256: routeSha256,
  }, null, 2));
  process.exit(0);
}
if (receiptSlug) await mkdir(receiptDir);
const token = randomBytes(32).toString('hex');
const { server, shutdown } = createDashboardServer({
  token, distPath: fileURLToPath(new URL('../dist', import.meta.url)),
});
await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
const address = server.address();
if (!address || typeof address === 'string') throw Error('隔离端口不可用');
const base = `http://127.0.0.1:${address.port}`;
const sessionId = `moving-${randomBytes(6).toString('hex')}`;
const taskId = 'moving-rgbd-review';
const sourceId = isOrin ? 'orin-nx-cpu-recorded' : 'rgbd-saved';
let sequence = 0;
let frameSequence = 0;
const stateCounts = { tracking: 0, lost: 0, initializing: 0 };
const deliveredCounts = { tracking: 0, lost: 0, initializing: 0 };
let routeReceived = 0;
let firstRouteSnapshot: null | {
  sourceFrameId: string; routePoints: number; position: number[] | null;
  stage: string; referenceEpoch: number;
} = null;
const epochs = new Set<number>();
const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
async function post(path: string, payload: object) {
  const response = await fetch(base + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
    body: JSON.stringify(payload),
  });
  const body = await response.json();
  if (!response.ok) throw Error(`${path} ${response.status}: ${body.error}`);
  return body;
}
const event = (type: string, data: object) => ({
  version: 1, sessionId, sourceId, seq: ++sequence,
  at: new Date().toISOString(), type, data,
});
try {
  await post('/api/session', {
    sessionId,
    label: isOrin ? 'Orin NX已存记录CPU回放' : '112帧真实RGB-D位姿回放',
    mode: 'replay',
  });
  await post('/api/events', event('task', {
    taskId, mode: 'navigation', status: 'active', executor: 'saved-rgbd-replay',
    title: isOrin
      ? 'Orin NX：已存记录的CPU回放；约9厘米手持开发轨迹；不可行动'
      : hasRoute ? '约9厘米手持开发轨迹；不可行动'
      : '已存RGB-D与位姿；身体方向/空间/路线未确认',
  }));
  const selectedRows = sampleFrameId
    ? [moving.frames[sampleIndex]] : moving.frames.slice(0, limit);
  console.log(`${selectedRows.length}帧真实记录按原时间差回放：${base}；浏览器仅观察，Ctrl+C 停止。`);
  const firstCapture = selectedRows[0].capture_timestamp_ms;
  const replayStart = Date.now();
  for (const [position, row] of selectedRows.entries()) {
    const index = sampleFrameId ? sampleIndex : position;
    const target = replayStart + row.capture_timestamp_ms - firstCapture;
    const wait = target - Date.now();
    if (wait > 0) await delay(wait);
    if (position === 1 && injectedDelay > 0) await delay(injectedDelay);
    if (row.sample_id !== capture.samples[index].id
      || row.session_id !== moving.source_session) throw Error('原采集帧顺序或session不匹配');
    const image = await readFile(fileURLToPath(new URL(
      `Scene_Capture/captures/20261109_165408/rgb/${row.sample_id}.png`, root,
    )));
    const imageSha = sha256(image);
    if (isOrin && mirrorRgbHashes.get(row.sample_id) !== imageSha) {
      throw Error('回放期间本地RGB镜像发生变化：' + row.sample_id);
    }
    await post('/api/frames', {
      version: 1, sessionId, sourceId, seq: ++frameSequence,
      at: new Date(target).toISOString(), taskId, frameId: row.sample_id,
      width: capture.color.width, height: capture.color.height,
      mimeType: 'image/png', dataBase64: image.toString('base64'), displayAllowed: true,
      sourceRunId: row.run_id, sourceSessionId: row.session_id,
      sourceStreamId: row.stream_id,
      sourceClock: row.capture_time_domain,
      sourceHash: imageSha,
    });
    const pose = row.pose_result;
    const replayNow = firstCapture + Date.now() - replayStart;
    const remaining = pose.valid_until_ms === null || pose.valid_until_ms === undefined
      ? undefined : Math.max(0, Math.min(700, pose.valid_until_ms - replayNow));
    const deliveryExpired = pose.tracking === 'tracking' && (!remaining || remaining <= 0);
    const poseData: Record<string, unknown> = {
      taskId, sourceRef: isOrin
        ? 'Orin NX CPU文件回放：20261109_165408同源RGB-D记录'
        : '20261109_165408同源RGB-D记录',
      sourceFrameId: row.sample_id,
      tracking: deliveryExpired ? 'lost' : pose.tracking,
      referenceEpoch: pose.reference_epoch,
      reason: deliveryExpired ? 'replay_delivery_expired' : pose.reason,
      coordinateFrame: pose.coordinate_frame,
      transform: deliveryExpired ? null : pose.T_anchor_camera ?? null,
      sourceCapture: moving.source_capture, sourceRunId: row.run_id,
      sourceSessionId: row.session_id, sourceStreamId: row.stream_id,
      captureTimestampMs: pose.rgb_timestamp_ms,
      depthTimestampMs: pose.depth_timestamp_ms,
      captureClock: pose.clock, sourceHash: captureSha256,
    };
    if (remaining && remaining > 0) poseData.sourceRemainingMs = remaining;
    await post('/api/events', event('pose', poseData));
    if (hasRoute && !deliveryExpired && pose.tracking === 'tracking'
      && row.saved_route_navigation?.reference_epoch === pose.reference_epoch) {
      const navigation = row.saved_route_navigation;
      const located = row.saved_route_location?.route_status === 'localized'
        && row.saved_route_location?.T_route_camera;
      const transform = located ? row.saved_route_location.T_route_camera : null;
      const status = {
        awaiting_start: 'locating', on_route: navigation.actionable === true ? 'guiding' : 'locating',
        deviated: 'searching', lost: 'lost',
      }[navigation.state];
      if (status) {
        const routeData: Record<string, unknown> = {
          taskId, status: routeGeometryMatched ? status : 'locating',
          destination: routeGeometryMatched
            ? '相机坐标投影/开发路线（未完成现场复走）'
            : '路线包版本不匹配，几何未展示',
          crs: 'LOCAL',
          route: routePackage ? routePackage.nodes.map((node) =>
            [node.T_route_camera[0][3], node.T_route_camera[2][3]]) : [],
          stage: `${navigation.state}；${navigation.reason}；${routeGeometryMatched
            ? isOrin
              ? 'Orin NX：已存记录的CPU回放；约9厘米手持开发轨迹；不可行动；身体方向/连续空间未确认'
              : '约9厘米手持开发轨迹，身体方向/连续空间未确认，不可行动'
            : '路线包版本不匹配，几何撤销'}；不作为行动指令`,
          steps: [], referenceEpoch: navigation.reference_epoch,
          sourceFrameId: row.sample_id,
          sourceRef: '20261109_165408已存开发路线与实际重定位',
          sourceTimestampMs: navigation.rgb_timestamp_ms,
          sourceClock: navigation.clock,
          sourceHash: moving.source_sha256.route_package,
        };
        if (routeGeometryMatched && transform && status !== 'lost') {
          routeData.position = [transform[0][3], transform[2][3]];
        }
        await post('/api/events', event('navigation', routeData));
        routeReceived += 1;
        if (!firstRouteSnapshot) {
          const seen = await (await fetch(base + '/api/snapshot')).json();
          firstRouteSnapshot = {
            sourceFrameId: seen.navigation?.sourceFrameId,
            routePoints: seen.navigation?.route.length ?? 0,
            position: seen.navigation?.position ?? null,
            stage: seen.navigation?.stage ?? '',
            referenceEpoch: seen.navigation?.referenceEpoch,
          };
          if (routeGeometryMatched && (!firstRouteSnapshot.routePoints
            || !firstRouteSnapshot.position
            || firstRouteSnapshot.sourceFrameId !== row.sample_id)) {
            throw Error('同版路线几何和相机位置未进入服务快照');
          }
        }
      }
    }
    stateCounts[pose.tracking as keyof typeof stateCounts] += 1;
    deliveredCounts[poseData.tracking as keyof typeof deliveredCounts] += 1;
    epochs.add(pose.reference_epoch);
    if ((position + 1) % 20 === 0 || position === selectedRows.length - 1) {
      console.log(`已回放 ${position + 1}/${selectedRows.length} 帧；追踪 ${pose.tracking}；epoch ${pose.reference_epoch}`);
    }
  }
  await post('/api/events', event('pose', {
    taskId, sourceRef: isOrin
      ? 'Orin NX CPU文件回放：20261109_165408原记录EOF'
      : '20261109_165408原记录EOF',
    sourceFrameId: 'stream_eof', tracking: 'lost',
    referenceEpoch: Math.max(...epochs) + 1,
    reason: selectedRows.length === moving.frames.length ? 'stream_eof' : 'test_cutoff',
    coordinateFrame: 'rgb_optical_x_right_y_down_z_forward',
    transform: null, sourceCapture: moving.source_capture,
    sourceRunId: selectedRows.at(-1).run_id,
    sourceSessionId: moving.source_session,
    sourceStreamId: selectedRows.at(-1).stream_id,
    captureTimestampMs: selectedRows.at(-1).capture_timestamp_ms,
    captureClock: selectedRows.at(-1).capture_time_domain,
  }));
  const final = await (await fetch(base + '/api/snapshot')).json();
  const replayAfterSha256 = sha256(await readFile(inputPath));
  const captureAfterSha256 = sha256(await readFile(fileURLToPath(new URL(
    'Scene_Capture/captures/20261109_165408/capture.json', root,
  ))));
  const routeAfterSha256 = selectedRoutePath
    ? sha256(await readFile(selectedRoutePath)) : null;
  const orinMetadataStable = !isOrin || (
    sha256(await readFile(join(dirname(inputPath), 'orin_replay_summary.json'))) === originSummarySha256
    && sha256(await readFile(join(dirname(inputPath), 'validation.json'))) === originValidationSha256
    && sha256(await readFile(fileURLToPath(new URL(
      'Main_Control/integration/bundles/bundle_manifest.json', root,
    )))) === bundleManifestSha256
  );
  if (replayAfterSha256 !== replaySha256 || captureAfterSha256 !== captureSha256
    || routeAfterSha256 !== routeSha256 || !orinMetadataStable) {
    throw Error('回放期间源记录、摘要、验证、bundle清单、采集清单或路线包发生版本变化');
  }
  if (final.pose?.tracking !== 'lost'
    || final.pose?.reason !== (selectedRows.length === moving.frames.length
      ? 'stream_eof' : 'test_cutoff')) {
    throw Error('回放结束未撤销位姿');
  }
  const evidence = {
    schema: 'visualization-moving-replay.v1',
    sourceKind, sourceCapture: moving.source_capture,
    sourceSession: moving.source_session,
    inputPath, outputPath: output,
    orinOrigin: isOrin ? {
      resultSha256: replaySha256, summarySha256: originSummarySha256,
      validationSha256: originValidationSha256,
      bundleManifestSha256, verifiedMirrorRgbCount,
      remoteResultPath: originSummary.result_file,
      remoteSummaryPath: originSummary.summary_file,
      evidence: originSummary.evidence,
      validationStatus: originValidation.status,
      cpuSettings: originValidation.cpu_settings,
      dependencies: originValidation.dependencies,
    } : null,
    replayFileSha256: replaySha256, captureManifestSha256: captureSha256,
    routePackageDeclaredSha256: moving.source_sha256.route_package ?? null,
    routePackageCurrentSha256: routeSha256,
    selectedRoutePath, routeSource,
    routeGeometryMatched,
    firstRouteSnapshot,
    algorithmSha256: {
      sensorInputCode: moving.source_sha256.sensor_input,
      routeNavigationCode: moving.source_sha256.route_navigation ?? null,
    },
    receivedFrames: final.counters.frames,
    sourceFrames: selectedRows.length, sampleFrameId: sampleFrameId ?? null,
    states: stateCounts, deliveredStates: deliveredCounts,
    routeReceived,
    injectedDelayMs: injectedDelay,
    epochs: [...epochs], eofRevoked: selectedRows.length === moving.frames.length,
    cutoffRevoked: selectedRows.length < moving.frames.length,
    finalFrameId: final.frame?.frameId,
    spatial: final.spatial, navigation: final.navigation,
    guidance: final.guidance, bodyProfile: final.bodyProfile,
  };
  await writeFile(output, JSON.stringify(evidence, null, 2), { encoding: 'utf8', flag: 'wx' });
  console.log(JSON.stringify(evidence, null, 2));
  if (process.argv.includes('--once')) {
    shutdown();
  } else {
    console.log('回放已结束，页面保留历史末帧和EOF失效状态；Ctrl+C 停止隔离服务。');
    process.once('SIGINT', shutdown);
    process.once('SIGTERM', shutdown);
  }
} catch (error) {
  shutdown();
  throw error;
}
