import { readFileSync } from 'node:fs';
import { eventSchema, frameSchema, sessionSchema, FRAME_TIMEOUT_MS, RESULT_TIMEOUT_MS } from '../../../../AI_Visualization/View_Code/shared/protocol.ts';
import { StateStore } from '../../../../AI_Visualization/View_Code/server/store.ts';

const bundle = JSON.parse(readFileSync(process.argv[2], 'utf8'));
sessionSchema.parse(bundle.session);
eventSchema.parse(bundle.task);
frameSchema.parse(bundle.frame);
eventSchema.parse(bundle.perception);

let nowMs = Date.parse(bundle.frame.at);
const store = new StateStore(() => nowMs);
store.startSession(bundle.session);
store.acceptEvent(bundle.task);
store.acceptFrame(bundle.frame);
store.acceptEvent(bundle.perception);
const accepted = store.snapshot();
if (accepted.frame?.frameId !== bundle.perception.data.frameId ||
    accepted.perception?.frameId !== accepted.frame?.frameId ||
    accepted.perception?.objects.length !== bundle.perception.data.objects.length) {
  throw new Error('离线 StateStore 未保留同帧图片和对象');
}
const imagePresent = store.image(bundle.frame.frameId, bundle.session.sessionId) !== undefined;
if (!imagePresent) throw new Error('同帧图片未进入实际 store 缓存');
if (bundle.perception.data.severity !== 'uncertain' ||
    'nextAction' in bundle.perception.data ||
    bundle.perception.data.objects.some((item: { distanceMeters?: number }) => 'distanceMeters' in item)) {
  throw new Error('展示适配不能声称距离、通行或行动建议');
}

nowMs += 350;
const after350 = store.snapshot();
const uiWouldConsiderFreshAt350 =
  nowMs - Date.parse(after350.frame!.at) < FRAME_TIMEOUT_MS &&
  nowMs - Date.parse(after350.perception!.at) < RESULT_TIMEOUT_MS;
if (!uiWouldConsiderFreshAt350 || after350.perception === null) {
  throw new Error('当前 3 秒显示时效的读取口径与预期不符');
}
nowMs = Date.parse(bundle.frame.at) + FRAME_TIMEOUT_MS;
const uiAgeGateAt3000 =
  nowMs - Date.parse(after350.frame!.at) < FRAME_TIMEOUT_MS &&
  nowMs - Date.parse(after350.perception!.at) < RESULT_TIMEOUT_MS;
if (uiAgeGateAt3000) throw new Error('3 秒边界未按现有 UI 条件失效');
console.log(JSON.stringify({
  zodSchemas: ['sessionSchema', 'eventSchema(task)', 'frameSchema', 'eventSchema(perception)'],
  stateStoreAcceptedSameFrame: true,
  cachedImagePresent: imagePresent,
  frameTimeoutMs: FRAME_TIMEOUT_MS,
  resultTimeoutMs: RESULT_TIMEOUT_MS,
  stateStoreStillHoldsResultAt350Ms: after350.perception !== null,
  uiAgeGateWouldConsiderFreshAt350Ms: uiWouldConsiderFreshAt350,
  uiAgeGateAt3000Ms: uiAgeGateAt3000,
  noDistanceOrActionOrPassability: true,
}));
