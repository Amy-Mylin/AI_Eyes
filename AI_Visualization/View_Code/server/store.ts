import { eventSchema, frameSchema, sessionSchema, emptySnapshot, PERCEPTION_MAX_AGE_MS, FRAME_TIMEOUT_MS } from '../shared/protocol.ts';
import type { Event, Frame, Snapshot } from '../shared/protocol.ts';
import { imageDimensions } from './image.ts';

export class InputError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

const eventLabels: Record<Event['type'], string> = {
  heartbeat: '设备心跳',
  task: '任务状态更新',
  navigation: '导航进度更新',
  perception: '视觉判断更新',
  spatial: '空间检查更新',
  bodyProfile: '人体档案更新',
  pose: '局部位姿更新',
  guidance: '引导与输出状态更新',
  dialogue: '对话更新',
  speech: '提示语音已生成',
  playback: '收到播放回执',
  assistance: '远程协助状态更新',
  help: '求助状态更新',
  metrics: '运行指标更新',
};

export class StateStore {
  state = emptySnapshot();
  private sequences = new Map<string, number>();
  private images = new Map<string, { bytes: Buffer; mime: string }>();
  private usedSessions = new Set<string>();
  private usedFrames = new Set<string>();
  private usedTasks = new Set<string>();
  private perceptionDeadlines = new Map<string, number>();
  private spatialDeadlines = new Map<string, number>();
  private revokedDevelopmentKeys = new Set<string>();
  private poseDeadlines = new Map<string, number>();
  private guidanceStates = new Map<string, string>();
  private cancelRequests = new Map<string, string>();
  private generatedGuidance = new Set<string>();
  private pauseConfirmed = false;
  private pauseConfirmationEventId: string | null = null;
  private cancelledGuidanceEvents = new Set<string>();
  private evidenceFloor = -Infinity;

  constructor(private now: () => number = Date.now) {}

  private timestamp() {
    return new Date(this.now()).toISOString();
  }

  snapshot(): Snapshot {
    return { ...this.state, serverAt: this.timestamp() };
  }

  private changed(type: string, label: string, log = true) {
    this.state.revision += 1;
    if (log) {
      this.state.activity.push({ id: this.state.revision, at: this.timestamp(), type, label });
      this.state.activity = this.state.activity.slice(-40);
    }
  }

  reject() {
    this.state.counters.rejected += 1;
  }

  startSession(input: unknown) {
    const data = sessionSchema.parse(input);
    if (this.state.session?.sessionId === data.sessionId) {
      throw new InputError(409, '会话已存在；重连继续使用当前会话，不要重复创建');
    }
    if (this.usedSessions.has(data.sessionId)) {
      throw new InputError(409, '会话 ID 不可复用，请创建新的唯一 ID');
    }
    if (this.usedSessions.size >= 1024) {
      throw new InputError(409, '当前进程会话数量达到上限，请维护后重启');
    }
    const revision = this.state.revision;
    this.state = emptySnapshot();
    this.state.revision = revision;
    this.state.session = { ...data, startedAt: this.timestamp() };
    this.sequences.clear();
    this.images.clear();
    this.usedFrames.clear();
    this.usedTasks.clear();
    this.perceptionDeadlines.clear();
    this.spatialDeadlines.clear();
    this.revokedDevelopmentKeys.clear();
    this.poseDeadlines.clear();
    this.guidanceStates.clear();
    this.cancelRequests.clear();
    this.generatedGuidance.clear();
    this.pauseConfirmed = false;
    this.pauseConfirmationEventId = null;
    this.cancelledGuidanceEvents.clear();
    this.evidenceFloor = -Infinity;
    this.usedSessions.add(data.sessionId);
    this.changed('session', '新会话已建立，等待设备数据');
    return this.snapshot();
  }

  private checkEnvelope(
    data: { sessionId: string; sourceId: string; seq: number; at: string },
    channel: string,
  ) {
    if (this.state.session?.sessionId !== data.sessionId) {
      throw new InputError(409, '会话不匹配，请先建立当前会话');
    }
    const age = this.now() - Date.parse(data.at);
    if (age < -5_000 || age > 60_000) {
      throw new InputError(422, '采集时间不在允许范围：过去60秒以内、未来5秒以内；请同步时钟');
    }
    const key = `${channel}:${data.sourceId}`;
    const last = this.sequences.get(key);
    if (last !== undefined && data.seq <= last) {
      throw new InputError(409, '序号重复或倒退，已拒绝旧数据');
    }
    if (!this.sequences.has(key) && this.sequences.size >= 64) {
      throw new InputError(422, '单会话数据来源数量超过上限');
    }
    return key;
  }

  private checkTask(taskId: string) {
    if (this.state.task?.taskId !== taskId) {
      throw new InputError(409, '任务不匹配，请先发送 task 事件；旧任务结果不能覆盖当前任务');
    }
  }

  acceptEvent(input: unknown) {
    const event = eventSchema.parse(input);
    const key = this.checkEnvelope(event, 'event');
    if ('taskId' in event.data && event.type !== 'task') {
      this.checkTask(event.data.taskId);
      if (['completed', 'failed'].includes(this.state.task?.status ?? '')
        && !['playback', 'guidance'].includes(event.type)) {
        throw new InputError(409, '任务已经结束，旧业务结果不得恢复');
      }
      if (this.state.task?.status === 'paused'
        && ['navigation', 'perception', 'spatial', 'pose', 'speech'].includes(event.type)) {
        throw new InputError(409, '任务暂停期间不接受新的行走判断或提示');
      }
    }
    const stamp = { at: event.at, receivedAt: this.timestamp(), sourceId: event.sourceId };
    switch (event.type) {
      case 'heartbeat':
        this.state.sources[event.sourceId] = { ...event.data, ...stamp };
        break;
      case 'task': {
        if (this.state.task?.taskId === event.data.taskId
          && ['completed', 'failed'].includes(this.state.task.status)
          && event.data.status !== this.state.task.status) {
          throw new InputError(409, '已结束任务不能恢复，请创建新任务');
        }
        if (this.state.task?.taskId !== event.data.taskId) {
          if (this.usedTasks.has(event.data.taskId)) {
            throw new InputError(409, '任务 ID 不可复用，请使用新的任务 ID');
          }
          this.usedTasks.add(event.data.taskId);
          // 更换任务时丢弃旧画面、判断与播报，避免跨任务误导演示。
          this.state.frame = null;
          this.state.navigation = null;
          this.state.perception = null;
          this.state.spatial = null;
          this.state.bodyProfile = null;
          this.state.pose = null;
          this.state.guidance = null;
          this.state.guidanceHistory = [];
          this.state.dialogue = [];
          this.state.speech = [];
          this.state.assistance = null;
          this.state.help = [];
          this.images.clear();
          this.perceptionDeadlines.clear();
          this.spatialDeadlines.clear();
          this.revokedDevelopmentKeys.clear();
          this.poseDeadlines.clear();
          this.guidanceStates.clear();
          this.cancelRequests.clear();
          this.generatedGuidance.clear();
          this.cancelledGuidanceEvents.clear();
        }
        this.state.task = { ...event.data, ...stamp };
        if (['paused', 'completed', 'failed'].includes(event.data.status)) {
          this.evidenceFloor = this.now();
          if (event.data.status === 'paused') this.pauseConfirmed = false;
          if (event.data.status === 'paused') this.pauseConfirmationEventId = null;
          this.state.frame = null;
          this.state.perception = null;
          this.state.spatial = null;
          this.state.pose = null;
          this.state.navigation = null;
          this.images.clear();
        }
        if (event.data.status === 'active') {
          this.pauseConfirmed = false;
          this.pauseConfirmationEventId = null;
        }
        break;
      }
      case 'navigation':
        if (event.data.referenceEpoch !== undefined
          && (this.state.pose?.tracking !== 'tracking'
            || this.state.pose.referenceEpoch !== event.data.referenceEpoch
            || !event.data.sourceFrameId
            || this.state.pose.sourceFrameId !== event.data.sourceFrameId
            || !this.state.pose.validUntil
            || this.now() >= Date.parse(this.state.pose.validUntil))) {
          throw new InputError(409, '路线参考系或来源帧与当前有效位姿不匹配');
        }
        this.state.navigation = { ...event.data, ...stamp };
        break;
      case 'spatial': {
        const remaining = event.data.sourceRemainingMs;
        const decision = event.data.developmentDecision;
        const priorDecision = this.state.spatial?.developmentDecision;
        const priorKey = priorDecision
          ? `${this.state.spatial!.sourceId}:${priorDecision.sourceFrameId}:${priorDecision.referenceEpoch}`
          : null;
        if (event.data.verdict === '绕行候选' && !decision) {
          throw new InputError(422, '绕行候选缺少上游方向、路径及来源合同');
        }
        if (decision) {
          const scope = decision.scope;
          const path = decision.candidatePathXZ;
          const candidate = ['advance', 'detour_left', 'detour_right'].includes(decision.action);
          if ((this.state.session?.mode !== 'test' && this.state.session?.mode !== 'replay')
            || this.state.session?.mode === 'test'
              && (event.data.evidenceMode !== 'synthetic'
                || !decision.synthetic || !decision.actionableInReplay)
            || this.state.session?.mode === 'replay'
              && (event.data.evidenceMode !== 'recorded'
                || decision.synthetic || decision.actionableInReplay)
            || !candidate || !path || path.length < 2
            || !event.data.sourceFrameId || event.data.sourceFrameId !== decision.sourceFrameId
            || decision.sourceFrameId !== decision.poseSourceFrameId
            || event.data.referenceEpoch !== decision.referenceEpoch
            || event.data.verdict !== (decision.action === 'advance' ? '通过候选' : '绕行候选')
            || event.data.coordinateFrame !== 'task_ground_x_left_z_forward'
            || decision.coordinateFrame !== event.data.coordinateFrame
            || decision.ageOrigin !== 'offline_injected'
            || !this.state.pose || this.state.pose.tracking !== 'tracking'
            || this.state.pose.referenceEpoch !== decision.referenceEpoch
            || this.state.pose.sourceSessionId !== decision.sessionId
            || this.state.pose.sourceFrameId !== decision.poseSourceFrameId
            || !this.state.pose.validUntil || this.now() >= Date.parse(this.state.pose.validUntil)
            || this.state.session?.mode === 'test'
              && !Number.isFinite(decision.validUntilMonotonicS)
            || this.state.session?.mode === 'replay'
              && !Number.isFinite(decision.pathObservedUntilMonotonicS)
            || !Number.isFinite(decision.evaluationMonotonicS)
            || remaining === undefined
            || remaining > 1000 * (
              Math.min(
                decision.pathObservedUntilMonotonicS ?? Infinity,
                decision.validUntilMonotonicS ?? Infinity,
              ) - decision.evaluationMonotonicS
            ) + 0.001
            || !(scope.xMinM < scope.xMaxM && scope.zMinM < scope.zMaxM)
            || path.some(([x, z]) => x < scope.xMinM || x > scope.xMaxM
              || z < scope.zMinM || z > scope.zMaxM)
            || !Number.isFinite(decision.pathLengthM) || decision.pathLengthM! <= 0) {
            throw new InputError(409, '开发候选与原空间/位姿来源、范围或测试模式不匹配');
          }
        }
        if (this.state.session?.mode === 'live' && remaining === undefined) {
          throw new InputError(422, '实时空间必须提供来源剩余有效毫秒');
        }
        const sent = Date.parse(event.at);
        if (sent <= this.evidenceFloor) {
          throw new InputError(409, '空间结果早于暂停/结束屏障');
        }
        if (this.state.session?.mode === 'live' && !event.data.sourceFrameId) {
          throw new InputError(422, '实时空间必须绑定来源帧');
        }
        const key = `${event.sourceId}:${event.data.sourceFrameId ?? event.seq}:${event.data.referenceEpoch ?? '-'}`;
        if (decision && this.revokedDevelopmentKeys.has(key)) {
          throw new InputError(409, '旧开发候选已被新未知/失效撤销');
        }
        if (!this.state.spatial && this.spatialDeadlines.has(key)) {
          throw new InputError(409, '暂停前空间来源帧不可恢复');
        }
        if (decision && remaining === undefined) {
          throw new InputError(422, '开发候选必须提供原来源剩余有效毫秒');
        }
        const proposed = sent + (remaining ?? 0);
        const deadline = Math.min(proposed, this.spatialDeadlines.get(key) ?? proposed);
        if (sent > this.now() || (remaining !== undefined && this.now() >= deadline)) {
          throw new InputError(409, '空间来源时间无效或已过期');
        }
        this.spatialDeadlines.set(key, deadline);
        if (!decision && priorKey) this.revokedDevelopmentKeys.add(priorKey);
        this.state.spatial = {
          ...event.data, ...stamp, validUntil: new Date(deadline).toISOString(),
        };
        break;
      }
      case 'bodyProfile':
        if (event.data.status === 'ready_for_spatial_review'
          && (!event.data.validUntil || this.now() >= Date.parse(event.data.validUntil))) {
          throw new InputError(409, '人体档案已过期或没有有效截止时间');
        }
        this.state.bodyProfile = { ...event.data, ...stamp };
        break;
      case 'pose': {
        if (event.data.tracking === 'tracking' && !event.data.transform) {
          throw new InputError(422, '有效位姿必须携带实际变换矩阵');
        }
        const sent = Date.parse(event.at);
        if (sent <= this.evidenceFloor) {
          throw new InputError(409, '位姿结果早于暂停/结束屏障');
        }
        const remaining = event.data.sourceRemainingMs;
        const key = `${event.sourceId}:${event.data.sourceFrameId}:${event.data.referenceEpoch}`;
        if (!this.state.pose && this.poseDeadlines.has(key)) {
          throw new InputError(409, '暂停前位姿来源帧不可恢复');
        }
        const proposed = sent + (remaining ?? 0);
        const deadline = Math.min(proposed, this.poseDeadlines.get(key) ?? proposed);
        if (sent > this.now() || event.data.tracking === 'tracking'
          && ((this.state.session?.mode === 'live' && remaining === undefined)
            || remaining !== undefined && this.now() >= deadline)) {
          throw new InputError(409, '位姿来源时间无效或已过期');
        }
        this.poseDeadlines.set(key, deadline);
        const previousEpoch = this.state.pose?.referenceEpoch;
        this.state.pose = {
          ...event.data, ...stamp,
          validUntil: new Date(deadline).toISOString(),
        };
        if (this.state.spatial?.developmentDecision
          && (this.state.spatial.developmentDecision.poseSourceFrameId
            !== event.data.sourceFrameId
            || this.state.spatial.developmentDecision.sessionId
            !== event.data.sourceSessionId
            || this.state.spatial.developmentDecision.referenceEpoch
            !== event.data.referenceEpoch)) {
          const previous = this.state.spatial;
          const oldDecision = previous.developmentDecision!;
          this.revokedDevelopmentKeys.add(
            `${previous.sourceId}:${oldDecision.sourceFrameId}:${oldDecision.referenceEpoch}`,
          );
          this.state.spatial = null;
        }
        if (this.state.navigation?.sourceFrameId
          && this.state.navigation.sourceFrameId !== event.data.sourceFrameId) {
          this.state.navigation = null;
        }
        if (event.data.tracking === 'lost'
          || previousEpoch !== undefined && previousEpoch !== event.data.referenceEpoch) {
          this.state.navigation = null;
          if (this.state.spatial?.referenceEpoch !== undefined) this.state.spatial = null;
        }
        break;
      }
      case 'guidance': {
        const outputState = !event.data.requestId
          && ['queued', 'started', 'completed', 'cancelled',
            'failed', 'dropped_stale'].includes(event.data.state);
        if (this.state.session?.mode === 'live') {
          if (event.data.state === 'generated'
            && (event.data.evidenceMode !== 'live'
              || event.data.producerRole !== 'main_control')) {
            throw new InputError(422, '实时提示生成须来自主控');
          }
          if (event.data.state === 'cancel_requested'
            && (event.data.evidenceMode !== 'live'
              || event.data.producerRole !== 'main_control')) {
            throw new InputError(422, '实时取消请求须来自主控');
          }
          if (outputState && (event.data.evidenceMode !== 'live'
            || event.data.producerRole !== 'interaction'
            || !event.data.utteranceId || event.data.segmentIndex === undefined
            || event.data.occurredMonotonicMs === undefined
            || !this.generatedGuidance.has(event.data.eventId))) {
            throw new InputError(422, '实时播放状态须来自 interaction 的真实分段回执');
          }
          if ((event.data.state === 'cancel_unknown'
            || event.data.state === 'cancelled' && event.data.requestId)
            && (event.data.evidenceMode !== 'live'
              || event.data.producerRole !== 'interaction')) {
            throw new InputError(422, '取消回执须来自播放器');
          }
        }
        if (outputState && this.cancelledGuidanceEvents.has(event.data.eventId)) {
          throw new InputError(409, '该提示已确认取消，迟到分段不得重新播放');
        }
        if (event.data.state === 'cancel_requested') {
          if (!event.data.requestId || this.cancelRequests.has(event.data.requestId)) {
            throw new InputError(422, '取消请求须有唯一 requestId');
          }
          if (this.state.session?.mode === 'live'
            && !this.generatedGuidance.has(event.data.eventId)) {
            throw new InputError(409, '取消请求没有对应已生成提示');
          }
        }
        if (event.data.state === 'cancel_unknown'
          || event.data.state === 'cancelled' && event.data.requestId) {
          if (!event.data.requestId
            || this.cancelRequests.get(event.data.requestId) !== event.data.eventId) {
            throw new InputError(409, '取消回执与请求目标不匹配');
          }
        }
        if (this.state.task?.status === 'paused'
          && !['cancel_requested', 'cancelled', 'cancel_unknown'].includes(event.data.state)
          && !(event.data.state === 'generated' && event.data.text === '已暂停')
          && !(outputState && event.data.eventId === this.pauseConfirmationEventId)) {
          throw new InputError(409, '暂停期间只接收取消回执和一次暂停确认');
        }
        if (this.state.task?.status === 'paused'
          && event.data.state === 'generated' && this.pauseConfirmed) {
          throw new InputError(409, '暂停确认已上报一次');
        }
        if (['completed', 'failed'].includes(this.state.task?.status ?? '')
          && !['cancel_requested', 'cancelled', 'cancel_unknown'].includes(event.data.state)) {
          throw new InputError(409, '已结束任务不接受新的提示播放');
        }
        const guidanceKey = `${event.data.eventId}:${event.data.utteranceId ?? '-'}:${event.data.segmentIndex ?? '-'}`;
        const previous = this.guidanceStates.get(guidanceKey);
        if (previous && ['completed', 'cancelled', 'failed', 'dropped_stale'].includes(previous)) {
          throw new InputError(409, '提示输出已经终结，不能回退');
        }
        if (previous === 'started' && event.data.state === 'queued') {
          throw new InputError(409, '播放已开始，不能回退为排队');
        }
        if (event.data.state === 'cancel_requested') {
          this.cancelRequests.set(event.data.requestId!, event.data.eventId);
        }
        if (event.data.state === 'generated') {
          this.generatedGuidance.add(event.data.eventId);
          if (this.state.task?.status === 'paused') {
            this.pauseConfirmed = true;
            this.pauseConfirmationEventId = event.data.eventId;
          }
        }
        if (event.data.state === 'cancelled' && event.data.requestId) {
          this.cancelledGuidanceEvents.add(event.data.eventId);
        }
        const item = { ...event.data, ...stamp };
        if (!this.state.guidance || this.state.guidance.eventId === item.eventId
          || item.state === 'generated') this.state.guidance = item;
        this.guidanceStates.set(guidanceKey, item.state);
        this.state.guidanceHistory.push(item);
        this.state.guidanceHistory = this.state.guidanceHistory.slice(-20);
        break;
      }
      case 'perception':
        if (!this.state.frame || this.state.frame.frameId !== event.data.frameId) {
          throw new InputError(409, '识别结果关联的画面已不存在或与当前画面帧不匹配');
        }
        if (this.state.frame.sourceId !== event.sourceId) {
          throw new InputError(409, '识别结果与画面来源不匹配');
        }
        if (event.data.sourceSchema) {
          if (event.data.sourceRunId === undefined
            || event.data.sourceFrameNumber === undefined
            || event.data.sourcePtsS === undefined
            || event.data.sourceHash === undefined
            || event.data.objects.some((object) =>
              object.classId === undefined || object.confidence === undefined
              || object.boxPixels === undefined || object.contoursPixels === undefined
              || !object.geometryStatus || !object.classStatus
              || !object.trackStatus || !object.association
              || object.observations === undefined)) {
            throw new InputError(422, '完整感知合同缺少来源帧、原轮廓或候选状态');
          }
        }
        const frame = this.state.frame;
        for (const object of event.data.objects) {
          if (object.boxPixels) {
            const [x1, y1, x2, y2] = object.boxPixels;
            if (x1 >= x2 || y1 >= y2 || x2 > frame.width || y2 > frame.height) {
              throw new InputError(422, '原图目标框超出匹配画面');
            }
          }
          if (object.contoursPixels?.some((ring) =>
            ring.some(([x, y]) => x >= frame.width || y >= frame.height))) {
            throw new InputError(422, '原图轮廓超出匹配画面');
          }
        }
        if (!this.images.has(event.data.frameId)) {
          throw new InputError(409, '识别结果关联的画面已不存在');
        }
        if (this.state.session?.mode === 'live' && event.data.sourceRemainingMs === undefined) {
          throw new InputError(422, '实时感知必须提供来源剩余有效毫秒');
        }
        {
          const received = this.now();
          const sent = Date.parse(event.at);
          const remaining = event.data.sourceRemainingMs ?? PERCEPTION_MAX_AGE_MS;
          if (sent > received) {
            throw new InputError(422, '感知发送时间在接收时钟未来，无法核实300毫秒有效期');
          }
          const key = `${event.sourceId}:${event.data.frameId}`;
          const proposed = sent + remaining;
          const previous = this.perceptionDeadlines.get(key);
          const deadline = previous === undefined ? proposed : Math.min(previous, proposed);
          if (received >= deadline || received - Date.parse(this.state.frame.at) >= FRAME_TIMEOUT_MS) {
            throw new InputError(409, '感知已过来源有效期或画面已过期');
          }
          this.perceptionDeadlines.set(key, deadline);
          this.state.perception = {
            ...event.data, ...stamp, validUntil: new Date(deadline).toISOString(),
          };
        }
        break;
      case 'dialogue': {
        const item = {
          ...event.data,
          ...stamp,
          text: event.data.displayAllowed ? event.data.text : '内容未授权展示',
        };
        const index = this.state.dialogue.findIndex((old) => old.messageId === item.messageId);
        if (index >= 0) this.state.dialogue[index] = item;
        else this.state.dialogue.push(item);
        this.state.dialogue = this.state.dialogue.slice(-30);
        break;
      }
      case 'speech': {
        if (this.state.speech.some((item) => item.utteranceId === event.data.utteranceId)) {
          throw new InputError(409, 'utteranceId 已存在，请为每次生成的语音使用独立 ID');
        }
        this.state.speech.push({
          ...event.data,
          ...stamp,
          text: event.data.displayAllowed ? event.data.text : '内容未授权展示',
        });
        this.state.speech = this.state.speech.slice(-30);
        break;
      }
      case 'playback': {
        const speech = this.state.speech.find(
          (item) => item.utteranceId === event.data.utteranceId,
        );
        if (!speech) throw new InputError(409, '没有对应语音，不能确认设备播放');
        const source = this.state.sources[event.sourceId];
        if (!source || source.role !== event.data.output) {
          throw new InputError(422, '播放回执必须来自已声明相应角色的眼镜或 App 数据源');
        }
        if (this.now() - Date.parse(source.at) > 10_000 || source.status !== 'ready') {
          throw new InputError(409, '播放端心跳过期或尚未就绪，不能确认设备播放');
        }
        if (speech.playback && speech.playback.state !== 'started') {
          throw new InputError(409, '语音播放已结束，不接受回退状态');
        }
        speech.playback = { ...event.data, ...stamp };
        break;
      }
      case 'assistance':
        this.state.assistance = { ...event.data, ...stamp };
        if (!event.data.videoSharing) {
          this.state.frame = null;
          this.state.perception = null;
          this.images.clear();
        }
        break;
      case 'help': {
        this.state.help = this.state.help.filter((item) => item.kind !== event.data.kind);
        this.state.help.push({ ...event.data, ...stamp });
        break;
      }
      case 'metrics':
        this.state.metrics = { ...event.data, ...stamp };
        break;
    }
    this.sequences.set(key, event.seq);
    this.state.counters.accepted += 1;
    this.changed(
      event.type,
      eventLabels[event.type],
      !['heartbeat', 'metrics', 'navigation'].includes(event.type),
    );
    return { revision: this.state.revision };
  }

  acceptFrame(input: unknown) {
    const data = frameSchema.parse(input);
    const key = this.checkEnvelope(data, 'frame');
    this.checkTask(data.taskId);
    if (this.state.task?.mode === 'assistance' && !this.state.assistance?.videoSharing) {
      throw new InputError(409, '远程协助尚未开启画面共享，不能上传画面');
    }
    if (this.state.frame && Date.parse(data.at) < Date.parse(this.state.frame.at)) {
      throw new InputError(409, '采集时间早于当前画面，已拒绝延迟到达的旧帧');
    }
    if (this.usedFrames.has(data.frameId)) {
      throw new InputError(409, 'frameId 不可复用，识别框必须对应唯一画面');
    }
    if (!/^[A-Za-z0-9+/]+={0,2}$/.test(data.dataBase64) || data.dataBase64.length % 4 !== 0) {
      throw new InputError(422, '画面内容不是合法 Base64');
    }
    const bytes = Buffer.from(data.dataBase64, 'base64');
    const png = bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
    const jpeg = bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
    if (bytes.length > 3_000_000 || (data.mimeType === 'image/png' ? !png : !jpeg)) {
      throw new InputError(422, '画面签名不匹配或文件超过 3 MB');
    }
    const dimensions = imageDimensions(bytes, data.mimeType);
    if (!dimensions || dimensions.width !== data.width || dimensions.height !== data.height) {
      throw new InputError(422, '实际图片尺寸与上报尺寸不符，不能保证识别框准确对齐');
    }
    const { dataBase64: _, ...metadata } = data;
    const frame: Frame = {
      ...metadata,
      receivedAt: this.timestamp(),
      url: `/api/frames/${encodeURIComponent(data.frameId)}?session=${encodeURIComponent(data.sessionId)}`,
    };
    this.images.set(data.frameId, { bytes, mime: data.mimeType });
    this.usedFrames.add(data.frameId);
    // 只保留最近三帧；每个会话的 ID 集合达到上限时要求换会话，限制内存增长。
    if (this.usedFrames.size > 200_000) {
      this.images.delete(data.frameId);
      throw new InputError(409, '当前会话画面数量达到上限，请建立新会话');
    }
    while (this.images.size > 3) this.images.delete(this.images.keys().next().value!);
    this.state.frame = frame;
    this.sequences.set(key, data.seq);
    this.state.counters.frames += 1;
    this.changed('frame', '新画面', false);
    return { revision: this.state.revision, frameId: data.frameId };
  }

  image(frameId: string, sessionId: string | null) {
    if (sessionId !== this.state.session?.sessionId) return undefined;
    return this.images.get(frameId);
  }
}
