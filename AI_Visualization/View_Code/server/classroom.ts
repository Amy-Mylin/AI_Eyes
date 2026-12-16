import { appendFile, mkdir } from 'node:fs/promises';
import { randomBytes } from 'node:crypto';
import { StringDecoder } from 'node:string_decoder';
import { fileURLToPath } from 'node:url';
import type { ChildProcessWithoutNullStreams } from 'node:child_process';
import { imageDimensions } from './image.ts';
import { InputError } from './store.ts';
import { validGap, type GapEvidence } from '../shared/classroomGap.ts';
import { validRearSurface, type RearSurface } from '../shared/classroomRearSurface.ts';
import { validCorridorEvidence, type CorridorEvidence } from '../shared/classroomCorridor.ts';

type Mode = 'live' | 'replay';
type Action = 'start' | 'pause' | 'resume' | 'stop' | 'confirm_scene';
type ReportedState = 'starting' | 'calibrating' | 'running' | 'paused' | 'ended' | 'error';
type Runner = Pick<ChildProcessWithoutNullStreams,
  'stdout' | 'stdin' | 'stderr' | 'on' | 'kill'>;
type Candidate = { span: [number, number, number, number]; sourceRef: string };
type Frame = {
  kind: 'frame'; session: string; seq: number; mode: Mode; sourceEpoch: number;
  observedNs: number; emittedNs: number; validUntilNs: number;
  original?: { frameIndex: number; receivedNs: number };
  color: string; depth: string; width: 640; height: 480;
  candidate: Candidate | null; gapEvidence?: GapEvidence | null;
  rearSurface?: RearSurface | null; text: string; state: string; recordDir: string;
  corridorEvidence?: CorridorEvidence | null;
};
type Status = { kind: 'status'; session: string; mode: Mode;
  state: ReportedState; message: string };
type Pong = { kind: 'pong'; id: string; boxNs: number };
type AudioReceipt = { kind: 'audio'; session: string; mode: Mode; sourceEpoch: number;
  seq: number; state: 'disabled' | 'started' | 'completed' | 'cancelled' | 'error';
  phrase: string; text: string; boxNs: number; reason?: string; exitCode?: number; sourceSeq?: number };
type Message = Frame | Status | Pong | AudioReceipt;
type Options = {
  spawnRunner: (mode: Mode, session: string) => Runner;
  now?: () => number;
  log?: (item: Record<string, unknown>) => void;
};
const maxLineBytes = 3_500_000;
const clockMaxAgeMs = 4_500;
// 设备先撤声，再收束本轮麦克风子进程；留出有界退出时间再清理SSH。
const stopGraceMs = 10_000;

export function classroomLog(item: Record<string, unknown>) {
  const local = fileURLToPath(new URL('../.local/classroom/', import.meta.url));
  void mkdir(local, { recursive: true }).then(() =>
    appendFile(local + 'events.ndjson', JSON.stringify({
      at: new Date().toISOString(), ...item,
    }) + '\n', 'utf8')).catch(() => {});
}

export class ClassroomBridge {
  private runner: Runner | null = null;
  private generation = 0;
  private session: string | null = null;
  private mode: Mode | null = null;
  private phase = 'idle';
  private reportedState: ReportedState | null = null;
  private message = '等待启动';
  private requestedAction: Action | null = null;
  private frame: Frame | null = null;
  private audio: AudioReceipt | null = null;
  private lastAudioSeq = -1;
  private lastAudioEpoch = -1;
  private lastAudioBoxNs = -Infinity;
  private audioEpochBarrier = -1;
  private lastSeq = -1;
  private lastObservedNs = -Infinity;
  private lastEpoch = -1;
  private epochBarrier = -1;
  private suppress = true;
  private requiresCalibration = false;
  private seenCalibration = false;
  private offsetUpper: number | null = null;
  private pinnedDeadline: number | null = null;
  private pinnedFrameKey: string | null = null;
  private lastPongAt: number | null = null;
  private lastBoxNs = -Infinity;
  private pending = new Map<string, number>();
  private pingTimer: ReturnType<typeof setInterval> | null = null;
  private stopTimer: ReturnType<typeof setTimeout> | null = null;
  private stdoutBuffer = '';
  private decoder = new StringDecoder('utf8');
  private shuttingDown = false;
  private readonly now: () => number;
  private readonly log: (item: Record<string, unknown>) => void;

  constructor(private readonly options: Options) {
    this.now = options.now ?? (() => performance.now());
    this.log = options.log ?? classroomLog;
  }

  private clearTimers() {
    if (this.pingTimer) clearInterval(this.pingTimer);
    if (this.stopTimer) clearTimeout(this.stopTimer);
    this.pingTimer = null;
    this.stopTimer = null;
  }

  private invalidate(reason: string) {
    this.suppress = true;
    this.offsetUpper = null;
    this.lastPongAt = null;
    this.pending.clear();
    this.message = reason;
  }

  private write(value: object) {
    if (!this.runner?.stdin.writable || this.runner.stdin.writableLength > 65_536)
      throw new InputError(503, '盒端控制通道不可写');
    this.runner.stdin.write(JSON.stringify(value) + '\n');
  }

  ping() {
    if (!this.runner) return;
    const now = this.now();
    for (const [id, sent] of this.pending) {
      if (now - sent > clockMaxAgeMs) this.pending.delete(id);
    }
    // 控制心跳按周期发送，旧pong未到不能阻断下一次保活。
    if (this.pending.size >= 8) this.pending.delete(this.pending.keys().next().value!);
    const id = randomBytes(8).toString('hex');
    this.pending.set(id, now);
    try {
      this.write({ action: 'ping', id });
      this.log({ type: 'ping_sent', session: this.session, sentMonoMs: now });
    }
    catch { this.invalidate('时钟握手失败'); }
  }

  control(action: Action, mode?: Mode) {
    if (action === 'start') {
      if (this.runner) throw new InputError(409, '本轮进程尚未结束');
      if (mode !== 'live' && mode !== 'replay')
        throw new InputError(422, '开始时必须选择实机或已录回放');
      this.clearTimers();
      this.generation += 1;
      const localRunId = randomBytes(12).toString('hex');
      this.session = null;
      this.mode = mode;
      this.phase = 'starting';
      this.reportedState = null;
      this.requestedAction = 'start';
      this.frame = null;
      this.audio = null;
      this.lastAudioSeq = -1;
      this.lastAudioEpoch = -1;
      this.lastAudioBoxNs = -Infinity;
      this.audioEpochBarrier = -1;
      this.lastSeq = -1;
      this.lastObservedNs = -Infinity;
      this.lastEpoch = -1;
      this.epochBarrier = -1;
      this.lastBoxNs = -Infinity;
      this.pinnedDeadline = null;
      this.pinnedFrameKey = null;
      this.stdoutBuffer = '';
      this.decoder = new StringDecoder('utf8');
      this.shuttingDown = false;
      this.suppress = true;
      this.requiresCalibration = false;
      this.seenCalibration = false;
      this.invalidate('已请求启动，等待盒端状态');
      const current = this.generation;
      let runner: Runner;
      try { runner = this.options.spawnRunner(mode, localRunId); }
      catch (error) {
        this.phase = 'error';
        this.message = error instanceof Error ? error.message : '盒端启动失败';
        this.log({ type: 'start_failed', mode, reason: this.message });
        throw new InputError(503, this.message);
      }
      this.runner = runner;
      const finish = (code: number | null, reason: string) => {
        if (current !== this.generation || this.runner !== runner) return;
        this.clearTimers();
        this.runner = null;
        this.phase = this.reportedState === 'ended' ? 'ended' : 'error';
        this.reportedState = this.reportedState === 'ended' ? 'ended' : 'error';
        this.invalidate(reason);
        if (this.phase === 'error') this.audio = null;
        this.log({ type: 'exit', session: this.session, code });
      };
      runner.stdout.on('data', (chunk: Buffer | string) => {
        if (current === this.generation && this.runner === runner
          && !this.shuttingDown) this.consume(chunk);
      });
      runner.stderr.on('data', () => { /* 排空SSH错误流，不记录凭证或原始输出。 */ });
      runner.stdin.on('error', () => {
        if (current !== this.generation || this.runner !== runner) return;
        this.clearTimers();
        this.phase = 'stopping';
        this.invalidate('盒端控制通道断开，等待旧进程退出');
        this.log({ type: 'stdin_error', session: this.session });
        runner.kill();
        this.stopTimer = setTimeout(() => {
          if (this.runner === runner) runner.kill('SIGKILL');
        }, 2_000);
      });
      runner.on('exit', (code: number | null) =>
        finish(code, code === 0 ? '盒端进程已退出' : 'SSH或盒端进程退出'));
      runner.on('close', (code: number | null) =>
        finish(code, code === 0 ? '盒端进程已关闭' : 'SSH或盒端连接已关闭'));
      runner.on('error', () => {
        finish(null, 'SSH启动错误');
        this.log({ type: 'process_error', session: this.session });
      });
      this.ping();
      this.pingTimer = setInterval(() => this.ping(), 2_000);
      this.log({ type: 'control', action, mode, localRunId });
      return this.snapshot();
    }
    if (!this.runner) throw new InputError(409, '尚无进行中的教室实验');
    if (mode && mode !== this.mode) throw new InputError(409, '控制模式与本轮不匹配');
    if (action === 'confirm_scene') {
      if (this.mode !== 'live' || !['running', 'calibrating'].includes(this.reportedState ?? ''))
        throw new InputError(409, '只可在本轮实机观察时确认单椅场地');
      this.write({ action: 'confirm_scene' });
      this.log({ type: 'site_confirmation_requested', session: this.session });
      return this.snapshot();
    }
    if (action === 'pause') {
      if (this.phase === 'stopping' || this.requestedAction === 'pause'
        || !['running', 'calibrating'].includes(this.reportedState ?? ''))
        throw new InputError(409, '当前状态不能重复暂停');
      this.epochBarrier = Math.max(this.epochBarrier, this.lastEpoch);
      this.invalidate('已请求暂停，旧候选与文字已撤下');
      this.audio = null;
      this.requestedAction = 'pause';
      this.phase = 'pausing';
      this.write({ action: 'pause' });
    } else if (action === 'resume') {
      if (this.phase === 'stopping' || this.reportedState !== 'paused'
        || this.requestedAction === 'resume')
        throw new InputError(409, '等待盒端暂停后才可继续');
      this.invalidate('已请求继续，等待重新标定及新epoch');
      this.audio = null;
      this.audioEpochBarrier = Math.max(this.lastEpoch, this.lastAudioEpoch);
      this.requestedAction = 'resume';
      this.phase = 'resuming';
      this.requiresCalibration = true;
      this.seenCalibration = false;
      this.write({ action: 'resume' });
    } else if (action === 'stop') {
      if (this.phase === 'stopping') throw new InputError(409, '正在等待盒端结束');
      this.invalidate('已请求结束，等待盒端结束或退出');
      this.audio = null;
      this.requestedAction = 'stop';
      this.phase = 'stopping';
      this.write({ action: 'stop' });
      const runner = this.runner;
      this.stopTimer = setTimeout(() => {
        if (this.runner === runner
          && ['stopping', 'ended', 'error'].includes(this.phase)) {
          this.log({ type: 'stop_timeout', session: this.session });
          runner.kill();
        }
      }, stopGraceMs);
    } else {
      throw new InputError(422, '操作不支持');
    }
    this.log({ type: 'control', action, mode: this.mode, session: this.session });
    return this.snapshot();
  }

  private consume(chunk: Buffer | string) {
    this.stdoutBuffer += typeof chunk === 'string' ? chunk : this.decoder.write(chunk);
    if (Buffer.byteLength(this.stdoutBuffer) > maxLineBytes && !this.stdoutBuffer.includes('\n')) {
      this.phase = 'error';
      this.invalidate('盒端消息超过长度限制');
      this.runner?.kill();
      return;
    }
    let end: number;
    while ((end = this.stdoutBuffer.indexOf('\n')) >= 0) {
      const line = this.stdoutBuffer.slice(0, end);
      this.stdoutBuffer = this.stdoutBuffer.slice(end + 1);
      if (Buffer.byteLength(line) > maxLineBytes) {
        this.phase = 'error';
        this.invalidate('盒端消息超过长度限制');
        this.runner?.kill();
        return;
      }
      try { this.accept(JSON.parse(line) as Message); }
      catch {
        this.invalidate('盒端消息格式不可靠');
        this.log({ type: 'invalid_message', session: this.session });
      }
    }
  }

  private accept(message: Message) {
    if (message.kind === 'pong') {
      const t0 = this.pending.get(message.id);
      if (t0 === undefined || !Number.isFinite(message.boxNs)) return;
      this.pending.delete(message.id);
      const t1 = this.now();
      this.log({ type: 'pong_received', session: this.session, rttMs: t1 - t0 });
      if (t1 < t0 || t1 - t0 > 1_000 || message.boxNs <= this.lastBoxNs) {
        if (t1 >= t0 && this.lastPongAt !== null && t0 < this.lastPongAt) return;
        this.invalidate('盒端时钟逆行或握手超时');
        return;
      }
      this.lastBoxNs = message.boxNs;
      const upper = message.boxNs / 1e6 - t0;
      this.offsetUpper = upper;
      this.lastPongAt = t1;
      return;
    }
    if (message.kind === 'status') {
      if (message.mode !== this.mode || typeof message.session !== 'string'
        || !/^[a-zA-Z0-9_.:-]{1,96}$/.test(message.session)) {
        this.frame = null;
        this.invalidate('盒端状态来源不匹配，旧判断已撤下');
        return;
      }
      if (this.session === null) this.session = message.session;
      if (message.session !== this.session) {
        this.frame = null;
        this.invalidate('盒端状态会话变更，旧判断已撤下');
        return;
      }
      if (!['starting', 'calibrating', 'running', 'paused', 'ended', 'error'].includes(message.state)
        || typeof message.message !== 'string') return;
      if (this.phase === 'stopping' && message.state !== 'ended'
        && message.state !== 'error') return;
      if (this.requestedAction === 'pause'
        && ['starting', 'calibrating', 'running'].includes(message.state)) return;
      if (this.phase === 'running' && this.reportedState === 'running'
        && this.suppress && message.state === 'running') return;
      if (this.reportedState === 'paused' && this.requestedAction !== 'resume'
        && !['paused', 'ended', 'error'].includes(message.state)) return;
      if (this.requestedAction === 'resume' && message.state === 'paused') return;
      if (this.requiresCalibration && message.state === 'running' && !this.seenCalibration) return;
      this.reportedState = message.state;
      this.message = message.message.slice(0, 300);
      if (message.state === 'calibrating') {
        this.phase = 'calibrating';
        if (this.requiresCalibration) this.seenCalibration = true;
        this.suppress = true;
      } else if (message.state === 'running') {
        this.phase = 'running';
        this.requestedAction = null;
        this.requiresCalibration = false;
        this.suppress = false;
      } else if (message.state === 'paused') {
        this.phase = 'paused';
        this.requestedAction = null;
        this.suppress = true;
        this.epochBarrier = Math.max(this.epochBarrier, this.lastEpoch, this.lastAudioEpoch);
        if (this.audio?.phrase !== 'paused') this.audio = null;
      } else if (message.state === 'ended' || message.state === 'error') {
        this.phase = message.state;
        this.suppress = true;
        if (message.state === 'error') this.audio = null;
        if (this.pingTimer) clearInterval(this.pingTimer);
        this.pingTimer = null;
        const runner = this.runner;
        if (runner && !this.stopTimer) {
          this.stopTimer = setTimeout(() => {
            if (this.runner === runner) runner.kill();
          }, stopGraceMs);
        }
        runner?.stdin.end();
      }
      this.log({ type: 'status', session: this.session, state: message.state });
      return;
    }
    if (message.kind === 'audio') {
      const allowed = ['disabled', 'started', 'completed', 'cancelled', 'error'];
      if (message.session !== this.session || message.mode !== this.mode
        || !allowed.includes(message.state)
        || (message.sourceSeq !== undefined && (!Number.isSafeInteger(message.sourceSeq) || message.sourceSeq < 0))
        || !Number.isInteger(message.seq) || message.seq <= this.lastAudioSeq
        || !Number.isInteger(message.sourceEpoch) || message.sourceEpoch < 0
        || message.sourceEpoch < this.lastEpoch || message.sourceEpoch < this.lastAudioEpoch
        || message.sourceEpoch <= this.audioEpochBarrier
        || !Number.isFinite(message.boxNs) || message.boxNs < this.lastAudioBoxNs
        || typeof message.phrase !== 'string' || message.phrase.length > 40
        || typeof message.text !== 'string' || message.text.length > 200) return;
      // 口头恢复也由盒端执行；可信的新轮起播回执先建立栅栏，仍等重新观察。
      if (this.phase === 'paused' && this.reportedState === 'paused'
        && this.requestedAction === null && message.phrase === 'resumed'
        && message.state === 'started'
        && message.sourceEpoch > Math.max(this.lastEpoch, this.lastAudioEpoch)) {
        this.invalidate('盒端已执行语音继续，等待新轮观察');
        this.audio = null;
        this.epochBarrier = Math.max(this.epochBarrier, this.lastEpoch, this.lastAudioEpoch);
        this.audioEpochBarrier = Math.max(this.lastEpoch, this.lastAudioEpoch);
        this.requestedAction = 'resume';
        this.phase = 'resuming';
        this.requiresCalibration = true;
        this.seenCalibration = false;
      }
      // 语音结束不经过页面按钮，同会话的真实结束回执也应立即撤旧展示。
      if (['running', 'paused', 'pausing', 'resuming', 'calibrating'].includes(this.phase)
        && message.phrase === 'ended' && message.state === 'started') {
        this.invalidate('盒端已执行结束，等待本轮退出');
        this.audio = null;
        this.requestedAction = 'stop';
        this.phase = 'stopping';
      }
      if (['pausing', 'paused'].includes(this.phase) && message.phrase !== 'paused'
        && message.state !== 'cancelled') return;
      if (this.phase === 'resuming' && message.phrase !== 'resumed'
        && message.state !== 'cancelled') return;
      if (['stopping', 'ended', 'error'].includes(this.phase)
        && message.phrase !== 'ended' && message.state !== 'cancelled') return;
      this.lastAudioSeq = message.seq;
      this.lastAudioEpoch = message.sourceEpoch;
      this.lastAudioBoxNs = message.boxNs;
      if (message.state === 'cancelled' && this.audio?.phrase !== message.phrase) return;
      this.audio = message;
      this.log({ type: 'audio', session: this.session, sourceEpoch: message.sourceEpoch,
        seq: message.seq, state: message.state, phrase: message.phrase });
      return;
    }
    if (message.session !== this.session || message.mode !== this.mode) {
      if (message.kind === 'frame') {
        this.frame = null;
        this.invalidate('帧会话或模式不匹配，旧判断已撤下');
      }
      return;
    }
    if (message.kind !== 'frame') return;
    if (!this.validFrame(message)) {
      this.frame = null;
      this.invalidate('盒端帧内容无效，已撤下旧判断');
      return;
    }
    if (message.seq <= this.lastSeq || message.sourceEpoch < this.lastEpoch
      || message.observedNs <= this.lastObservedNs) {
      this.frame = null;
      this.invalidate('帧序号、时间或epoch倒退，旧判断已撤下');
      return;
    }
    this.lastSeq = message.seq;
    this.lastObservedNs = message.observedNs;
    if (message.sourceEpoch > this.lastEpoch) this.lastEpoch = message.sourceEpoch;
    const gap = message.gapEvidence;
    const sourceRef = `${message.session}:epoch${message.sourceEpoch}:${message.seq}`;
    const trustedGap = gap == null || (validGap(gap, sourceRef) &&
      (!['narrow', 'occlusion', 'held'].includes(gap.reason) || message.state === 'blocked'));
    this.frame = {
      ...message,
      gapEvidence: trustedGap ? gap ?? null : null,
      rearSurface: validRearSurface(message.rearSurface, sourceRef)
        ? message.rearSurface : null,
      corridorEvidence: validCorridorEvidence(message.corridorEvidence, sourceRef)
        ? message.corridorEvidence : null,
    };
    this.pinnedDeadline = null;
    this.pinnedFrameKey = `${message.session}:${message.sourceEpoch}:${message.seq}`;
    if (this.phase === 'running' && this.reportedState === 'running'
      && this.requestedAction === null
      && message.sourceEpoch > this.epochBarrier) this.suppress = false;
  }

  private validFrame(frame: Frame): boolean {
    if (frame.width !== 640 || frame.height !== 480
      || !Number.isInteger(frame.seq) || frame.seq < 0
      || !Number.isInteger(frame.sourceEpoch) || frame.sourceEpoch < 0
      || ![frame.observedNs, frame.emittedNs, frame.validUntilNs].every(Number.isFinite)
      || frame.observedNs > frame.emittedNs
      || frame.emittedNs > frame.validUntilNs
      || frame.validUntilNs - frame.observedNs > 500_000_000
      || typeof frame.text !== 'string' || frame.text.length > 500
      || typeof frame.state !== 'string' || frame.state.length > 80
      || typeof frame.recordDir !== 'string' || frame.recordDir.length > 500) return false;
    for (const picture of [frame.color, frame.depth]) {
      if (typeof picture !== 'string' || picture.length > 2_000_000
        || !/^[A-Za-z0-9+/]+={0,2}$/.test(picture)) return false;
      const bytes = Buffer.from(picture, 'base64');
      const dimensions = imageDimensions(bytes, 'image/jpeg');
      if (dimensions?.width !== 640 || dimensions.height !== 480) return false;
    }
    if (frame.candidate) {
      const span = frame.candidate.span;
      if (!Array.isArray(span) || span.length !== 4 || !span.every(Number.isFinite)
        || span[0] < 0 || span[0] >= 640 || span[2] < 0 || span[2] >= 640
        || span[1] < 0 || span[1] >= 480 || span[3] < 0 || span[3] >= 480
        || span[0] === span[2] && span[1] === span[3]
        || frame.candidate.sourceRef !==
          `${frame.session}:epoch${frame.sourceEpoch}:${frame.seq}`) return false;
    }
    return true;
  }

  snapshot() {
    const now = this.now();
    const sync = this.offsetUpper !== null && this.lastPongAt !== null
      && now >= this.lastPongAt && now - this.lastPongAt <= clockMaxAgeMs;
    const proposedDeadline = sync && this.frame
      ? this.frame.validUntilNs / 1e6 - this.offsetUpper! : null;
    if (proposedDeadline !== null && this.frame
      && this.pinnedFrameKey ===
        `${this.frame.session}:${this.frame.sourceEpoch}:${this.frame.seq}`) {
      this.pinnedDeadline = Math.min(this.pinnedDeadline ?? proposedDeadline, proposedDeadline);
    }
    const deadlineMonoMs = sync ? this.pinnedDeadline : null;
    const current = Boolean(this.runner && this.frame && sync
      && deadlineMonoMs !== null && now < deadlineMonoMs
      && this.phase === 'running' && this.reportedState === 'running'
      && !this.suppress && this.frame.sourceEpoch > this.epochBarrier);
    return {
      session: this.session, mode: this.mode, phase: this.phase,
      processActive: Boolean(this.runner),
      reportedState: this.reportedState, requestedAction: this.requestedAction,
      message: this.message, clockStatus: sync ? 'matched' : 'unverified',
      frame: this.frame ? {
        ...this.frame, candidate: current ? this.frame.candidate : null,
        gapEvidence: current ? (this.frame.gapEvidence ?? null) : null,
        rearSurface: current ? (this.frame.rearSurface ?? null) : null,
        corridorEvidence: current ? (this.frame.corridorEvidence ?? null) : null,
        text: current ? this.frame.text : '',
      } : null,
      audio: this.audio,
      current, deadlineMonoMs, serverMonoAtSend: now,
    };
  }

  shutdown() {
    if (this.shuttingDown) return;
    this.shuttingDown = true;
    this.clearTimers();
    this.invalidate('大屏关闭，本轮控制通道已撤销');
    const runner = this.runner;
    if (!runner) return;
    this.phase = 'stopping';
    try { this.write({ action: 'stop' }); } catch { /* 连接失效时由超时清理。 */ }
    runner.stdin.end();
    this.stopTimer = setTimeout(() => {
      if (this.runner === runner) runner.kill();
    }, 2_000);
  }
}
