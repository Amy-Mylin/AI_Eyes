import { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Camera, Clock3, Pause, Play, RotateCcw, Square, TriangleAlert } from 'lucide-react';
import './styles.css';
import './classroom.css';
import type { GapEvidence } from '../shared/classroomGap.ts';
import type { RearSurface } from '../shared/classroomRearSurface.ts';
import { orientedCorridorGrid, type CorridorCell,
  type CorridorEvidence } from '../shared/classroomCorridor.ts';

type Mode = 'live' | 'replay';
type Action = 'start' | 'pause' | 'resume' | 'stop' | 'confirm_scene';
type Frame = {
  kind: 'frame'; session: string; seq: number; mode: Mode; sourceEpoch: number;
  observedNs: number; emittedNs: number; validUntilNs: number;
  original?: { frameIndex: number; receivedNs: number };
  color: string; depth: string; width: 640; height: 480;
  candidate: null | { span: [number, number, number, number]; sourceRef: string };
  gapEvidence?: GapEvidence | null;
  rearSurface?: RearSurface | null;
  corridorEvidence?: CorridorEvidence | null;
  text: string; state: string; recordDir: string;
};
type AudioReceipt = { kind: 'audio'; session: string; mode: Mode; sourceEpoch: number;
  seq: number; state: 'disabled' | 'started' | 'completed' | 'cancelled' | 'error';
  phrase: string; text: string; boxNs: number; reason?: string; exitCode?: number; sourceSeq?: number };
type Snapshot = {
  session: string | null; mode: Mode | null; phase: string; processActive: boolean;
  reportedState: string | null; requestedAction: Action | null;
  message: string; clockStatus: string; frame: Frame | null;
  audio: AudioReceipt | null;
  current: boolean; deadlineMonoMs: number | null; serverMonoAtSend: number;
};
type Picture = { key: string; color: string; depth: string };
const phaseName: Record<string, string> = {
  idle: '待机', starting: '启动中', calibrating: '建立参考',
  running: '观察中', pausing: '等待暂停', paused: '已暂停',
  resuming: '重新标定', stopping: '正在结束',
  ended: '已结束', error: '连接异常',
};
const actionName: Record<Action, string> = {
  start: '开始', pause: '暂停', resume: '继续', stop: '结束',
  confirm_scene: '确认本轮单椅场地',
};
const audioStateName: Record<AudioReceipt['state'], string> = {
  disabled: '未启用声音', started: '播放进程已启动',
  completed: '播放进程已结束（听感另验）',
  cancelled: '旧播放已取消', error: '播放失败，已静音',
};
const phraseName: Record<string, string> = {
  started: '开始观察', narrow: '空隙收窄', blocked: '新增遮挡',
  unknown: '情况未知', candidate: '可见空隙候选', restored: '候选恢复',
  paused: '已暂停', resumed: '已继续', ended: '已结束',
};

function GapReadout({ gap }: { gap: GapEvidence }) {
  const { baselinePx, currentPx, reason } = gap;
  const hasMeasurement = baselinePx !== null && currentPx !== null
    && Number.isFinite(baselinePx) && baselinePx > 0
    && Number.isFinite(currentPx) && currentPx >= 0
    && Number.isFinite(gap.thresholdRatio) && gap.thresholdRatio > 0 && gap.thresholdRatio <= 1;
  const difference = hasMeasurement ? 100 * (baselinePx - currentPx) / baselinePx : null;
  const belowThreshold = hasMeasurement && currentPx <= baselinePx * gap.thresholdRatio;
  const narrowConfirmed = belowThreshold && gap.narrowFrames >= gap.requiredFrames;
  const narrowStatus = !belowThreshold ? '当前未到门槛'
    : narrowConfirmed ? '已满足收窄测量条件' : '尚在连续确认';
  const describe = {
    narrow: '已确认收窄', occlusion: '检测到新增遮挡', pending: '正在确认收窄',
    observing: currentPx === null ? '等待两侧边界' : '正在观察间隔', held: '等待重新确认',
  }[reason];
  return <div className="classroom-gap">
    <strong>{describe}</strong>
    <p>初始间隔 {baselinePx === null ? '待建立' : baselinePx + ' 像素'}　当前 {currentPx === null ? '未测得' : currentPx + ' 像素'}</p>
    {difference !== null && <p>相对初始{Math.abs(difference) < 0.05 ? '基本一致' :
      `${difference > 0 ? '缩小' : '增大'} ${Math.abs(difference).toFixed(1)}%`}</p>}
    {hasMeasurement && <p>
      收窄门：初始的 {Number((100 * gap.thresholdRatio).toFixed(1))}% 或以下；
      本帧连续 {gap.narrowFrames}/{gap.requiredFrames} 帧，{narrowStatus}
      {reason === 'held' ? '（等待重新确认，不据此提示新风险）' : ''}。
    </p>}
    {reason === 'occlusion' && narrowConfirmed && <p>本帧同时满足收窄与新增遮挡条件，按盒端遮挡提示停步。</p>}
    {reason === 'occlusion' && gap.newNearFraction !== undefined && <p>检查区内，新增近物占参考像素的 {(gap.newNearFraction * 100).toFixed(1)}%{gap.nearFrames === undefined ? '' : `，已连续 ${gap.nearFrames} 帧达到遮挡条件`}。</p>}
  </div>;
}

function CoverageBar({ label, count, total }: {
  label: string; count: number; total: number;
}) {
  const percent = Math.round(count * 100 / total);
  return <div className="classroom-coverage">
    <div><span>{label}</span><span>{count}/{total} 格 · {percent}%</span></div>
    <div className="classroom-coverage-track" role="meter" aria-label={label}
      aria-valuemin={0} aria-valuemax={total} aria-valuenow={count}>
      <span style={{ width: `${percent}%` }} />
    </div>
  </div>;
}

const cellClass: Record<CorridorCell, string> = {
  '已观测': 'observed', '受阻': 'blocked', '未知': 'unknown',
};

function CorridorGrid({ grid }: { grid: CorridorCell[][] }) {
  const rows = orientedCorridorGrid(grid);
  return <figure className="classroom-grid-figure">
    <figcaption>本帧空间检查 · 固定观察窗</figcaption>
    <p>远 ↑</p>
    <div className="classroom-grid" role="img" aria-label="固定观察窗俯视网格，远处在上，镜头左侧在左"
      style={{ gridTemplateColumns: `repeat(${rows[0].length}, minmax(0, 1fr))` }}>
      {rows.flatMap((row, rowIndex) => row.map((cell, columnIndex) =>
        <span key={`${rowIndex}-${columnIndex}`} className={`classroom-cell ${cellClass[cell]}`} />))}
    </div>
    <p>镜头左 ←　近 ↓　→ 镜头右</p>
    <div className="classroom-grid-legend">
      <span><i className="observed" />已观测</span>
      <span><i className="blocked" />受阻</span>
      <span><i className="unknown" />未知</span>
    </div>
  </figure>;
}

function CorridorReadout({ evidence }: { evidence: CorridorEvidence | null }) {
  if (!evidence) return <div className="classroom-facts">
    <strong>等待盒端空间检查</strong>
    <p>尚无当前帧的范围和覆盖数据，不能判断两椅间是否可走。</p>
    <p>身体占用待建档。</p>
  </div>;
  const [left, right, near, far] = evidence.scope;
  return <div className="classroom-facts">
    <strong>待确认 · 不可作为通行许可</strong>
    <p>实际检查范围：横向 {left.toFixed(2)}～{right.toFixed(2)} 米；
      前方 {near.toFixed(2)}～{far.toFixed(2)} 米；
      检查高度 0～{evidence.analysisHeightM.toFixed(2)} 米。</p>
    <p>人体状态：身体占用待建档。</p>
    {evidence.centerLine ? <>
      <p className="classroom-center"><strong>前向中心列 {evidence.centerLine.observedSegments}/
        {evidence.centerLine.totalSegments} 段已观测</strong>；
        受阻 {evidence.centerLine.blockedSegments} 段，未知 {evidence.centerLine.unknownSegments} 段。</p>
      {evidence.centerLine.issues.map((issue, index) =>
        <p key={`${index}-${issue.zNearM}`} className="classroom-center-issue">
          前方 {issue.zNearM.toFixed(2)}～{issue.zFarM.toFixed(2)} 米：
          {issue.status === 'blocked' ? '受阻，' : issue.status === 'unknown' ? '未知，' : ''}
          {issue.reasons.join('；')}
        </p>)}
      <p>中心列只代表正前方观测，不是身体路线。</p>
    </> : <p>前向中心列：等待分段依据。</p>}
    {evidence.grid && <CorridorGrid grid={evidence.grid} />}
    <details><summary>候选配置来源</summary>
      <p className="classroom-profile">profileId：{evidence.profileId} · 状态未知</p>
    </details>
    <p className="classroom-window-label">全检查窗 · {evidence.totalCells} 格</p>
    <div className="classroom-coverage-list">
      <CoverageBar label="已观测" count={evidence.observedCells} total={evidence.totalCells} />
      <CoverageBar label="地面覆盖" count={evidence.floorCells} total={evidence.totalCells} />
      <CoverageBar label="检查高度覆盖" count={evidence.completeHeightCells} total={evidence.totalCells} />
    </div>
    <p>全窗障碍 {evidence.blockedCells} 格；全窗地面缺口 {evidence.missingFloorCells} 格、
      全窗高度缺口 {evidence.missingHeightCells} 格。缺口可与障碍重叠，不能据此推断中心列缺口。</p>
  </div>;
}

function ClassroomPage() {
  const [choice, setChoice] = useState<Mode>('live');
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [picture, setPicture] = useState<Picture | null>(null);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [now, setNow] = useState(() => performance.now());
  const firstDeadline = useRef(new Map<string, number>());
  const revoked = useRef(new Set<string>());
  const decodeGeneration = useRef(0);
  const requestGeneration = useRef(0);
  const reading = useRef(false);
  const controlInFlight = useRef(false);
  const controlEpoch = useRef(0);
  const decodedKey = useRef<string | null>(null);
  const pendingDecodeKey = useRef<string | null>(null);
  const deadlineTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [localHold, setLocalHold] = useState(false);

  const frameKey = (frame: Frame) => `${frame.session}:${frame.sourceEpoch}:${frame.seq}`;
  const localDeadline = snapshot?.frame
    ? firstDeadline.current.get(frameKey(snapshot.frame)) : undefined;
  const active = Boolean(connected && !localHold && snapshot?.current && snapshot.frame
    && localDeadline !== undefined && now < localDeadline
    && !revoked.current.has(frameKey(snapshot.frame))
    && picture?.key === frameKey(snapshot.frame));
  if (snapshot?.frame && localDeadline !== undefined && now >= localDeadline)
    revoked.current.add(frameKey(snapshot.frame));

  useEffect(() => {
    let mounted = true;
    const read = async () => {
      if (reading.current || controlInFlight.current) return;
      reading.current = true;
      const t0 = performance.now();
      const epoch = controlEpoch.current;
      try {
        const response = await fetch('/api/classroom', { cache: 'no-store' });
        if (!response.ok) throw Error('教室状态接口不可用');
        const data = await response.json() as Snapshot;
        if (!mounted || epoch !== controlEpoch.current) return;
        const t1 = performance.now();
        if (!Number.isFinite(data.serverMonoAtSend) || data.serverMonoAtSend > 1e12)
          throw Error('服务时钟不可核对');
        if (data.frame && data.deadlineMonoMs !== null) {
          const key = frameKey(data.frame);
          // 使用请求发起时刻映射最早期限，完整HTTP传输年龄自动扣除。
          const proposed = t0 + data.deadlineMonoMs - data.serverMonoAtSend;
          firstDeadline.current.set(key,
            Math.min(firstDeadline.current.get(key) ?? proposed, proposed));
          while (firstDeadline.current.size > 16)
            firstDeadline.current.delete(firstDeadline.current.keys().next().value!);
          if (t1 >= firstDeadline.current.get(key)!) revoked.current.add(key);
          if (!data.current) revoked.current.add(key);
          while (revoked.current.size > 16)
            revoked.current.delete(revoked.current.values().next().value!);
          if (deadlineTimer.current) clearTimeout(deadlineTimer.current);
          const remaining = firstDeadline.current.get(key)! - t1;
          if (remaining > 0 && !revoked.current.has(key)) {
            deadlineTimer.current = setTimeout(() => {
              revoked.current.add(key);
              setNow(performance.now());
            }, remaining);
          }
        }
        setSnapshot(data);
        if (data.mode && !['idle', 'ended', 'error'].includes(data.phase))
          setChoice(data.mode);
        if (data.current && data.phase === 'running') setLocalHold(false);
        setConnected(true);
        setError('');
        setNow(t1);
        if (data.frame) {
          const key = frameKey(data.frame);
          if (decodedKey.current !== key && pendingDecodeKey.current !== key) {
            const generation = ++decodeGeneration.current;
            pendingDecodeKey.current = key;
            const color = 'data:image/jpeg;base64,' + data.frame.color;
            const depth = 'data:image/jpeg;base64,' + data.frame.depth;
            const first = new Image();
            const second = new Image();
            first.src = color;
            second.src = depth;
            void Promise.all([first.decode(), second.decode()])
              .then(() => {
                if (mounted && generation === decodeGeneration.current) {
                  decodedKey.current = key;
                  pendingDecodeKey.current = null;
                  setPicture({ key, color, depth });
                }
              })
              .catch(() => {
                if (mounted && generation === decodeGeneration.current) {
                  pendingDecodeKey.current = null;
                  decodedKey.current = null;
                  revoked.current.add(key);
                  setPicture(null);
                  setError('本帧两路JPEG未能同时解码，已撤下标注');
                }
              });
          }
        } else {
          if (deadlineTimer.current) clearTimeout(deadlineTimer.current);
          decodeGeneration.current += 1;
          decodedKey.current = null;
          pendingDecodeKey.current = null;
          setPicture(null);
        }
      } catch (cause) {
        if (mounted) {
          setConnected(false);
          setError(cause instanceof Error ? cause.message : '教室状态暂时不可用');
        }
      } finally {
        reading.current = false;
      }
    };
    void read();
    const timer = window.setInterval(() => { void read(); setNow(performance.now()); }, 150);
    const visible = () => {
      const instant = performance.now();
      setNow(instant);
      for (const [key, deadline] of firstDeadline.current)
        if (instant >= deadline) revoked.current.add(key);
      if (!document.hidden) void read();
    };
    window.addEventListener('visibilitychange', visible);
    window.addEventListener('focus', visible);
    return () => {
      mounted = false;
      decodeGeneration.current += 1;
      if (deadlineTimer.current) clearTimeout(deadlineTimer.current);
      window.clearInterval(timer);
      window.removeEventListener('visibilitychange', visible);
      window.removeEventListener('focus', visible);
    };
  }, []);

  const control = async (action: Action) => {
    if (busy) return;
    setBusy(true);
    controlInFlight.current = true;
    controlEpoch.current += 1;
    setLocalHold(true);
    setSnapshot((previous) => previous ? {
      ...previous,
      current: false,
      requestedAction: action,
      phase: action === 'stop' ? 'stopping' : previous.phase,
      frame: previous.frame ? { ...previous.frame, candidate: null,
        gapEvidence: null, rearSurface: null, corridorEvidence: null, text: '' } : null,
    } : previous);
    if (action === 'start') {
      decodedKey.current = null;
      pendingDecodeKey.current = null;
      setPicture(null);
    }
    setError('');
    const generation = ++requestGeneration.current;
    try {
      const response = await fetch('/api/classroom/control', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(action === 'start' ? { action, mode: choice } : { action }),
      });
      const data = await response.json();
      if (!response.ok) throw Error(data.error || '操作未被接收');
      if (generation === requestGeneration.current) {
        setSnapshot(data as Snapshot);
        setNow(performance.now());
      }
    } catch (cause) {
      if (generation === requestGeneration.current)
        setError(cause instanceof Error ? cause.message : '请求失败');
    } finally {
      controlInFlight.current = false;
      setBusy(false);
    }
  };

  const frame = snapshot?.frame;
  const matched = frame && picture?.key === frameKey(frame);
  const overlay = active && matched ? frame?.candidate : null;
  const gap = active && matched ? frame.gapEvidence : null;
  const rearSurface = active && matched ? frame.rearSurface : null;
  const corridorEvidence = active && matched ? frame.corridorEvidence ?? null : null;
  const span = gap?.span;
  const currentText = active && matched ? frame.text : '';
  const phase = snapshot?.phase || 'idle';
  const canStart = !busy && !snapshot?.processActive
    && ['idle', 'ended', 'error'].includes(phase);
  const canPause = !busy && (phase === 'running' || phase === 'calibrating');
  const canConfirmScene = canPause && snapshot?.mode === 'live';
  const canResume = !busy && phase === 'paused';
  const canStop = !busy && snapshot?.processActive
    && !['idle', 'ended', 'stopping'].includes(phase);

  return (
    <div className="classroom-shell">
      <header className="topbar">
        <a href="./index.html" className="brand classroom-brand">
          <img src="/引入微光-logo.png" alt="" />
          <span><strong>引入微光</strong><small>AI眼镜运行可视化</small></span>
        </a>
        <span className="classroom-top-name">教室观察 · 实机与回放</span>
        <a href="./index.html">返回运行大屏 ↗</a>
      </header>
      <main>
        <div className="page-heading">
          <div><div className="eyebrow"><span />本机受控实验</div>
            <h1>教室观察<span>实机单椅引导 · 已录固定机位回放</span></h1></div>
        </div>
        <div className="classroom-controls panel">
          <label>输入来源
            <select value={canStart ? choice : snapshot?.mode || choice} disabled={!canStart}
              onChange={(event) => setChoice(event.target.value as Mode)}>
              <option value="live">实机采集</option><option value="replay">已录回放</option>
            </select>
          </label>
          <button type="button" disabled={!canStart} onClick={() => void control('start')}>
            <Play size={16} />开始</button>
          <button type="button" disabled={!canPause} onClick={() => void control('pause')}>
            <Pause size={16} />暂停</button>
          <button type="button" disabled={!canConfirmScene}
            title="确认起步后方0.4米至前方6.1米、左右各2米内只有一把固定椅子，20秒内没有其他人或物移动"
            onClick={() => void control('confirm_scene')}>
            确认前6.1米、后0.4米、左右各2米内单椅静止且20秒无人移动</button>
          <button type="button" disabled={!canResume} onClick={() => void control('resume')}>
            <RotateCcw size={16} />继续</button>
          <button type="button" disabled={!canStop} onClick={() => void control('stop')}>
            <Square size={16} />结束</button>
          <div className="control-status">
            <strong>{phaseName[phase] || '等待状态'}</strong>
            {snapshot?.requestedAction && <span>已请求{actionName[snapshot.requestedAction]}</span>}
            <span>盒端：{snapshot?.reportedState
              ? phaseName[snapshot.reportedState] || '等待核对' : '未报告'}</span>
          </div>
        </div>
        {error && <p className="classroom-alert" role="alert"><TriangleAlert size={16} />{error}</p>}
        <div className="workspace classroom-workspace">
          <div className="main-column classroom-visuals">
            <section className="panel">
              <div className="panel-title"><span><Camera size={17} /><h2>眼镜第一视角</h2></span>
                <span className="mini-label">{active ? '当前有效' : '等待或历史画面'}</span></div>
              <div className="classroom-image">
                {matched ? <img src={picture.color} alt="本轮彩色相机画面" />
                  : <p>等待同帧彩色JPEG完成解码</p>}
              </div>
            </section>
            <section className="panel">
              <div className="panel-title"><span><Camera size={17} /><h2>深度原像素画面</h2></span>
                <span className="mini-label">{rearSurface ? '中央观察窗为本帧盒端检测'
                  : span ? '两端标记为本帧测量边界'
                    : overlay ? '同帧可见空隙候选' : '等待有效边界'}</span></div>
              <div className="classroom-image">
                {matched ? <><img src={picture.depth} alt="本轮深度JPEG可视图" />
                  {(span || overlay || rearSurface) && <svg viewBox="0 0 640 480" preserveAspectRatio="xMidYMid meet"
                    aria-label="深度原像素标注">
                    {overlay && <line x1={overlay.span[0]} y1={overlay.span[1]}
                      x2={overlay.span[2]} y2={overlay.span[3]} />}
                    {span && <g className="gap-measurement">
                      {!overlay && <line strokeDasharray="4 4" x1={span[0]} y1={span[1]} x2={span[2]} y2={span[3]} />}
                      <line x1={span[0]} x2={span[0]} y1={span[1]-6} y2={span[1]+6} />
                      <line x1={span[2]} x2={span[2]} y1={span[3]-6} y2={span[3]+6} />
                    </g>}
                    {rearSurface && <rect className="rear-surface-roi"
                      x={rearSurface.roi[0]} y={rearSurface.roi[1]}
                      width={rearSurface.roi[2] - rearSurface.roi[0]}
                      height={rearSurface.roi[3] - rearSurface.roi[1]} />}
                  </svg>}</> : <p>等待同帧深度JPEG完成解码</p>}
              </div>
              <div className="classroom-facts classroom-rear-surface">
                <strong>中央观察窗：{rearSurface
                  ? rearSurface.state === 'surface' ? '当前近物' : '未知'
                  : '等待盒端同帧检测'}</strong>
                {rearSurface && <p>距离：{rearSurface.distanceM === null
                  ? '未测得' : `${rearSurface.distanceM.toFixed(2)} 米`}</p>}
                <p>入口地面及整段净高待确认。</p>
              </div>
              {gap && <div className="classroom-facts"><GapReadout gap={gap} /></div>}
            </section>
          </div>
          <div className="side-column classroom-summary">
            <section className="panel">
              <div className="panel-title"><span><Clock3 size={17} /><h2>观察状态与时效</h2></span></div>
              <div className="classroom-facts">
                <p className="classroom-mode">{snapshot?.mode === 'replay'
                  ? '已录回放 · 代表片段快进'
                  : snapshot?.mode === 'live' ? '实机本轮' : '等待选择并开始'}</p>
                <p>盒端说明：{snapshot?.message || '尚未启动'}</p>
                <p>画面：{active ? '同帧当前有效' : matched ? '历史画面，旧线已撤' : '等待同帧图像'}</p>
                <p>当前候选：{overlay ? '深度图中的可见空隙' : '无当前候选'}</p>
                <p className="record-location">保存位置：{frame?.recordDir || '未提供'}</p>
                {snapshot?.mode === 'replay' && <p>原录像帧号：
                  {frame?.original?.frameIndex ?? '未提供'} · 原接收时刻：
                  {frame?.original?.receivedNs ?? '未提供'} ns</p>}
                <details><summary>来源与时钟诊断</summary>
                  <p>本轮：{snapshot?.session || '未提供'}；序号：
                    {frame?.seq ?? '—'}；来源epoch：{frame?.sourceEpoch ?? '—'}</p>
                  <p>盒端原状态：{snapshot?.reportedState || '未报告'}；
                    操作阶段：{phase}；帧状态：{frame?.state || '—'}</p>
                  <p>时钟握手：{snapshot?.clockStatus === 'matched' ? '有效' : '未核对'}；
                    期限按盒端validUntilNs和ping偏移保守换算。</p>
                  <p>候选来源：{overlay?.sourceRef || '当前无'}</p>
                </details>
              </div>
            </section>
            <section className="panel">
              <div className="panel-title"><span><TriangleAlert size={17} /><h2>本帧空间检查</h2></span>
                <span className="mini-label">{corridorEvidence ? '同帧覆盖' : '等待数据'}</span></div>
              <CorridorReadout evidence={corridorEvidence} />
            </section>
            <section className="panel">
              <div className="panel-title"><span><TriangleAlert size={17} /><h2>盒端判断</h2></span></div>
              <div className="classroom-facts">
                <strong>{currentText || '当前无有效提示'}</strong>
                {currentText && frame && <p>观测组 {frame.sourceEpoch} · 第 {frame.seq} 帧</p>}
                <p>此处展示盒端状态文字，不代表声音已实际播放。</p>
              </div>
            </section>
            <section className="panel">
              <div className="panel-title"><span><TriangleAlert size={17} /><h2>最近播放回执</h2></span></div>
              <div className="classroom-facts">
                <strong>{snapshot?.audio
                  ? `${phraseName[snapshot.audio.phrase] || '静音'} · ${audioStateName[snapshot.audio.state]}`
                  : '尚无播放器回执'}</strong>
                <p>{snapshot?.audio?.text || '文字状态与实际声音分别记录。'}</p>
                {snapshot?.audio?.reason && <p>原因：{snapshot.audio.reason}</p>}
                {snapshot?.audio?.sourceSeq !== undefined &&
                  ['narrow', 'blocked', 'candidate', 'unknown', 'restored'].includes(snapshot.audio.phrase) &&
                  <p>回执关联观测组 {snapshot.audio.sourceEpoch} · 第 {snapshot.audio.sourceSeq} 帧</p>}
                <p>此处仅显示盒端播放子进程状态；completed 不代表用户已听到。</p>
              </div>
            </section>
          </div>
        </div>
      </main>
    </div>
  );
}

createRoot(document.getElementById('root')!).render(<ClassroomPage />);
