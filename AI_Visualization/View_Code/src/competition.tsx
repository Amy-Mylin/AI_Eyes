import { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Camera, Clock3, Eye, Layers3, List, Volume2, X } from 'lucide-react';
import {
  displayAudioRelation, currentFrameVisible, frameKey, mapDeadline,
  type AudioIdentity, type FrameIdentity,
} from './competitionState';
import './competition.css';

type HistoryFrame = {
  seq: number; rgb: string; depth: string; overlay: string | null;
  bbox: [number, number, number, number] | null;
  depthM: number | null; state: string; text: string;
  spoken: string | null; receipt: string | null;
  latencyMs: number | null; playedMs: number | null;
  offsetS: number; capturedAtLocal: string; sourceNs: number;
  colorFrame: number; depthFrame: number;
  sourceEpoch: number;
  sourceSha256: { rgb: string; z16: string };
  audioEvent: null | {
    session: string; sourceEpoch: number; sourceSeq: number;
    started: { seq: number; boxNs: number; state: string; text: string };
    terminal: { seq: number; boxNs: number; state: string; text: string };
  };
};
type History = {
  schema: string; sourceSession: string; frames: HistoryFrame[];
  scene: {
    image: string; video: string; captureStartedAtLocal: string;
    frameId: string; kind: string; separateFromWearableSession: boolean;
  };
  depthLegend: { rangeM: [number, number] };
};
type CurrentFrame = FrameIdentity & {
  kind: 'frame'; mode: 'live' | 'replay'; state: string;
  color: string; depth: string; text: string;
  candidate: null | { span: [number, number, number, number]; sourceRef: string };
  rearSurface?: {
    distanceM: number | null; sourceRef: string;
    roi: [number, number, number, number]; state: 'surface' | 'unknown';
  } | null;
  original?: { frameIndex: number; receivedNs: number };
  recordDir: string;
};
type CurrentSnapshot = {
  session: string | null; mode: 'live' | 'replay' | null;
  phase: string; reportedState: string | null; message: string;
  frame: CurrentFrame | null; audio: AudioIdentity | null;
  current: boolean; deadlineMonoMs: number | null; serverMonoAtSend: number;
};
type ImagePair = { key: string; color: string; depth: string };
const historyNames: Record<number, string> = {
  3435: '补充观察', 3439: '首次停步', 3580: '播报取消',
};
const receiptNames: Record<string, string> = {
  started: '已起播', completed: '已完成回执', cancelled: '已取消',
  error: '播放失败', disabled: '声音未启用',
};
const phaseNames: Record<string, string> = {
  idle: '待机', starting: '启动中', calibrating: '建立参考',
  running: '观察中', paused: '已暂停', stopping: '正在结束',
  ended: '已结束', error: '连接异常', resuming: '恢复中',
};

function CompetitionPage() {
  const [mode, setMode] = useState<'history' | 'current'>('history');
  const [history, setHistory] = useState<History | null>(null);
  const [historyError, setHistoryError] = useState('');
  const [selectedSeq, setSelectedSeq] = useState(3439);
  const [historyPair, setHistoryPair] = useState<ImagePair | null>(null);
  const [livePair, setLivePair] = useState<ImagePair | null>(null);
  const [current, setCurrent] = useState<CurrentSnapshot | null>(null);
  const [connected, setConnected] = useState(false);
  const [currentError, setCurrentError] = useState('');
  const [showProjection, setShowProjection] = useState(true);
  const [now, setNow] = useState(() => performance.now());
  const [sceneOpen, setSceneOpen] = useState(false);
  const [logOpen, setLogOpen] = useState(false);
  const historyGeneration = useRef(0);
  const liveGeneration = useRef(0);
  const lastDecodedKey = useRef<string | null>(null);
  const decodingKey = useRef<string | null>(null);
  const reading = useRef(false);
  const deadlines = useRef(new Map<string, number>());
  const revoked = useRef(new Set<string>());
  const deadlineTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const loadHistory = () => {
    setHistoryError('');
    void fetch('/competition/history.json', { cache: 'no-store' })
      .then((response) => {
        if (!response.ok) throw Error('历史资料未能读取');
        return response.json() as Promise<History>;
      }).then((data) => {
        if (data.schema !== 'ai-eyes-competition-history.v1'
          || data.frames.map((item) => item.seq).join(',') !== '3435,3439,3580') {
          throw Error('历史帧来源版本不匹配');
        }
        setHistory(data);
      }).catch((cause: Error) => setHistoryError(cause.message));
  };
  useEffect(loadHistory, []);

  const selected = history?.frames.find((item) => item.seq === selectedSeq) || null;
  useEffect(() => {
    if (!selected) return;
    const key = String(selected.seq);
    const generation = ++historyGeneration.current;
    const color = new Image();
    const depth = new Image();
    color.src = selected.rgb;
    depth.src = selected.depth;
    void Promise.all([color.decode(), depth.decode()])
      .then(() => {
        if (generation === historyGeneration.current)
          setHistoryPair({ key, color: selected.rgb, depth: selected.depth });
      })
      .catch(() => {
        if (generation === historyGeneration.current) {
          setHistoryPair(null);
          setHistoryError('本帧彩色或深度图片无法解码，可重试读取历史资料');
        }
      });
  }, [selected?.seq, history]);

  useEffect(() => {
    if (mode !== 'current') return;
    let active = true;
    const read = async () => {
      if (reading.current) return;
      reading.current = true;
      const t0 = performance.now();
      try {
        const response = await fetch('/api/classroom', { cache: 'no-store' });
        if (!response.ok) throw Error('当前系统状态接口未连接');
        const data = await response.json() as CurrentSnapshot;
        if (!active || !Number.isFinite(data.serverMonoAtSend)) return;
        const t1 = performance.now();
        if (data.frame) {
          const key = frameKey(data.frame);
          const proposed = mapDeadline(t0, data.serverMonoAtSend,
            data.deadlineMonoMs, deadlines.current.get(key));
          if (proposed !== null) deadlines.current.set(key, proposed);
          while (deadlines.current.size > 12)
            deadlines.current.delete(deadlines.current.keys().next().value!);
          if (!data.current || proposed === null || t1 >= proposed)
            revoked.current.add(key);
          while (revoked.current.size > 12)
            revoked.current.delete(revoked.current.values().next().value!);
          if (deadlineTimer.current) clearTimeout(deadlineTimer.current);
          if (data.current && proposed !== null && t1 < proposed
            && !revoked.current.has(key)) {
            deadlineTimer.current = setTimeout(() => {
              revoked.current.add(key);
              setNow(performance.now());
            }, proposed - t1);
          }
          if (lastDecodedKey.current !== key && decodingKey.current !== key) {
            const generation = ++liveGeneration.current;
            decodingKey.current = key;
            const colorUrl = 'data:image/jpeg;base64,' + data.frame.color;
            const depthUrl = 'data:image/jpeg;base64,' + data.frame.depth;
            const color = new Image();
            const depth = new Image();
            color.src = colorUrl;
            depth.src = depthUrl;
            void Promise.all([color.decode(), depth.decode()])
              .then(() => {
                if (active && generation === liveGeneration.current) {
                  lastDecodedKey.current = key;
                  decodingKey.current = null;
                  setLivePair({ key, color: colorUrl, depth: depthUrl });
                }
              })
              .catch(() => {
                if (active && generation === liveGeneration.current) {
                  decodingKey.current = null;
                  lastDecodedKey.current = null;
                  revoked.current.add(key);
                  setLivePair(null);
                  setCurrentError('同帧两张JPEG未能一起解码，已撤下旧标注');
                }
              });
          }
        } else {
          liveGeneration.current += 1;
          lastDecodedKey.current = null;
          decodingKey.current = null;
          setLivePair(null);
        }
        setCurrent(data);
        setConnected(true);
        setCurrentError('');
        setNow(t1);
      } catch (cause) {
        if (active) {
          setConnected(false);
          setCurrentError(cause instanceof Error ? cause.message : '当前系统暂时无法读取');
        }
      } finally { reading.current = false; }
    };
    void read();
    const timer = window.setInterval(() => { void read(); setNow(performance.now()); }, 180);
    const visible = () => {
      const instant = performance.now();
      setNow(instant);
      for (const [key, deadline] of deadlines.current)
        if (instant >= deadline) revoked.current.add(key);
      if (!document.hidden) void read();
    };
    window.addEventListener('visibilitychange', visible);
    window.addEventListener('focus', visible);
    return () => {
      active = false;
      liveGeneration.current += 1;
      if (deadlineTimer.current) clearTimeout(deadlineTimer.current);
      window.clearInterval(timer);
      window.removeEventListener('visibilitychange', visible);
      window.removeEventListener('focus', visible);
    };
  }, [mode]);

  const historyReady = selected && historyPair?.key === String(selected.seq);
  const liveFrame = current?.frame || null;
  const liveReady = liveFrame && livePair?.key === frameKey(liveFrame);
  const deadline = liveFrame ? deadlines.current.get(frameKey(liveFrame)) ?? null : null;
  const liveActive = mode === 'current' && currentFrameVisible({
    connected, current: current?.current || false, now, deadline,
    frame: liveFrame, decodedKey: livePair?.key || null,
  }) && !revoked.current.has(frameKey(liveFrame!));
  const showingHistory = mode === 'history';
  const color = showingHistory
    ? historyReady ? historyPair.color : null
    : liveReady ? livePair.color : null;
  const depth = showingHistory
    ? historyReady ? historyPair.depth : null
    : liveReady ? livePair.depth : null;
  const depthBox = showingHistory && historyReady ? selected.bbox : null;
  const depthSpan = !showingHistory && liveActive ? liveFrame?.candidate?.span : null;
  const liveRear = !showingHistory && liveActive
    && liveFrame?.rearSurface?.state === 'surface'
    && liveFrame.rearSurface.sourceRef ===
      `${liveFrame.session}:epoch${liveFrame.sourceEpoch}:${liveFrame.seq}`
    ? liveFrame.rearSurface : null;
  const stateText = showingHistory ? selected?.text
    : liveActive ? liveFrame?.text : null;
  const audio = current?.audio || null;
  const historicalAudioMatched = Boolean(selected?.audioEvent
    && selected.audioEvent.session === history?.sourceSession
    && selected.audioEvent.sourceEpoch === selected.sourceEpoch
    && selected.audioEvent.sourceSeq === selected.seq);
  const relation = showingHistory
    ? historicalAudioMatched ? 'current' : selected?.audioEvent ? 'unconfirmed' : 'none'
    : displayAudioRelation(liveFrame, audio, liveActive);
  const phrase = showingHistory
    ? historicalAudioMatched ? selected?.audioEvent?.terminal.text : null : audio?.text;
  const receipt = showingHistory
    ? historicalAudioMatched ? selected?.audioEvent?.terminal.state : null : audio?.state;
  const soundTitle = showingHistory
    ? historicalAudioMatched ? '本帧已存提示'
      : selected?.audioEvent ? '回执关联待确认' : '本帧无播放回执'
    : relation === 'current' ? '当前帧提示'
      : relation === 'recent' ? `最近提示 · 源帧 ${audio?.sourceSeq}`
        : relation === 'unconfirmed' ? '提示关联待确认' : '无播放回执';
  const receiptLabel = receipt ? receiptNames[receipt] || '状态待核' : '无同帧回执';
  const frameTime = showingHistory ? selected?.capturedAtLocal
    : liveFrame?.original?.receivedNs ? `原接收 ${liveFrame.original.receivedNs} ns`
      : '未提供原采集时刻';

  return (
    <div className="competition-shell">
      <header className="competition-top">
        <a href="./index.html" className="competition-brand">
          <img src="/引入微光-logo.png" alt="" /><b>引入微光</b><i />佩戴观察
        </a>
        <div className="competition-top-actions">
          <span className="competition-source">{showingHistory
            ? '历史回放'
            : !connected ? '当前系统未连接'
              : current?.mode === 'replay' ? '系统历史回放'
                : current?.mode === 'live' ? '实机观察' : '当前系统待机'}</span>
          <button type="button" aria-pressed={showingHistory}
            onClick={() => setMode('history')}>历史回放</button>
          <button type="button" aria-pressed={!showingHistory}
            onClick={() => setMode('current')}>观察当前系统</button>
          <a href="./index.html">返回运行大屏 ↗</a>
        </div>
      </header>
      <main>
        <div className="competition-intro">
          <div><small>WEARABLE OBSERVATION</small><h1>佩戴观察 / 近椅停步</h1></div>
          <span>{showingHistory ? '11月15日首次佩戴 · 已存记录'
            : current?.mode === 'replay' ? '系统历史回放' : current?.mode === 'live'
              ? '当前系统：实机' : '当前系统：待机'}</span>
        </div>
        <div className="competition-workspace">
          <section className="competition-panel competition-hero">
            <div className="competition-bar"><h2><Camera size={18} />佩戴者第一视角</h2>
              <span>RGB · {showingHistory ? '历史帧' : liveActive ? '当前有效' : '无当前画面'}</span></div>
            <div className="competition-stage">
              {color ? <div className="competition-photo">
                <img src={color} alt="同轮彩色画面" />
                {showingHistory && historyReady && showProjection && selected.overlay &&
                  <img src={selected.overlay} alt="已核彩色投影点" />}
              </div> : <p>{showingHistory
                ? historyError || '正在读取本帧两路图像…'
                : currentError || '等待同帧彩色与深度画面'}</p>}
              <span className="competition-hud">{showingHistory
                ? `实拍存档 #${selected?.seq ?? '—'}`
                : liveFrame ? `${liveActive ? '当前' : '历史'} #${liveFrame.seq}`
                  : '等待输入'}</span>
              {showingHistory && selected?.overlay &&
                <button type="button" className="projection-toggle"
                  aria-pressed={showProjection}
                  onClick={() => setShowProjection((value) => !value)}>
                  投影点 · {showProjection ? '已开启' : '已关闭'}</button>}
            </div>
            <div className="competition-caption">
              <strong>{showingHistory
                ? selected?.state === 'unknown' ? '补充观察' : '前方近表面'
                : liveActive ? '当前观察' : '等待有效观察'}</strong>
              <span>{stateText || '没有当前有效的空间判断文字'}</span>
            </div>
            {showingHistory && <div className="competition-events">
              <small>同一佩戴会话 · 手动回看</small>
              <div>{history?.frames.map((frame) => (
                <button type="button" key={frame.seq}
                  aria-pressed={frame.seq === selectedSeq}
                  onClick={() => setSelectedSeq(frame.seq)}>
                  #{frame.seq} · {historyNames[frame.seq] || frame.state}
                </button>))}</div>
              {historyError && <button type="button" onClick={loadHistory}>重试历史资料</button>}
            </div>}
            {!showingHistory && currentError &&
              <div className="competition-events" role="alert">
                {currentError} · 本页只读，下一次读取会自动重试。
              </div>}
          </section>
          <aside className="competition-side">
            <section className="competition-panel">
              <div className="competition-bar"><h2><Layers3 size={18} />深度与空间依据</h2>
                <span>深度原坐标</span></div>
              <div className="competition-depth-body">
                <div className="competition-depth-image">
                  {depth && <img src={depth} alt="同帧深度可视图" />}
                  {depthBox && <svg viewBox="0 0 640 480" preserveAspectRatio="xMidYMid meet"
                    aria-label="历史深度原像素依据框">
                    <rect x={depthBox[0]} y={depthBox[1]}
                      width={depthBox[2] - depthBox[0]} height={depthBox[3] - depthBox[1]} />
                  </svg>}
                  {depthSpan && <svg viewBox="0 0 640 480" preserveAspectRatio="xMidYMid meet"
                    aria-label="当前深度原像素空隙候选">
                    <line x1={depthSpan[0]} y1={depthSpan[1]}
                      x2={depthSpan[2]} y2={depthSpan[3]} />
                  </svg>}
                  {liveRear && <svg viewBox="0 0 640 480" preserveAspectRatio="xMidYMid meet"
                    aria-label="同帧后方可见表面测量区域">
                    <rect className="rear" x={liveRear.roi[0]} y={liveRear.roi[1]}
                      width={liveRear.roi[2] - liveRear.roi[0]}
                      height={liveRear.roi[3] - liveRear.roi[1]} />
                  </svg>}
                </div>
                <div className="competition-depth-facts">
                  <small>{showingHistory ? '近表面轴向深度'
                    : liveRear ? '后方可见表面轴向深度' : '轴向深度未提供'}</small>
                  <strong>{showingHistory
                    ? selected?.depthM?.toFixed(3) ?? '—'
                    : liveRear?.distanceM != null ? liveRear.distanceM.toFixed(3) : '—'}
                    <span> m</span></strong>
                  <b>{showingHistory
                    ? selected?.state === 'unknown' ? '当前无法判断' : '本帧近表面'
                    : liveActive ? '当前深度观察' : '无当前有效距离'}</b>
                  <small>类别未提供 · 深度框不叠到彩色图</small>
                  <small>{showingHistory ? '0.3–4米 · 橙近 / 蓝远 / 灰缺测'
                    : '深度显示色标：来源未提供'}</small>
                </div>
              </div>
            </section>
            <section className="competition-panel competition-cue">
              <div className="competition-bar"><h2><Volume2 size={18} />提示与播放回执</h2></div>
              <div className="competition-cue-body">
                <div><strong>{phrase || '无已核短句'}</strong>
                  <span>{receiptLabel}</span></div>
                <p>{soundTitle}</p>
                <p>{showingHistory && historicalAudioMatched
                  ? `观测至起播 ${selected?.latencyMs} ms · 起播至终态 ${selected?.playedMs} ms`
                  : relation === 'recent' ? '保留原事件终态，未归给当前画面'
                    : relation === 'unconfirmed' ? '缺源帧或会话/epoch不匹配'
                      : '文字生成与实际播放分开核对'}</p>
              </div>
            </section>
            <section className="competition-panel competition-scene">
              <div className="competition-bar"><h2><Eye size={18} />独立高斯场景</h2>
                <span>11月9日独立采集</span></div>
              <button type="button" onClick={() => setSceneOpen(true)}>
                {history?.scene && <img src={history.scene.image} alt="已存高斯离线渲染" />}
                <span>查看5秒同轨迹对照 ↗</span>
              </button>
            </section>
          </aside>
        </div>
        <footer className="competition-footer">
          <span>连接：{showingHistory ? '历史资料' : connected ? '本机服务已连接' : '未连接'}</span>
          <span>画面时间：{frameTime || '—'}</span>
          <span>状态：{showingHistory ? '历史回看'
            : liveActive ? '当前有效'
              : phaseNames[current?.phase || 'idle'] || '等待输入'}</span>
          <button type="button" aria-expanded={logOpen}
            onClick={() => setLogOpen((value) => !value)}><List size={15} />来源详情</button>
        </footer>
        {logOpen && <section className="competition-log">
          {showingHistory ? <>
            <p>会话：{history?.sourceSession} · 观察序号：{selected?.seq}</p>
            <p>原彩色帧：{selected?.colorFrame} · 原深度帧：{selected?.depthFrame}
              · 原观测：{selected?.sourceNs} ns</p>
            <p>彩色与Z16源文件 SHA-256：{JSON.stringify(
              history?.frames.find((item) => item.seq === selectedSeq)?.sourceSha256 || {})}</p>
          </> : <>
            <p>会话：{current?.session || '未提供'} · epoch：{liveFrame?.sourceEpoch ?? '—'}
              · seq：{liveFrame?.seq ?? '—'}</p>
            <p>盒端状态：{current?.reportedState || '未提供'} · {current?.message}</p>
            <p>最近音频源序号：{audio?.sourceSeq ?? '未提供'}
              · 音频事件序号：{audio?.seq ?? '未提供'}</p>
          </>}
        </section>}
      </main>
      {sceneOpen && <div className="competition-modal" role="dialog" aria-modal="true"
        aria-label="独立场景预览">
        <div><button type="button" onClick={() => setSceneOpen(false)}
          aria-label="关闭场景"><X size={18} />关闭</button>
          <h2>独立场景 · 高斯离线渲染</h2>
          <p>11月9日16:54采集，与11月15日佩戴记录不同步。</p>
          {history?.scene && <video controls playsInline preload="metadata"
            poster={history.scene.image} src={history.scene.video} />}
        </div>
      </div>}
    </div>
  );
}

createRoot(document.getElementById('root')!).render(<CompetitionPage />);
