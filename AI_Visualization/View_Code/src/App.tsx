import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import {
  ArrowRight,
  AudioLines,
  Battery,
  Camera,
  Check,
  ChevronRight,
  CircleHelp,
  Clock3,
  Cpu,
  Download,
  Eye,
  Focus,
  Fullscreen,
  Glasses,
  Headphones,
  HeartHandshake,
  Info,
  Layers,
  MapPin,
  MessageCircle,
  Mic,
  Navigation,
  Radio,
  Route,
  Settings2,
  ShieldCheck,
  Signal,
  Thermometer,
  Video,
  Wifi,
  X,
  AlertTriangle,
  Compass,
} from 'lucide-react';
import { useDashboard } from './useDashboard';
import {
  FRAME_TIMEOUT_MS,
  SOURCE_TIMEOUT_MS,
  type DataOf,
  type Mode,
  type Snapshot,
} from '../shared/protocol';
import { perceptionFresh, sourceClockTrusted } from '../shared/freshness';

const modes = [
  { id: 'navigation', label: '出行导航', icon: Navigation, sub: '理解环境，呈现每一步出行' },
  { id: 'vision', label: '视觉问答', icon: Eye, sub: '让眼前的信息，成为听得懂的回答' },
  { id: 'companion', label: '日常陪伴', icon: MessageCircle, sub: '自然交流，随时倾听' },
  {
    id: 'assistance',
    label: '远程协助',
    icon: HeartHandshake,
    sub: '需要的时候，让另一双眼睛接力',
  },
] as const;

const navNames: Record<DataOf<'navigation'>['status'], string> = {
  locating: '正在定位',
  guiding: '沿路线前进',
  searching: '寻找盲道',
  detouring: '绕障处理中',
  paused: '行进已暂停',
  arrived: '已到建筑附近',
  lost: '偏离路线，等待修正',
};
const assistNames: Record<DataOf<'assistance'>['status'], string> = {
  idle: '尚未发起协助',
  matching: '正在匹配志愿者',
  ringing: '正在呼叫志愿者',
  connected: '协助会话已接通',
  ended: '本次协助已结束',
  failed: '协助连接失败',
};
const taskNames = {
  starting: '正在准备',
  active: '任务进行中',
  paused: '任务暂停',
  completed: '任务完成',
  failed: '任务异常',
};
const roleNames = { glasses: 'AI眼镜', compute: '随身计算盒', app: '手机 App', cloud: '云端服务' };
const modelStates = { loading: '加载中', ready: '已就绪', error: '异常', stopped: '已停止' };
const speechNames = {
  navigation: '导航提示',
  vision: '视觉回答',
  companion: '陪伴对话',
  assistance: '协助通话',
  system: '系统提示',
};
const fmtTime = (value: string | number) =>
  new Date(value).toLocaleTimeString('zh-CN', { hour12: false });
const age = (now: number, at?: string) => (at ? Math.max(0, now - Date.parse(at)) : Infinity);
const ms = (value?: number) => (value === undefined ? '—' : `${Math.round(value)} ms`);
const distance = (value?: number) =>
  value === undefined
    ? '—'
    : value >= 1000
      ? `${(value / 1000).toFixed(1)} km`
      : `${Math.round(value)} m`;

function Badge({
  children,
  tone = 'neutral',
}: {
  children: ReactNode;
  tone?: 'neutral' | 'blue' | 'green' | 'amber' | 'red';
}) {
  return (
    <span className={`badge ${tone}`}>
      <span className="status-dot" />
      {children}
    </span>
  );
}

function PanelTitle({ icon, title, meta }: { icon: ReactNode; title: string; meta?: ReactNode }) {
  return (
    <div className="panel-title">
      <span>
        {icon}
        <h2>{title}</h2>
      </span>
      {meta}
    </div>
  );
}

function Empty({
  icon = <Radio />,
  title,
  description,
  compact = false,
}: {
  icon?: ReactNode;
  title: string;
  description: string;
  compact?: boolean;
}) {
  return (
    <div className={`empty ${compact ? 'compact' : ''}`}>
      <div className="empty-icon">{icon}</div>
      <strong>{title}</strong>
      <p>{description}</p>
    </div>
  );
}

function RouteGeometry({
  nav,
  privateView,
}: {
  nav: NonNullable<Snapshot['navigation']>;
  privateView: boolean;
}) {
  const all = [...nav.route, ...(nav.position ? [nav.position] : [])];
  if (!all.length)
    return (
      <Empty
        compact
        icon={<MapPin />}
        title="等待路线坐标"
        description="导航状态已接收，路线几何尚未上传"
      />
    );
  // 地理坐标按当前纬度投影；LOCAL 坐标约定 x 向右、y 向上，单位米。
  const middleLat = all.reduce((sum, p) => sum + p[1], 0) / all.length;
  const scaleX = nav.crs === 'LOCAL' ? 1 : Math.cos((middleLat * Math.PI) / 180);
  const projected = all.map(([x, y]) => [x * scaleX, y]);
  const minX = Math.min(...projected.map((p) => p[0]));
  const maxX = Math.max(...projected.map((p) => p[0]));
  const minY = Math.min(...projected.map((p) => p[1]));
  const maxY = Math.max(...projected.map((p) => p[1]));
  const factor = Math.min(
    300 / Math.max(maxX - minX, 0.0000001),
    122 / Math.max(maxY - minY, 0.0000001),
  );
  const xy = ([x, y]: number[]) => [
    180 + (x * scaleX - (minX + maxX) / 2) * factor,
    88 - (y - (minY + maxY) / 2) * factor,
  ];
  const points = nav.route.map(xy);
  const position = nav.position ? xy(nav.position) : null;
  const end = points.at(-1);
  return (
    <div className="route-geometry">
      <svg viewBox="0 0 360 176" role="img" aria-label="已接收路线的几何视图，无地图底图">
        <defs>
          <pattern id="route-grid" width="22" height="22" patternUnits="userSpaceOnUse">
            <path d="M 22 0 L 0 0 0 22" fill="none" stroke="#dce4ee" strokeWidth="0.6" />
          </pattern>
        </defs>
        <rect width="360" height="176" fill="url(#route-grid)" />
        {points.length > 1 && (
          <>
            <polyline
              points={points.map((p) => p.join(',')).join(' ')}
              fill="none"
              stroke="#fff"
              strokeWidth="10"
              strokeLinejoin="round"
            />
            <polyline
              points={points.map((p) => p.join(',')).join(' ')}
              fill="none"
              stroke="#3976e5"
              strokeWidth="5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </>
        )}
        {end && (
          <g transform={`translate(${end[0]},${end[1]})`}>
            <circle r="7" fill="#163b76" stroke="white" strokeWidth="3" />
            <text x="11" y="-10" fontSize="11" fill="#163b76">
              终点
            </text>
          </g>
        )}
        {position && (
          <g transform={`translate(${position[0]},${position[1]})`}>
            <circle r="14" fill="#c9dcff" opacity="0.7" />
            <circle r="6" fill="#2874ed" stroke="white" strokeWidth="3" />
          </g>
        )}
      </svg>
      <span className="geometry-note">
        {privateView ? nav.crs : '路线'} · 几何示意 / 无地图底图
      </span>
    </div>
  );
}

function NavigationPanel({ state, now, connected, privateView }: CommonProps) {
  const nav = state.navigation;
  const poseBound = nav?.referenceEpoch === undefined
    || (state.pose?.tracking === 'tracking'
      && state.pose.referenceEpoch === nav.referenceEpoch
      && state.pose.sourceFrameId === nav.sourceFrameId
      && sourceClockTrusted(state, now, connected, state.pose.receivedAt)
      && !!state.pose.validUntil && now < Date.parse(state.pose.validUntil));
  const fresh = connected && nav && poseBound && age(now, nav.at) < SOURCE_TIMEOUT_MS;
  return (
    <section className="panel route-panel">
      <PanelTitle
        icon={<Route size={17} />}
        title="路线与进度"
        meta={<span className="mini-label">导航定位</span>}
      />
      {nav ? (
        <>
          <div className="destination">
            <div className="pin-icon">
              <MapPin size={18} />
            </div>
            <div>
              <span>当前目的地</span>
              <strong>{privateView ? nav.destination : '目的地名称已隐藏'}</strong>
            </div>
            <Badge tone={fresh ? 'blue' : 'amber'}>
              {fresh ? navNames[nav.status] : '定位待更新'}
            </Badge>
          </div>
          <RouteGeometry nav={fresh ? nav : { ...nav, position: undefined }} privateView={privateView} />
          <div className="route-numbers">
            <div>
              <span>剩余距离</span>
              <strong>{distance(nav.remainingMeters)}</strong>
            </div>
            <div>
              <span>定位精度</span>
              <strong>
                {nav.accuracyMeters === undefined ? '—' : `± ${distance(nav.accuracyMeters)}`}
              </strong>
            </div>
            <div>
              <span>数据时间</span>
              <strong>{fmtTime(nav.at)}</strong>
            </div>
          </div>
          <div className="stage-label">
            <Compass size={15} />
            <span>{fresh ? nav.stage : '以下为最近接收的路线状态，暂不代表当前位置'}</span>
          </div>
          {nav.steps.length > 0 && (
            <ol className="route-steps">
              {nav.steps.map((step, i) => (
                <li key={i} className={step.status}>
                  <span>{step.status === 'done' ? <Check size={10} /> : i + 1}</span>
                  {step.label}
                </li>
              ))}
            </ol>
          )}
        </>
      ) : (
        <div className="route-waiting">
          <Empty
            compact
            icon={<Route />}
            title="等待导航任务"
            description="设备接入后显示目的地、当前位置和路线进度"
          />
          <div className="route-placeholder">
            <span>
              目的地 <b>未接收</b>
            </span>
            <span>
              定位 <b>未接收</b>
            </span>
            <span>
              路线 <b>未接收</b>
            </span>
          </div>
        </div>
      )}
      <div className="panel-foot">
        <Info size={13} />
        {nav ? '路线由设备或 App 提供，大屏不生成行进指令' : '支持设备独立导航 / App 移交导航'}
      </div>
    </section>
  );
}

type CommonProps = { state: Snapshot; now: number; connected: boolean; privateView: boolean };

function InsightPanel({ state, now, connected }: CommonProps) {
  const result = state.perception;
  const matched = result && result.frameId === state.frame?.frameId;
  const fresh = perceptionFresh(state, now, connected) && matched;
  const titles = { info: '环境信息', caution: '需要注意', stop: '停止提示', uncertain: '观察不足' };
  return (
    <section className="panel insight-panel">
      <PanelTitle
        icon={<Focus size={17} />}
        title="当前判断"
        meta={
          result ? (
            <Badge
              tone={
                fresh
                  ? result.severity === 'stop'
                    ? 'red'
                    : result.severity === 'caution'
                      ? 'amber'
                      : 'blue'
                  : 'amber'
              }
            >
              {fresh ? titles[result.severity] : '结果待更新'}
            </Badge>
          ) : (
            <span className="mini-label">基于视觉证据</span>
          )
        }
      />
      {result ? (
        <div className={`insight-content ${!fresh ? 'is-stale' : ''}`}>
          <strong className="insight-summary">{result.summary}</strong>
          <ul className="evidence">
            {result.evidence.map((item, i) => (
              <li key={i}>
                <span />
                {item}
              </li>
            ))}
          </ul>
          <div className={`next-action ${!fresh ? 'muted' : ''}`}>
            <ArrowRight size={18} />
            <div>
              <span>{fresh ? '设备建议的下一步' : '当前不展示旧行进建议'}</span>
              <strong>
                {fresh ? result.nextAction || '暂无行动建议' : '等待新画面及对应判断'}
              </strong>
            </div>
          </div>
        </div>
      ) : (
        <div className="insight-content">
          <p className="waiting-copy">
            收到真实画面及识别结果后，显示设备看到了什么、判断依据和下一步提示。
          </p>
          <div className="insight-keys">
            <span>
              <Layers size={16} />
              盲道与地面
            </span>
            <span>
              <AlertTriangle size={16} />
              障碍与台阶
            </span>
            <span>
              <Compass size={16} />
              方向与修正
            </span>
          </div>
          <div className="next-action muted">
            <Clock3 size={18} />
            <div>
              <span>下一步提示</span>
              <strong>等待设备判断</strong>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

export function SystemEvidencePanel({ state, now, connected }: CommonProps) {
  const spatial = state.spatial;
  const body = state.bodyProfile;
  const pose = state.pose;
  const poseCurrent = pose && sourceClockTrusted(state, now, connected, pose.receivedAt)
    && pose.tracking === 'tracking' && pose.validUntil
    && now < Date.parse(pose.validUntil);
  const spatialCurrent = spatial && sourceClockTrusted(state, now, connected, spatial.receivedAt)
    && spatial?.evidenceMode === (state.session?.mode === 'live' ? 'live'
      : state.session?.mode === 'replay' ? 'recorded' : 'synthetic')
    && spatial.validUntil && now < Date.parse(spatial.validUntil)
    && (spatial.referenceEpoch === undefined || poseCurrent
      && spatial.referenceEpoch === pose?.referenceEpoch)
    && (!spatial.developmentDecision || poseCurrent
      && spatial.developmentDecision.poseSourceFrameId === pose?.sourceFrameId
      && spatial.developmentDecision.sessionId === pose?.sourceSessionId);
  const decision = spatialCurrent ? spatial?.developmentDecision : undefined;
  const path = decision?.candidatePathXZ;
  const scope = decision?.scope;
  const direction = decision?.action === 'detour_left' ? '镜头左侧候选'
    : decision?.action === 'detour_right' ? '镜头右侧候选'
      : decision?.action === 'advance' ? '直行候选' : '';
  const guidanceNames = {
    generated: '已生成文字', queued: '已排队', started: '播放已开始',
    completed: '该段播放完成', cancel_requested: '已请求取消',
    cancelled: '播放器确认取消', cancel_unknown: '取消结果未确认',
    failed: '播放失败', dropped_stale: '过期未播放',
  };
  const fmt = (value?: number | null) => value === null || value === undefined ? '未提供' : String(value);
  return (
    <section className="panel">
      <PanelTitle icon={<Layers size={17} />} title="运行依据与来源" />
      <div style={{ display: 'grid', gap: 12, padding: 16 }}>
        <div>
          <strong>空间 · {spatial ? (spatialCurrent ? spatial.verdict : '本模式无有效空间结论') : '未接入'}</strong>
          <p>{spatialCurrent ? spatial?.reason
            : spatial?.verdict === '未知' || spatial?.verdict === '暂停'
              ? `上游最近报告：${spatial.reason}。当前无候选方向和路径。`
              : spatial ? '最近记录已失效；旧方向和路径已撤下。'
                : '等待主控空间结果。'}</p>
          <p>已观测空隙下界 {fmt(spatial?.observedWidthM)} 米；
            双侧表面间距 {fmt(spatial?.edgeDistanceM)} 米；
            人体要求宽度 {fmt(spatial?.requiredWidthM)} 米</p>
          <p>范围 {spatial?.nearM !== null && spatial?.nearM !== undefined
            && spatial?.farM !== null && spatial?.farM !== undefined
            ? `${spatial.nearM}–${spatial.farM} 米` : '未提供'}；
            人体来源 {spatial?.bodySource || '未提供'}</p>
          <small>来源：{spatial?.sourceRef || '未提供'}；
            帧 {spatial?.sourceFrameId || '未提供'}；
            {spatial?.evidenceMode === 'synthetic' ? '开发测试' :
              spatial?.evidenceMode === 'recorded' ? '记录回看' : '实时输入待核'}</small>
          {path && scope && (
            <div>
              <strong>{direction} · {spatial?.evidenceMode === 'recorded'
                ? '记录中的候选，不可行动'
                : '开发测试，非行动许可'}</strong>
              <p>任务地面路径 {path.length} 点，长 {decision.pathLengthM} 米；
                x 正向镜头左，z 正向前，单位米。</p>
              <p>地图范围 x {scope.xMinM}～{scope.xMaxM} 米，
                z {scope.zMinM}～{scope.zMaxM} 米；网格 {scope.cellM} 米。
                地图来源：{scope.source}；格尺度来源：{scope.cellSource}</p>
              <p>前方 ↑；镜头左 ←。起点为圆点，终点为方点。</p>
              <svg viewBox={`0 0 ${scope.xMaxM - scope.xMinM + 0.2} ${scope.zMaxM - scope.zMinM + 0.2}`}
                preserveAspectRatio="xMidYMid meet" role="img"
                aria-label={`${direction}的上游候选路径，前方在上`}
                style={{ width: '100%', maxWidth: 420, background: '#1c2926' }}>
                <polyline fill="none" stroke="#f6cf86" strokeWidth="0.025"
                  points={path.map(([x, z]) =>
                    `${scope.xMaxM - x + 0.1},${scope.zMaxM - z + 0.1}`
                  ).join(' ')} />
                <circle cx={scope.xMaxM - path[0][0] + 0.1}
                  cy={scope.zMaxM - path[0][1] + 0.1} r="0.045" fill="#6bd4b4" />
                <rect x={scope.xMaxM - path[path.length - 1][0] + 0.055}
                  y={scope.zMaxM - path[path.length - 1][1] + 0.055}
                  width="0.09" height="0.09" fill="#f6cf86" />
              </svg>
              <small>上游决策来源：{decision.taskSource}；人体 {decision.bodySource}；
                地面 {decision.groundSource}；原 session {decision.sessionId}；
                epoch {decision.referenceEpoch}。</small>
            </div>
          )}
          {spatial?.sourceHash && <details><summary>来源 SHA-256</summary>{spatial.sourceHash}</details>}
        </div>
        <div>
          <strong>人体档案 · {body?.status === 'ready_for_spatial_review'
            && body.validUntil && now < Date.parse(body.validUntil)
            ? '静态占用资料可供复核' : '待复核/历史尺寸'}</strong>
          <p>左右占用 {fmt(body?.widthCm)} 厘米；前后占用 {fmt(body?.depthCm)} 厘米；
            行动余量 {fmt(body?.safetyMarginCm)} 厘米</p>
          <small>来源：{body?.sourceRef || '未提供'}；
            有效至 {body?.validUntil || '未提供'}；
            记录 {body?.recordIds.join('、') || '未提供'}；
            {body?.reasons.join('；') || '本次条件与动态占用仍需单独核对'}</small>
        </div>
        <div>
          <strong>位置 · {poseCurrent
            ? state.session?.mode === 'live' ? '现场定位有效'
              : state.session?.mode === 'replay' ? '回放此刻定位有效'
                : '开发测试定位有效'
            : '本模式无有效定位'}</strong>
          <p>追踪 {pose?.tracking || '未提供'}；参考系 epoch {fmt(pose?.referenceEpoch)}；
            原因 {pose?.reason || '未提供'}</p>
          <p>路线阶段 {state.navigation
            ? poseCurrent ? state.navigation.stage : `最近记录（当前无效）：${state.navigation.stage}`
            : '未接入'}；
            回接状态 {poseCurrent && state.navigation?.status === 'detouring'
              ? '绕行中，回接未确认'
              : poseCurrent && state.navigation?.status === 'guiding'
                ? '按路线推进，回接依据待核' : '未提供'}</p>
          <small>来源：{pose?.sourceRef || '未提供'}；帧 {pose?.sourceFrameId || '未提供'}；
            位姿平移 {poseCurrent && pose?.transform
              ? [pose.transform[0][3], pose.transform[1][3], pose.transform[2][3]]
                .map((value) => value.toFixed(2)).join(', ') + ' 米'
              : '未提供'}；坐标 {pose?.coordinateFrame || '未提供'}</small>
          <details><summary>位姿原采集时间与来源</summary>
            {pose?.captureTimestampMs ?? '未提供'} 毫秒 · {pose?.captureClock || '时间域未提供'} ·
            run {pose?.sourceRunId || '未提供'} · session {pose?.sourceSessionId || '未提供'} ·
            stream {pose?.sourceStreamId || '未提供'}
          </details>
        </div>
        <div>
          <strong>提示与输出 · {state.guidance
            ? `${state.session?.mode === 'live' ? '现场' :
              state.session?.mode === 'replay' ? '记录回放' : '开发测试'} / ${guidanceNames[state.guidance.state]}`
            : '未接入'}</strong>
          <p>{state.guidance?.text || '文字未提供'}</p>
          <p>{state.guidanceHistory.slice(-5).map((event) =>
            `${guidanceNames[event.state]}（${event.eventId}
            ${event.segmentIndex === undefined ? '' : '/段' + event.segmentIndex}；
            ${event.evidenceMode || '来源未提供'}）`).join(' → ')
            || '生成、排队、播放与取消回执待接入'}</p>
          <small>取消请求只表示已发出；必须收到播放器确认取消，才显示实际取消。</small>
        </div>
      </div>
    </section>
  );
}

function CameraPanel({
  state,
  now,
  connected,
  mode,
  showOverlay,
  setShowOverlay,
  privateView,
}: CommonProps & {
  mode: Mode;
  showOverlay: boolean;
  setShowOverlay: (value: boolean) => void;
}) {
  const frame = state.frame;
  const [failedFrame, setFailedFrame] = useState('');
  const [loadedFrame, setLoadedFrame] = useState('');
  const fresh = connected && frame && age(now, frame.at) < FRAME_TIMEOUT_MS;
  const consent = mode !== 'assistance' || state.assistance?.videoSharing === true;
  const visible = frame && consent;
  const matched = frame && state.perception?.frameId === frame.frameId;
  const overlayReady = perceptionFresh(state, now, connected)
    && matched && loadedFrame === frame?.frameId;
  const title =
    mode === 'vision' ? '眼前画面' : mode === 'assistance' ? '用户共享画面' : '眼镜第一视角';
  const frameAge = frame ? `${(age(now, frame.at) / 1000).toFixed(1)} s` : '—';
  const colors = {
    path: '#1fc7b2',
    obstacle: '#ffa633',
    stairs: '#ff8b61',
    target: '#67a5ff',
    text: '#b0a3ff',
    unknown: '#c8d1de',
  };
  return (
    <section className="panel camera-panel">
      <PanelTitle
        icon={<Camera size={18} />}
        title={title}
        meta={
          <div className="camera-tools">
            <Badge tone={fresh && visible && loadedFrame === frame?.frameId ? 'green' : 'neutral'}>
              {!visible
                ? '待接入画面'
                : failedFrame === frame.frameId
                  ? '画面读取失败'
                  : !fresh
                    ? '画面已过期'
                    : loadedFrame !== frame.frameId
                      ? '画面载入中'
                      : state.session?.mode === 'live'
                        ? '实时接收'
                        : '非实时演示'}
            </Badge>
            <button
              className={`icon-button ${showOverlay ? 'selected' : ''}`}
              onClick={() => setShowOverlay(!showOverlay)}
              title={showOverlay ? '关闭识别标注' : '显示识别标注'}
              aria-label="识别标注"
              aria-pressed={showOverlay}
            >
              <Layers size={17} />
            </button>
          </div>
        }
      />
      <div className={`media-stage ${visible ? 'has-frame' : ''}`}>
        {visible ? (
          <>
            <img
              className="camera-image"
              src={frame.url}
              alt="设备上传的第一视角画面"
              onLoad={() => setLoadedFrame(frame.frameId)}
              onError={() => setFailedFrame(frame.frameId)}
            />
            {showOverlay && overlayReady && failedFrame !== frame.frameId && (
              <svg
                className="vision-overlay"
                viewBox={`0 0 ${frame.width} ${frame.height}`}
                preserveAspectRatio="xMidYMid meet"
                aria-label="当前画面识别标注"
              >
                {state.perception?.objects.map((object) => {
                  const color = colors[object.kind];
                  const [x, y, w, h] = object.box || [
                    object.polygon?.[0]?.[0] || 0,
                    object.polygon?.[0]?.[1] || 0,
                    0,
                    0,
                  ];
                  const fontSize = Math.max(frame.width / 65, 12);
                  return (
                    <g key={object.id}>
                  {object.contoursPixels?.map((ring, index) => (
                    <polygon
                      key={index}
                      points={ring.map(([px, py]) => `${px},${py}`).join(' ')}
                      fill="none"
                      stroke={color}
                      strokeWidth={frame.width / 500}
                    />
                  ))}
                  {!object.contoursPixels?.length && object.polygon && (
                        <polygon
                          points={object.polygon
                            .map(([px, py]) => `${px * frame.width},${py * frame.height}`)
                            .join(' ')}
                          fill={color}
                          fillOpacity="0.18"
                          stroke={color}
                          strokeWidth={frame.width / 500}
                        />
                      )}
                      {object.box && (
                        <rect
                          x={x * frame.width}
                          y={y * frame.height}
                          width={w * frame.width}
                          height={h * frame.height}
                          stroke={color}
                          strokeWidth={frame.width / 500}
                          fill="none"
                          rx="3"
                        />
                      )}
                      <text
                        x={x * frame.width + 5}
                        y={Math.max(fontSize + 5, y * frame.height - 7)}
                        fill={color}
                        fontSize={fontSize}
                        fontWeight="600"
                        paintOrder="stroke"
                        stroke="#15202a"
                        strokeWidth="3"
                      >
                        {object.label} · #{object.id}
                        {object.distanceMeters === undefined
                          ? ''
                          : ` · ${object.distanceMeters.toFixed(1)}m`}
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}
            {(!fresh || failedFrame === frame.frameId) && (
              <div className="stale-banner">
                <AlertTriangle size={17} />
                {failedFrame === frame.frameId
                  ? '画面未成功显示，请检查图片内容或传输'
                  : '画面已过期 · 识别标注已停用'}
                <span>请以设备当前语音为准</span>
              </div>
            )}
            {fresh && loadedFrame === frame.frameId && !matched && (
              <div className="frame-label">当前帧尚无对应识别结果</div>
            )}
          </>
        ) : (
          <div className="camera-empty">
            <div className="lens-orbit">
              <div className="lens-inner">
                <Camera size={38} strokeWidth={1.3} />
              </div>
              <span className="orbit-point" />
            </div>
            <h3>
              {mode === 'assistance' && frame && !consent ? '画面共享尚未开启' : '等待眼镜画面接入'}
            </h3>
            <p>
              {mode === 'assistance'
                ? '用户授权共享后，显示远程协助中的实际画面'
                : '连接眼镜采集端后，这里将呈现真实视野与识别标注'}
            </p>
            <div className="capture-chain">
              <span>
                <Glasses size={17} />
                眼镜采集
              </span>
              <ChevronRight size={14} />
              <span>
                <Cpu size={17} />
                计算与识别
              </span>
              <ChevronRight size={14} />
              <span>
                <Eye size={17} />
                运行可视化
              </span>
            </div>
            <div className="honest-label">
              <ShieldCheck size={13} />
              当前未加载演示视频或模拟结果
            </div>
          </div>
        )}
      </div>
      <div className="camera-footer">
        <div className="legend">
          <span>
            <i className="path-color" />
            盲道
          </span>
          <span>
            <i className="obstacle-color" />
            障碍
          </span>
          <span>
            <i className="stair-color" />
            台阶
          </span>
          <span>
            <i className="target-color" />
            目标
          </span>
        </div>
        <div className="frame-info">
          <span>画面年龄 {frameAge}</span>
          <span>{frame ? `${frame.width} × ${frame.height}` : '分辨率 —'}</span>
          {privateView && frame && <span title={frame.frameId}>帧 {frame.frameId.slice(-10)}</span>}
        </div>
      </div>
    </section>
  );
}

function DialoguePanel({
  state,
  privateView,
  companion = false,
}: CommonProps & { companion?: boolean }) {
  const items = state.dialogue.filter((item) => item.speaker !== 'volunteer');
  const bottom = useRef<HTMLDivElement>(null);
  useEffect(() => {
    bottom.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }, [items.at(-1)?.text]);
  return (
    <section className={`panel dialogue-panel ${companion ? 'companion-dialogue' : ''}`}>
      <PanelTitle
        icon={<MessageCircle size={17} />}
        title={companion ? '对话记录' : '正在讨论'}
        meta={<span className="mini-label">{privateView ? '已授权内容' : '公开展示模式'}</span>}
      />
      <div className="messages">
        {items.length ? (
          items.map((item) => (
            <div className={`message ${item.speaker}`} key={item.messageId}>
              <div className="message-label">
                {item.speaker === 'user' ? <Mic size={13} /> : <AudioLines size={13} />}
                <span>{item.speaker === 'user' ? '用户' : '微光助手'}</span>
                <time>{fmtTime(item.at)}</time>
              </div>
              <p>
                {companion && !privateView ? '陪伴对话已在公开展示模式下隐藏' : item.text}
                {item.status === 'partial' && (
                  <span className="typing-dot" aria-label="内容继续接收中" />
                )}
              </p>
              {item.frameId && (
                <span className="message-reference">
                  关联画面 {item.frameId === state.frame?.frameId ? '· 当前帧' : '· 历史帧'}
                </span>
              )}
            </div>
          ))
        ) : (
          <Empty
            compact
            icon={<MessageCircle />}
            title="等待对话开始"
            description={
              companion
                ? '支持唤醒词或设备按钮发起，聊天结束后由设备进入待机'
                : '用户说“看看这个”后，展示问题与视觉回答'
            }
          />
        )}
        <div ref={bottom} />
      </div>
      <div className="panel-foot">
        <Info size={13} />
        文字回答不代表已播报，播放状态以设备回执为准
      </div>
    </section>
  );
}

function VisionDetails({ state, now, connected }: CommonProps) {
  const targets =
    state.perception?.objects.filter((item) => ['text', 'target'].includes(item.kind)) || [];
  const current = perceptionFresh(state, now, connected);
  return (
    <section className="panel vision-details">
      <PanelTitle
        icon={<Focus size={17} />}
        title="视觉依据"
        meta={<span className="mini-label">目标 / 文字</span>}
      />
      {targets.length ? (
        <ul className="target-list">
          {targets.map((item) => (
            <li key={item.id}>
              <Focus size={16} />
              <div>
                <strong>{item.label}</strong>
                <span>{current ? '关联当前画面' : '历史识别结果，等待更新'}</span>
              </div>
            </li>
          ))}
        </ul>
      ) : (
        <Empty
          compact
          icon={<Focus />}
          title="尚未接收视觉依据"
          description="物品、包装文字和日期等结果由识别端提供"
        />
      )}
    </section>
  );
}

function AssistancePanel({ state, now, connected, privateView }: CommonProps) {
  const assist = state.assistance;
  const fresh = connected && assist && age(now, assist.at) < SOURCE_TIMEOUT_MS;
  const phases = ['发起请求', '匹配志愿者', '建立通话', '结束共享'];
  const active =
    !assist || assist.status === 'idle'
      ? -1
      : ['matching', 'ringing'].includes(assist.status)
        ? 1
        : assist.status === 'connected'
          ? 2
          : assist.status === 'ended'
            ? 3
            : -1;
  return (
    <section className="panel assistance-panel">
      <PanelTitle
        icon={<Headphones size={17} />}
        title="远程协助会话"
        meta={
          <Badge tone={fresh && assist?.status === 'connected' ? 'green' : 'neutral'}>
            {assist ? (fresh ? assistNames[assist.status] : '会话状态待更新') : '未发起'}
          </Badge>
        }
      />
      <div className="volunteer-avatar">
        <HeartHandshake size={35} strokeWidth={1.4} />
      </div>
      <h3>
        {assist?.volunteerAlias
          ? privateView
            ? assist.volunteerAlias
            : '远程志愿者'
          : '等待远程志愿者'}
      </h3>
      <p className="assistance-desc">
        {assist?.detail || '协助接通后，志愿者查看用户授权的画面，双方进行语音交流。'}
      </p>
      <div className="channel-status">
        <span>
          <Video size={16} />
          画面共享
          <b>
            {fresh && assist?.videoSharing ? '已开启' : assist?.videoSharing ? '待确认' : '未开启'}
          </b>
        </span>
        <span>
          <Mic size={16} />
          双向语音
          <b>
            {fresh && assist?.audioConnected
              ? '已连接'
              : assist?.audioConnected
                ? '待确认'
                : '未连接'}
          </b>
        </span>
      </div>
      <ol className="assist-steps">
        {phases.map((phase, i) => (
          <li key={phase} className={fresh && i <= active ? 'active' : ''}>
            <span>{i < active ? <Check size={11} /> : i + 1}</span>
            {phase}
          </li>
        ))}
      </ol>
      <div className="panel-foot">
        <ShieldCheck size={13} />
        接听端：{assist?.endpoint ? roleNames[assist.endpoint] : '眼镜 / App，由实际会话确定'}
      </div>
    </section>
  );
}

function HelpPanel({ state }: CommonProps) {
  const statusNames = {
    idle: '未发起',
    requested: '已请求',
    connecting: '连接中',
    acknowledged: '已收到回执',
    failed: '未完成',
    ended: '已结束',
  };
  return (
    <section className="panel help-panel">
      <PanelTitle
        icon={<ShieldCheck size={17} />}
        title="求助与上报"
        meta={<span className="mini-label">状态同步</span>}
      />
      {state.help.length ? (
        state.help.map((item) => (
          <div className="help-entry" key={item.kind}>
            <strong>{item.title}</strong>
            <Badge tone={item.status === 'failed' ? 'red' : 'neutral'}>
              {statusNames[item.status]}
            </Badge>
            <p>{item.detail}</p>
            <time>最近更新 {fmtTime(item.at)}</time>
          </div>
        ))
      ) : (
        <div className="help-empty">
          <span>
            <ShieldCheck size={17} />
            SOS 紧急求助 <b>无当前事件</b>
          </span>
          <span>
            <Headphones size={17} />
            紧急联系人 <b>无当前事件</b>
          </span>
          <span>
            <MapPin size={17} />
            障碍物上报 <b>无当前事件</b>
          </span>
        </div>
      )}
      <div className="panel-foot">
        <Info size={13} />
        大屏仅呈现回执，不触发报警或对外呼叫
      </div>
    </section>
  );
}

function SpeechBar({ state, privateView, connected, now }: CommonProps) {
  const last = state.speech.at(-1);
  const playback = last?.playback;
  const states = {
    started: '设备已回执：播放开始',
    completed: '设备已回执：播放完成',
    interrupted: '设备已回执：播放中断',
    failed: '设备已回执：播放失败',
  };
  const playingFresh =
    playback?.state === 'started' && connected && age(now, playback.at) < SOURCE_TIMEOUT_MS;
  const title = last ? speechNames[last.purpose] : '语音播报';
  return (
    <section className="speech-bar" aria-label="实际语音播放状态">
      <div className={`speech-icon ${playingFresh ? 'speaking' : ''}`}>
        <AudioLines size={27} />
      </div>
      <div className="speech-main">
        <div className="speech-heading">
          <strong>{title}</strong>
          <span>
            {last
              ? playback
                ? playback.state === 'started' && !playingFresh
                  ? '已收到播放开始回执，当前状态待更新'
                  : states[playback.state]
                : '语音已生成 · 等待播放回执'
              : '尚未收到设备播放回执'}
          </span>
        </div>
        <p>
          {last
            ? !privateView && last.purpose === 'companion'
              ? '陪伴对话内容已隐藏'
              : last.text
            : '设备实际说出的每一句提示，将在这里同步呈现。'}
        </p>
      </div>
      <div className="speech-meta">
        <span>{playback ? roleNames[playback.output] : '播放端待确认'}</span>
        <strong>{last ? fmtTime(playback?.at || last.at) : '— — : — —'}</strong>
      </div>
    </section>
  );
}

function CompanionView(props: CommonProps) {
  const last = props.state.dialogue.at(-1);
  return (
    <div className="companion-layout">
      <section className="panel companion-stage">
        <div className="companion-orbit">
          <img src="/引入微光-logo.png" alt="引入微光" />
        </div>
        <span className="eyebrow">MICRO LIGHT COMPANION</span>
        <h2>微光，陪你聊一会儿</h2>
        <p>
          {props.state.task?.mode === 'companion'
            ? taskNames[props.state.task.status]
            : '等待设备发起陪伴对话'}
        </p>
        <div className="companion-capabilities">
          <span>
            <MessageCircle size={18} />
            日常交流
          </span>
          <span>
            <CircleHelp size={18} />
            答疑解惑
          </span>
          <span>
            <Headphones size={18} />
            倾听陪伴
          </span>
        </div>
        <div className="companion-status">
          <Mic size={17} />
          {last ? `最近对话更新于 ${fmtTime(last.at)}` : '本页仅显示设备状态，不采集浏览器麦克风'}
        </div>
      </section>
      <DialoguePanel {...props} companion />
    </div>
  );
}

function DeviceStrip({ state, now, connected }: CommonProps) {
  const roles = ['glasses', 'compute', 'app'] as const;
  return (
    <div className="device-strip">
      <div className="device-list">
        {roles.map((role) => {
          const sources = Object.values(state.sources)
            .filter((source) => source.role === role)
            .sort((a, b) => Date.parse(b.at) - Date.parse(a.at));
          const source = sources[0];
          const fresh = connected && source && age(now, source.at) < SOURCE_TIMEOUT_MS;
          const Icon = role === 'glasses' ? Glasses : role === 'compute' ? Cpu : Wifi;
          return (
            <span className="device-item" key={role}>
              <Icon size={15} />
              <b>{roleNames[role]}</b>
              <i className={fresh && source.status === 'ready' ? 'online' : ''} />
              {fresh
                ? source.status === 'ready'
                  ? '在线'
                  : source.status === 'starting'
                    ? '启动中'
                    : '状态异常'
                : source
                  ? '心跳已过期'
                  : '未接入'}
              {fresh && source.battery !== undefined && (
                <small>
                  <Battery size={13} />
                  {Math.round(source.battery)}%
                </small>
              )}
            </span>
          );
        })}
      </div>
      <span className="executor">
        <ShieldCheck size={14} />
        大屏只读 · {state.task ? `执行端：${state.task.executor}` : '任务执行端待确认'}
      </span>
    </div>
  );
}

function Diagnostics({ state, now, connected, onClose }: CommonProps & { onClose: () => void }) {
  const [copied, setCopied] = useState(false);
  const panelRef = useRef<HTMLElement>(null);
  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    panelRef.current?.focus();
    const handler = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
      if (event.key === 'Tab') {
        const buttons = panelRef.current?.querySelectorAll<HTMLElement>(
          'button, a, input, [tabindex="0"]',
        );
        if (!buttons?.length) return;
        const first = buttons[0];
        const last = buttons[buttons.length - 1];
        if (
          event.shiftKey &&
          (document.activeElement === first || document.activeElement === panelRef.current)
        ) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }
    };
    document.addEventListener('keydown', handler);
    return () => {
      document.removeEventListener('keydown', handler);
      previous?.focus();
    };
  }, [onClose]);
  const exportReport = () => {
    // 诊断导出只保留性能与连接元数据，不导出画面、对话、位置或接入令牌。
    const report = {
      exportedAt: new Date().toISOString(),
      protocolVersion: state.protocolVersion,
      revision: state.revision,
      serviceConnected: connected,
      sessionMode: state.session?.mode ?? null,
      sources: Object.values(state.sources).map(
        ({ role, status, battery, temperatureC, network, at }) => ({
          role,
          status,
          battery,
          temperatureC,
          network,
          at,
        }),
      ),
      counters: state.counters,
      metrics: state.metrics
        ? {
            models: state.metrics.models,
            captureFps: state.metrics.captureFps,
            inferenceFps: state.metrics.inferenceFps,
            firstAudioMs: state.metrics.firstAudioMs,
            perceptionMs: state.metrics.perceptionMs,
            uptimeSeconds: state.metrics.uptimeSeconds,
          }
        : null,
      frame: state.frame
        ? { width: state.frame.width, height: state.frame.height, at: state.frame.at }
        : null,
    };
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }),
    );
    const link = document.createElement('a');
    link.href = url;
    link.download = `微光-运行诊断-${Date.now()}.json`;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    setCopied(true);
  };
  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="diagnostics"
        role="dialog"
        aria-modal="true"
        aria-labelledby="debug-title"
        tabIndex={-1}
        ref={panelRef}
        onClick={(event) => event.stopPropagation()}
      >
        <div className="drawer-header">
          <div>
            <span className="eyebrow">OBSERVABILITY</span>
            <h2 id="debug-title">运行与接入</h2>
          </div>
          <button className="icon-button" aria-label="关闭调试面板" onClick={onClose}>
            <X size={21} />
          </button>
        </div>
        <div className="drawer-content">
          <div className="debug-banner">
            <Signal size={20} />
            <div>
              <strong>{connected ? '大屏服务已连接' : '大屏服务未连接'}</strong>
              <p>服务连接不代表眼镜在线，设备状态以心跳为准。</p>
            </div>
          </div>
          <section>
            <h3>设备与温升</h3>
            {Object.entries(state.sources).length ? (
              Object.entries(state.sources).map(([id, source]) => (
                <div className="debug-source" key={id}>
                  <div>
                    <strong>{source.name}</strong>
                    <Badge
                      tone={connected && age(now, source.at) < SOURCE_TIMEOUT_MS ? 'blue' : 'amber'}
                    >
                      {connected && age(now, source.at) < SOURCE_TIMEOUT_MS
                        ? source.status === 'ready'
                          ? '已就绪'
                          : source.status === 'starting'
                            ? '启动中'
                            : '异常'
                        : '已过期'}
                    </Badge>
                  </div>
                  <p>
                    {roleNames[source.role]} · {source.network || '网络未上报'}
                  </p>
                  <div className="source-metrics">
                    <span>
                      <Battery size={15} />
                      {source.battery === undefined ? '—' : `${source.battery}%`}
                    </span>
                    <span>
                      <Thermometer size={15} />
                      {source.temperatureC === undefined ? '—' : `${source.temperatureC}°C`}
                    </span>
                    <span>心跳 {(age(now, source.at) / 1000).toFixed(1)}s 前</span>
                  </div>
                  {source.detail && <p>{source.detail}</p>}
                </div>
              ))
            ) : (
              <p className="muted-copy">暂无设备心跳。接入后显示眼镜、计算盒与 App 的独立状态。</p>
            )}
          </section>
          <section>
            <h3>
              处理速度 <span>设备上报值</span>
            </h3>
            <div className="metric-grid">
              <div>
                <span>视觉处理耗时</span>
                <strong>{ms(state.metrics?.perceptionMs)}</strong>
              </div>
              <div>
                <span>语音首包耗时</span>
                <strong>{ms(state.metrics?.firstAudioMs)}</strong>
              </div>
              <div>
                <span>采集帧率</span>
                <strong>
                  {state.metrics?.captureFps === undefined
                    ? '—'
                    : `${state.metrics.captureFps} fps`}
                </strong>
              </div>
              <div>
                <span>推理帧率</span>
                <strong>
                  {state.metrics?.inferenceFps === undefined
                    ? '—'
                    : `${state.metrics.inferenceFps} fps`}
                </strong>
              </div>
            </div>
            {state.metrics && (
              <p className="metric-time">
                指标采集于 {fmtTime(state.metrics.at)} ·{' '}
                {age(now, state.metrics.at) > SOURCE_TIMEOUT_MS || !connected
                  ? '已过期'
                  : '近期上报'}
              </p>
            )}
          </section>
          <section>
            <h3>模型与运行位置</h3>
            {state.metrics?.models.length ? (
              state.metrics.models.map((model, i) => (
                <div className="model-item" key={i}>
                  <div>
                    <strong>{model.name}</strong>
                    <Badge tone={model.status === 'ready' ? 'blue' : 'neutral'}>
                      {connected && age(now, state.metrics?.at) < SOURCE_TIMEOUT_MS
                        ? modelStates[model.status]
                        : '状态已过期'}
                    </Badge>
                  </div>
                  <p>
                    {model.purpose} · {roleNames[model.location]}
                  </p>
                  <span>
                    {model.provider} / {model.version || '版本未上报'} · {ms(model.latencyMs)}
                  </span>
                </div>
              ))
            ) : (
              <p className="muted-copy">未收到模型信息。不预设已部署模型或虚构推理速度。</p>
            )}
          </section>
          <section>
            <h3>真实数据接入</h3>
            <div className="endpoint-list">
              <code>POST /api/session</code>
              <span>建立新会话</span>
              <code>POST /api/events</code>
              <span>任务、状态和结果</span>
              <code>POST /api/frames</code>
              <span>授权的 JPEG / PNG 画面</span>
              <code>GET /api/stream</code>
              <span>只读 SSE 快照</span>
            </div>
            <p className="muted-copy">
              采集端使用 Bearer 令牌。令牌仅保存在服务器本地，浏览器不持有。协议与 Python
              接入器见项目文件夹。
            </p>
            <div className="counter-row">
              <span>
                事件 <b>{state.counters.accepted}</b>
              </span>
              <span>
                画面 <b>{state.counters.frames}</b>
              </span>
              <span>
                拒绝 <b>{state.counters.rejected}</b>
              </span>
            </div>
          </section>
          <section>
            <h3>最近事件</h3>
            {state.activity.length ? (
              <ul className="activity-list">
                {[...state.activity]
                  .reverse()
                  .slice(0, 12)
                  .map((item) => (
                    <li key={item.id}>
                      <time>{fmtTime(item.at)}</time>
                      <span>{item.label}</span>
                    </li>
                  ))}
              </ul>
            ) : (
              <p className="muted-copy">等待第一条真实事件。</p>
            )}
          </section>
        </div>
        <div className="drawer-footer">
          <button className="primary-button" onClick={exportReport}>
            <Download size={16} />
            {copied ? '已导出，可再次导出' : '导出脱敏诊断'}
          </button>
          <span>不包含画面、对话和定位</span>
        </div>
      </aside>
    </div>
  );
}

export default function App() {
  const { snapshot: state, connected, now, error } = useDashboard();
  const [mode, setMode] = useState<Mode>('navigation');
  const [followTask, setFollowTask] = useState(true);
  const [showOverlay, setShowOverlay] = useState(true);
  const [privateView, setPrivateView] = useState(false);
  const [debug, setDebug] = useState(false);
  const closeDebug = useCallback(() => setDebug(false), []);
  const [fullscreenError, setFullscreenError] = useState('');
  const selected = modes.find((item) => item.id === mode)!;
  const common = { state, now, connected, privateView };
  useEffect(() => {
    if (followTask && state.task) setMode(state.task.mode);
  }, [followTask, state.task?.mode]);
  const fullscreen = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
      setFullscreenError('');
    } catch {
      setFullscreenError('当前浏览器不允许页面全屏，可用浏览器全屏功能');
    }
  };
  const liveDevices = Object.values(state.sources).filter(
    (item) =>
      ['glasses', 'compute'].includes(item.role) &&
      connected &&
      age(now, item.at) < SOURCE_TIMEOUT_MS,
  );
  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <img src="/引入微光-logo.png" alt="引入微光 Logo" />
          <div>
            <strong>引入微光</strong>
            <span>AI眼镜运行可视化</span>
          </div>
        </div>
        <nav className="mode-tabs" aria-label="大屏视图">
          {modes.map((item) => (
            <button
              key={item.id}
              className={mode === item.id ? 'active' : ''}
              aria-current={mode === item.id ? 'page' : undefined}
              onClick={() => {
                setMode(item.id);
                setFollowTask(false);
              }}
            >
              <item.icon size={17} />
              {item.label}
            </button>
          ))}
        </nav>
        <div className="header-actions">
          <a className="campus-entry" href="./competition.html">比赛展示 ↗</a>
          <a className="campus-entry" href="./classroom.html">教室两椅 ↗</a>
          <a className="campus-entry" href="./campus.html">校园 · 路线与场景 ↗</a>
          <button
            className={`privacy-button ${privateView ? 'private' : ''}`}
            onClick={() => setPrivateView(!privateView)}
            title={
              privateView
                ? '切换公开展示，隐藏私人对话和目的地名称'
                : '本地查看，显示已授权的详细内容'
            }
          >
            {privateView ? <Eye size={15} /> : <ShieldCheck size={15} />}
            <span>{privateView ? '本地查看' : '公开展示'}</span>
          </button>
          <button
            className="icon-button"
            title="全屏展示"
            aria-label="全屏展示"
            onClick={fullscreen}
          >
            <Fullscreen size={19} />
          </button>
          <button
            className={`icon-button ${debug ? 'selected' : ''}`}
            title="运行与接入"
            aria-label="运行与接入"
            onClick={() => setDebug(true)}
          >
            <Settings2 size={19} />
          </button>
        </div>
      </header>
      <DeviceStrip {...common} />
      <main>
        <div className="page-heading">
          <div>
            <div className="eyebrow">
              <span />
              {state.session
                ? state.session.mode === 'live'
                  ? '实时输入'
                  : state.session.mode === 'replay'
                    ? '记录回看'
                    : '开发测试'
                : '等待数据接入'}
            </div>
            <h1>
              {selected.label}
              <span>{selected.sub}</span>
            </h1>
            {state.session?.mode === 'replay' && state.task?.title && (
              <p className="replay-task-title">回放来源：{state.task.title}</p>
            )}
          </div>
          <div className="page-status">
            <button
              className={`follow-button ${followTask ? 'on' : ''}`}
              onClick={() => setFollowTask(!followTask)}
              aria-pressed={followTask}
            >
              <span className="toggle-track">
                <i />
              </span>
              跟随设备任务
            </button>
            <Badge tone={liveDevices.length ? 'green' : 'neutral'}>
              {liveDevices.length ? '设备数据已接入' : '等待设备接入'}
            </Badge>
            <time>{fmtTime(now)}</time>
          </div>
        </div>
        {(error || fullscreenError || (state.session && state.session.mode !== 'live')) && (
          <div className="notice" role="status">
            <Info size={16} />
            {error ||
              fullscreenError ||
              `当前为${state.session?.mode === 'test' ? '测试' : '回放'}会话，数据不代表正在发生的真实出行。`}
            {fullscreenError && (
              <button onClick={() => setFullscreenError('')} aria-label="关闭通知">
                <X size={14} />
              </button>
            )}
          </div>
        )}
        {state.task && state.task.mode !== mode && (
          <div className="view-notice">
            <Info size={14} />
            正在查看{selected.label}页，设备当前任务是
            {modes.find((item) => item.id === state.task?.mode)?.label}。切换页面不会改变设备任务。
          </div>
        )}
        {mode === 'companion' ? (
          <CompanionView {...common} />
        ) : (
          <div className={`workspace mode-${mode}`}>
            <div className="main-column">
              <CameraPanel
                {...common}
                mode={mode}
                showOverlay={showOverlay}
                setShowOverlay={setShowOverlay}
              />
              {mode === 'vision' && <VisionDetails {...common} />}
              {mode === 'assistance' && <HelpPanel {...common} />}
            </div>
            <div className="side-column">
              {mode === 'navigation' ? (
                <>
                  <NavigationPanel {...common} />
                  <InsightPanel {...common} />
                  <SystemEvidencePanel {...common} />
                  <a href="./depth-observation.html" target="_blank" rel="noreferrer">查看本地深度观察记录 ↗</a>
                  <a href="./spatial-check.html" target="_blank" rel="noreferrer">查看固定机位空间检查结果 ↗</a>
                </>
              ) : mode === 'vision' ? (
                <DialoguePanel {...common} />
              ) : (
                <AssistancePanel {...common} />
              )}
            </div>
          </div>
        )}
        <SpeechBar {...common} />
        <footer className="page-footer">
          <span>
            <i className={connected ? 'online' : ''} />
            {connected ? '大屏服务已连接' : '大屏服务连接中'}
            <span className="footer-divider" />
            {state.session ? `协议 v1 · 会话 ${state.session.mode.toUpperCase()}` : '尚无业务会话'}
          </span>
          <span>
            画面与判断按帧对应 · 数据过期自动标记
            <button onClick={() => setDebug(true)}>
              查看运行详情 <ArrowRight size={13} />
            </button>
          </span>
        </footer>
      </main>
      {debug && <Diagnostics {...common} onClose={closeDebug} />}
    </div>
  );
}
