import { useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  ArrowLeft, Bookmark, Box, ChevronRight, Image as ImageIcon,
  Layers3, MapPinned, Route, RotateCcw, X,
} from 'lucide-react';
import {
  normalizeSaved, readSaved, toggleFavorite, writeSaved, type Saved,
} from './campusStorage';
import './styles.css';
import './campus.css';

type Place = { id: string; name: string; note: string };
type CommonAsset = {
  id: string;
  locationId: string;
  kind: 'route' | 'scene';
  title: string;
  note: string;
  sourcePath: string;
  sourceSha256: string;
};
type RouteAsset = CommonAsset & {
  kind: 'route';
  routeId: string;
  sourceCapture: string;
  revision: string | null;
  cameraPathLengthM: number;
  bodyPathVerified: boolean;
  pointsXZ: [number, number][];
};
type SceneAsset = CommonAsset & {
  kind: 'scene';
  captureBatch: string;
  sceneBatch: string;
  previewUrl: string;
  previewSha256: string;
  mode: 'replay' | 'live';
  counts: Record<string, number>;
  virtualShiftM: number | null;
  detailsUrl: string | null;
  files: Record<'color' | 'depth' | 'pose' | 'gaussian',
    { count: number; path: string }>;
};
type Asset = RouteAsset | SceneAsset;
type DetailKind = 'color' | 'depth' | 'pose' | 'gaussian';
type IndexedFrame = {
  id: string; sequence: number; rgbFrame: number; depthFrame: number;
  validPercent: number; medianDepthM: number | null;
  rgbTimestampMs: number; depthTimestampMs: number; clock: string;
  tracking: 'tracking' | 'lost' | 'initializing'; reason: string;
  referenceEpoch: number; positionM: [number, number, number] | null;
  quality: Record<string, unknown> | null;
};
type IndexedModel = {
  name: string; bytes: number; vertices: number; sha256: string; url: string;
};
type FrameIndex = {
  schema: 'campus-frame-index.v1'; assetId: string; captureBatch: string;
  depthScaleM: number; depthPreviewRangeM: [number, number];
  frames: IndexedFrame[]; models: IndexedModel[];
};
const trackingText = {
  tracking: '位置跟踪有效',
  lost: '暂时无法定位',
  initializing: '正在建立参考系',
};
const reasonText: Record<string, string> = {
  ok: '当前帧定位依据有效',
  anchor_only_no_motion_evidence: '已有参考帧，尚无运动依据',
  stale_or_reordered_frame: '原帧过期或顺序异常',
  rgb_depth_pair_invalid: '彩色与深度帧无法可靠配对',
  too_few_matches: '图像匹配不足',
  too_few_depth_matches: '有效深度匹配不足',
};
type Catalog = {
  schema: 'campus-display-index.v1';
  locations: Place[];
  assets: Asset[];
};
function RoutePreview({ asset }: { asset: RouteAsset }) {
  const points = asset.pointsXZ;
  const xs = points.map(([x]) => x);
  const zs = points.map(([, z]) => z);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const zMin = Math.min(...zs);
  const zMax = Math.max(...zs);
  const span = Math.max(xMax - xMin, zMax - zMin, 0.04);
  const padding = span * 0.3;
  const pos = ([x, z]: [number, number]) => [
    x - xMin + padding, zMax - z + padding,
  ];
  const [sx, sy] = pos(points[0]);
  const [ex, ey] = pos(points[points.length - 1]);
  return (
    <div className="route-preview">
      <svg viewBox={`0 0 ${xMax - xMin + padding * 2} ${zMax - zMin + padding * 2}`}
        preserveAspectRatio="xMidYMid meet" role="img"
        aria-label="已存相机轨迹的局部坐标预览，非行走路线">
        <polyline points={points.map((point) => pos(point).join(',')).join(' ')}
          fill="none" stroke="#2c66dc" strokeWidth={span * 0.045} />
        <circle cx={sx} cy={sy} r={span * 0.075} fill="#1f9872" />
        <circle cx={ex} cy={ey} r={span * 0.075} fill="#e88b43" />
      </svg>
      <span>原相机坐标投影 · 绿色起点 / 橙色终点</span>
    </div>
  );
}

function CampusPage() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [error, setError] = useState('');
  const [saved, setSaved] = useState<Saved>(() => readSaved(localStorage));
  const [storageNotice, setStorageNotice] = useState('');
  const [previewFailed, setPreviewFailed] = useState(false);
  const [previewAttempt, setPreviewAttempt] = useState(0);
  const [detailKind, setDetailKind] = useState<DetailKind | null>(null);
  const [frameIndex, setFrameIndex] = useState<FrameIndex | null>(null);
  const [detailError, setDetailError] = useState('');
  const [detailImageFailed, setDetailImageFailed] = useState(false);
  const [detailAttempt, setDetailAttempt] = useState(0);
  const [frameId, setFrameId] = useState<string | null>(null);
  const detailRequest = useRef(0);
  const detailHeading = useRef<HTMLDivElement>(null);
  const detailTrigger = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    let active = true;
    fetch('/campus/catalog.json', { cache: 'no-store' })
      .then((response) => {
        if (!response.ok) throw Error('本地资料索引尚未生成');
        return response.json() as Promise<Catalog>;
      })
      .then((data) => {
        if (data.schema !== 'campus-display-index.v1'
          || !Array.isArray(data.locations) || !Array.isArray(data.assets)) {
          throw Error('资料索引版本不匹配');
        }
        if (active) {
          setCatalog(data);
          setSaved((previous) => {
            const clean = normalizeSaved(previous, data.locations, data.assets);
            try { writeSaved(localStorage, clean); } catch { /* 本次仍可只读查看。 */ }
            return clean;
          });
        }
      })
      .catch((cause: Error) => { if (active) setError(cause.message); });
    return () => { active = false; };
  }, []);

  const place = catalog?.locations.find((item) => item.id === saved.locationId)
    || catalog?.locations[0];
  const available = useMemo(() => catalog?.assets.filter(
    (item) => item.locationId === place?.id,
  ) || [], [catalog, place?.id]);
  const selected = available.find((item) => item.id === saved.assetId)
    || available.find((item) => item.kind === 'scene') || available[0];
  const favorites = catalog?.assets.filter((item) => saved.favoriteIds.includes(item.id)) || [];

  useEffect(() => {
    detailRequest.current += 1;
    setPreviewFailed(false);
    setPreviewAttempt(0);
    setDetailKind(null);
    setFrameIndex(null);
    setDetailError('');
    setDetailImageFailed(false);
    setDetailAttempt(0);
    setFrameId(null);
  }, [selected?.id]);

  const currentFrame = frameIndex?.frames.find((item) => item.id === frameId)
    || frameIndex?.frames[0];
  const framePosition = currentFrame && frameIndex
    ? frameIndex.frames.findIndex((item) => item.id === currentFrame.id) : -1;

  const openDetail = async (kind: DetailKind, trigger?: HTMLButtonElement) => {
    if (selected?.kind !== 'scene' || !selected.detailsUrl
      || selected.files[kind].count === 0) return;
    setDetailKind(kind);
    if (trigger) detailTrigger.current = trigger;
    setDetailImageFailed(false);
    setDetailError('');
    if (frameIndex?.assetId === selected.id) return;
    const request = ++detailRequest.current;
    try {
      const response = await fetch(selected.detailsUrl, { cache: 'no-store' });
      if (!response.ok) throw Error('本批次详情索引不可用');
      const data = await response.json() as FrameIndex;
      if (data.schema !== 'campus-frame-index.v1' || data.assetId !== selected.id
        || data.captureBatch !== selected.captureBatch || !Array.isArray(data.frames)) {
        throw Error('详情索引与当前批次不匹配');
      }
      if (request !== detailRequest.current) return;
      setFrameIndex(data);
      setFrameId((old) => data.frames.some((item) => item.id === old)
        ? old : data.frames[0]?.id || null);
    } catch (cause) {
      if (request === detailRequest.current)
        setDetailError(cause instanceof Error ? cause.message : '详情读取失败');
    }
  };
  const closeDetail = () => {
    detailRequest.current += 1;
    setDetailKind(null);
    setDetailError('');
    setDetailImageFailed(false);
    requestAnimationFrame(() => detailTrigger.current?.focus());
  };
  useEffect(() => {
    if (!detailKind) return;
    const focus = requestAnimationFrame(() => {
      detailHeading.current?.scrollIntoView({ block: 'nearest' });
      detailHeading.current?.focus();
    });
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        closeDetail();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => {
      cancelAnimationFrame(focus);
      window.removeEventListener('keydown', onKey);
    };
  }, [detailKind]);
  const chooseFrame = (next: IndexedFrame) => {
    setFrameId(next.id);
    setDetailImageFailed(false);
    setDetailAttempt(0);
  };

  const persist = (next: Saved, notice = '') => {
    setSaved(next);
    setStorageNotice(notice);
    try {
      writeSaved(localStorage, next);
    } catch {
      setStorageNotice('浏览器未允许保存本机索引，本次选择仍可查看。');
    }
  };
  const selectPlace = (next: Place) => {
    if (next.id === place?.id) return;
    persist({
      ...saved, locationId: next.id,
      assetId: catalog?.assets.find((item) =>
        item.locationId === next.id && item.kind === 'scene')?.id
        || catalog?.assets.find((item) => item.locationId === next.id)?.id || null,
    });
  };
  const selectAsset = (next: Asset) => {
    if (next.id === selected?.id && next.locationId === place?.id) return;
    persist({ ...saved, locationId: next.locationId, assetId: next.id });
  };
  const favorite = () => {
    if (!selected) return;
    const alreadySaved = saved.favoriteIds.includes(selected.id);
    persist(toggleFavorite(saved, selected.id, selected.locationId),
      alreadySaved ? '已从本机收藏移除。' : '已加入本机收藏，刷新后仍可找到。');
  };

  return (
    <div className="campus-shell">
      <header className="topbar campus-topbar">
        <a className="brand campus-brand" href="./index.html" aria-label="返回引入微光运行大屏">
          <img src="/引入微光-logo.png" alt="" />
          <span><strong>引入微光</strong><small>AI眼镜运行可视化</small></span>
        </a>
        <nav className="mode-tabs campus-tabs" aria-label="页面导航">
          <a href="./index.html"><ArrowLeft size={17} />运行大屏</a>
          <span className="active"><MapPinned size={17} />路线与场景</span>
        </nav>
        <span className="campus-top-note">本机资料 · 只读预览</span>
      </header>
      <main>
        <div className="page-heading campus-heading">
          <div>
            <div className="eyebrow"><span />校园资料</div>
            <h1>路线与场景<span>按已核采集批次查找资料</span></h1>
          </div>
          <span className="badge blue">本机离线索引 · 不作导航许可</span>
        </div>
        {error && <p className="campus-error" role="alert">{error}</p>}
        {catalog && <div className="campus-quick">
          <label>地点
            <select value={place?.id || ''} onChange={(event) => {
              const next = catalog.locations.find((item) => item.id === event.target.value);
              if (next) selectPlace(next);
            }}>
              {catalog.locations.map((item) =>
                <option key={item.id} value={item.id}>{item.name}</option>)}
            </select>
          </label>
          <label>资料
            <select value={selected?.id || ''} onChange={(event) => {
              const next = available.find((item) => item.id === event.target.value);
              if (next) selectAsset(next);
            }}>
              {available.map((item) =>
                <option key={item.id} value={item.id}>{item.title}</option>)}
            </select>
          </label>
        </div>}
        <div className="workspace campus-workspace">
          <div className="main-column campus-primary">
          <section className="panel campus-preview">
            {selected ? (
              <>
                <div className="panel-title campus-panel-title">
                  <span>{selected.kind === 'route' ? <Route size={17} /> : <Layers3 size={17} />}
                    <h2>{selected.kind === 'route' ? '已保存路线' : '场景预览'}</h2></span>
                  <span className={selected.kind === 'route' ? 'badge amber' : 'badge blue'}>
                    {selected.kind === 'route' ? '待实地复核' : '已存回放'}
                  </span>
                </div>
                <div className="preview-content">
                  <div className="preview-heading">
                    <div><h2>{selected.title}</h2>
                      <p>{selected.kind === 'route'
                        ? `手持相机开发轨迹 · 约 ${(selected.cameraPathLengthM * 100).toFixed(2)} 厘米 · 不可行动`
                        : '真实 RGB-D 记录的高斯重建对照'}</p></div>
                    {selected.kind === 'scene' && !previewFailed && (
                      <a className="primary-action" href={selected.previewUrl}
                        target="_blank" rel="noreferrer"><ImageIcon size={16} />打开本地预览</a>
                    )}
                  </div>
                {selected.kind === 'route' ? <RoutePreview asset={selected} /> : (
                  <div className="scene-preview">
                    {previewFailed ? (
                      <div className="preview-failure" role="alert">
                        <ImageIcon size={28} />
                        <p>本地预览图未能载入。源文件索引仍可核对。</p>
                        <button type="button" onClick={() => {
                          setPreviewAttempt((count) => count + 1);
                          setPreviewFailed(false);
                        }}><RotateCcw size={15} />重试预览</button>
                      </div>
                    ) : (
                      <img key={selected.id + ':' + previewAttempt}
                        src={selected.previewUrl + (previewAttempt ? `?retry=${previewAttempt}` : '')}
                        alt="左侧原始RGB画面，右侧高斯侧移渲染"
                        onError={() => setPreviewFailed(true)} />
                    )}
                    <div className="preview-legend">
                      <span><ImageIcon size={14} />左侧：原始彩色画面</span>
                      <span><Box size={14} />右侧：高斯渲染
                        {selected.virtualShiftM != null
                          ? ` · 侧移 ${(selected.virtualShiftM * 100).toFixed(0)} 厘米`
                          : ' · 侧移量未提供'}</span>
                    </div>
                  </div>
                )}
                <div className="preview-facts">
                  {selected.kind === 'route' ? (
                    <>
                      <div className="fact-pair"><span>相机轨迹</span><strong>
                        {(selected.cameraPathLengthM * 100).toFixed(2)} 厘米 · {selected.pointsXZ.length} 点
                      </strong></div>
                      <p>身体路径未复核，原坐标未配准为可执行校园路线。</p>
                    </>
                  ) : (
                    <>
                      <div className="file-grid">
                        {([
                          ['color', '彩色图像', <ImageIcon size={17} />],
                          ['depth', '深度记录', <Layers3 size={17} />],
                          ['pose', '相机位姿', <MapPinned size={17} />],
                          ['gaussian', '高斯模型（PLY）', <Box size={17} />],
                        ] as const).map(([key, label, icon]) => (
                          <button key={key} type="button"
                            className="file-chip" aria-controls="campus-detail"
                            aria-expanded={detailKind === key}
                            disabled={!selected.detailsUrl || selected.files[key].count === 0}
                            onClick={(event) => { void openDetail(key, event.currentTarget); }}>
                            {icon}
                            <strong>{label}</strong>
                            <span>{selected.files[key].count
                              ? `${selected.files[key].count}
                                ${key === 'gaussian' ? '份' : '项'}`
                              : '未提供'}</span>
                          </button>
                        ))}
                      </div>
                      {detailKind && <section id="campus-detail" className="campus-detail"
                        aria-label="当前批次资料详情">
                        <div className="detail-heading" ref={detailHeading} tabIndex={-1}>
                          <strong>{{
                            color: '彩色图像', depth: '深度记录',
                            pose: '相机位姿', gaussian: '高斯模型（PLY）',
                          }[detailKind]}</strong>
                          <button type="button" onClick={closeDetail}
                            aria-label="关闭资料详情"><X size={16} />关闭</button>
                        </div>
                        {detailError && <div className="detail-error" role="alert">
                          {detailError}
                          <button type="button" onClick={() => {
                            void openDetail(detailKind);
                          }}><RotateCcw size={14} />重试读取</button>
                        </div>}
                        {!frameIndex && !detailError && <p>正在读取本批次索引…</p>}
                        {frameIndex && detailKind !== 'gaussian' && currentFrame && (
                          <div className="frame-controls">
                            <button type="button" disabled={framePosition <= 0}
                              onClick={() => chooseFrame(frameIndex.frames[framePosition - 1])}>
                              上一帧</button>
                            <label>原帧
                              <select value={currentFrame.id}
                                onChange={(event) => {
                                  const next = frameIndex.frames.find((item) =>
                                    item.id === event.target.value);
                                  if (next) chooseFrame(next);
                                }}>
                                {frameIndex.frames.map((item) => (
                                  <option key={item.id} value={item.id}>
                                    {item.id} · 第{item.sequence + 1}帧
                                  </option>
                                ))}
                              </select>
                            </label>
                            <button type="button"
                              disabled={framePosition >= frameIndex.frames.length - 1}
                              onClick={() => chooseFrame(frameIndex.frames[framePosition + 1])}>
                              下一帧</button>
                            <span>{framePosition + 1}/{frameIndex.frames.length}</span>
                          </div>
                        )}
                        {frameIndex && currentFrame && detailKind === 'color' && (
                          <div>
                            {detailImageFailed ? (
                              <div className="detail-error" role="alert">
                                彩色原帧未能载入。
                                <button type="button" onClick={() => {
                                  setDetailAttempt((count) => count + 1);
                                  setDetailImageFailed(false);
                                }}><RotateCcw size={14} />重试彩色原帧</button>
                              </div>
                            ) : (
                              <img className="detail-frame" alt={`原采集彩色帧 ${currentFrame.id}`}
                                key={`rgb:${currentFrame.id}:${detailAttempt}`}
                                src={`/api/campus/${selected.id}/rgb/${currentFrame.id}?retry=${detailAttempt}`}
                                onError={() => setDetailImageFailed(true)} />
                            )}
                            <p>原彩色帧 {currentFrame.rgbFrame}；{currentFrame.clock}；
                              源时间 {currentFrame.rgbTimestampMs.toFixed(1)} 毫秒。</p>
                          </div>
                        )}
                        {frameIndex && currentFrame && detailKind === 'depth' && (
                          <div>
                            {detailImageFailed ? (
                              <div className="detail-error" role="alert">
                                深度可视图未能载入。
                                <button type="button" onClick={() => {
                                  setDetailAttempt((count) => count + 1);
                                  setDetailImageFailed(false);
                                }}><RotateCcw size={14} />重试深度可视图</button>
                              </div>
                            ) : (
                              <img className="detail-frame" alt={`Z16深度帧 ${currentFrame.id} 的可视图`}
                                key={`depth:${currentFrame.id}:${detailAttempt}`}
                                src={`/campus/depth-previews/${selected.id}/${currentFrame.id}.png?retry=${detailAttempt}`}
                                onError={() => setDetailImageFailed(true)} />
                            )}
                            <p>橙色近、蓝色远：显示色标 {frameIndex.depthPreviewRangeM[0]}–
                              {frameIndex.depthPreviewRangeM[1]} 米，范围外颜色截断；
                              灰色为缺测或超有效范围。</p>
                            <p>Z16深度尺度 {frameIndex.depthScaleM.toFixed(9)} 米/原始单位；
                              全帧有效返回 {currentFrame.validPercent}%；
                              全帧有效表面深度中位数 {currentFrame.medianDepthM ?? '未知'} 米。
                              此值不是指定物体距离。</p>
                            <a className="detail-download"
                              href={`/api/campus/${selected.id}/depth/${currentFrame.id}`}>
                              下载同帧原始Z16 PNG</a>
                          </div>
                        )}
                        {frameIndex && currentFrame && detailKind === 'pose' && (
                          <div className="pose-readout">
                            <p>原帧 {currentFrame.id} · 跟踪：
                              <strong>{trackingText[currentFrame.tracking]}</strong> · 参考系 epoch：
                              {currentFrame.referenceEpoch}</p>
                            <p>原因：{reasonText[currentFrame.reason] || '定位依据未满足'}；
                              <small>原状态 {currentFrame.tracking} / {currentFrame.reason}</small>；
                              原时间域：
                              {currentFrame.clock}</p>
                            <p>同一局部参考系内相机位置：
                              {currentFrame.tracking === 'tracking'
                                && currentFrame.positionM
                                ? currentFrame.positionM.map((value) =>
                                  value.toFixed(3)).join('、') + ' 米'
                                : '未提供有效位置'}。</p>
                            <p>这不是身体当前位置；参考系重置后不能跨 epoch 拼接。</p>
                          </div>
                        )}
                        {frameIndex && detailKind === 'gaussian' && (
                          <div className="model-list">
                            {frameIndex.models.length ? frameIndex.models.map((model) => (
                              <div key={model.name}>
                                <Box size={18} />
                                <span><strong>{model.name}</strong>
                                  <small>{(model.bytes / 1048576).toFixed(1)} MiB ·
                                    {model.vertices.toLocaleString('zh-CN')} 个高斯顶点 ·
                                    含颜色/透明度/尺度/旋转参数</small></span>
                                <a className="detail-download" href={model.url}
                                  download={model.name}>下载 PLY</a>
                              </div>
                            )) : <p>本批次没有已登记的高斯PLY原件。</p>}
                            <p>上方双图是已存渲染预览；PLY 可下载到本地三维查看器查看。</p>
                          </div>
                        )}
                      </section>}
                      <p className="scene-caption">已存渲染 {selected.counts.rendered ?? '未提供'} 帧
                        · {selected.mode === 'replay' ? '离线回放' : '现场采集记录'}
                        · 当前页面仅作历史预览</p>
                    </>
                  )}
                  <details><summary>批次、版本与来源核对</summary>
                    <p>原采集批次：{selected.kind === 'route'
                      ? selected.sourceCapture : selected.captureBatch}</p>
                    {selected.kind === 'scene' && <p>场景处理批次：{selected.sceneBatch}</p>}
                    {selected.kind === 'route' && <p>路线版本：{selected.revision || '未提供'}</p>}
                    <p>{selected.sourcePath}</p><code>{selected.sourceSha256}</code>
                    {selected.kind === 'scene' && <p>预览图 SHA-256：<code>{selected.previewSha256}</code></p>}
                    {selected.kind === 'scene' && Object.entries(selected.files).map(([key, file]) => (
                      <p key={key}>{key}：{file.path}（{file.count}）</p>
                    ))}
                  </details>
                </div>
                <button type="button" className="save-button" onClick={favorite}
                  aria-pressed={saved.favoriteIds.includes(selected.id)}>
                  <Bookmark size={15} />
                  {saved.favoriteIds.includes(selected.id) ? '移除本机收藏' : '加入本机收藏'}
                </button>
                {storageNotice && <p className="source-note" role="status">{storageNotice}</p>}
                </div>
              </>
            ) : <p>选择地点和已核资料后显示本地预览。</p>}
          </section>
          </div>
          <div className="side-column campus-side">
            <section className="panel">
              <div className="panel-title"><span><MapPinned size={17} /><h2>地点与批次</h2></span></div>
              <div className="campus-side-body">
                {catalog?.locations.map((item) => (
                  <button key={item.id} type="button" className="list-choice"
                    aria-pressed={item.id === place?.id}
                    onClick={() => selectPlace(item)}>
                    <MapPinned size={17} />{item.name}<ChevronRight size={15} />
                  </button>
                ))}
                {!catalog && !error && <p>正在核对本地资料…</p>}
                {place && <p className="source-note">{place.note}</p>}
              </div>
            </section>
            <section className="panel">
              <div className="panel-title"><span><Layers3 size={17} /><h2>已核资料</h2></span>
                <span className="mini-label">选择资料</span></div>
              <div className="campus-side-body">
                <p className="list-label">已保存路线</p>
                {available.filter((item) => item.kind === 'route').map((item) => (
                  <button key={item.id} type="button" className="list-choice"
                    aria-pressed={selected?.id === item.id}
                    onClick={() => selectAsset(item)}>
                    <Route size={17} />
                    <span><strong>{item.title}</strong>
                      <small>约 {(item.cameraPathLengthM * 100).toFixed(2)} 厘米 · 待复核</small></span>
                    <ChevronRight size={15} />
                  </button>
                ))}
                {!available.some((item) => item.kind === 'route') && <p>此地点暂无路线。</p>}
                <p className="list-label">场景采集</p>
                {available.filter((item) => item.kind === 'scene').map((item) => (
                  <button key={item.id} type="button" className="list-choice"
                    aria-pressed={selected?.id === item.id}
                    onClick={() => selectAsset(item)}>
                    <Box size={17} />
                    <span><strong>{item.title}</strong><small>真实记录 · 本地预览</small></span>
                    <ChevronRight size={15} />
                  </button>
                ))}
                {!available.some((item) => item.kind === 'scene') && <p>此地点暂无场景预览。</p>}
              </div>
            </section>
            <section className="panel">
              <div className="panel-title"><span><Bookmark size={17} /><h2>本机收藏</h2></span></div>
              <div className="campus-side-body">
                {favorites.length ? favorites.map((item) => (
                  <button type="button" className="list-choice" key={item.id}
                    aria-pressed={selected?.id === item.id}
                    onClick={() => selectAsset(item)}>
                    <Bookmark size={15} />{item.title}<ChevronRight size={15} />
                  </button>
                )) : <p className="source-note">可收藏已核资料，刷新后从这里定位。</p>}
              </div>
            </section>
          </div>
        </div>
        <p className="campus-foot">只读观察端 · 本机收藏仅保存资料编号 · 原始路线与场景文件由各模块维护</p>
      </main>
    </div>
  );
}

createRoot(document.getElementById('root')!).render(<CampusPage />);
