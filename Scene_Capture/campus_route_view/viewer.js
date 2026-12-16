import * as T from '../gpu_view/node_modules/three/build/three.module.js';
import { OrbitControls } from '../gpu_view/node_modules/three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from '../gpu_view/node_modules/three/examples/jsm/loaders/GLTFLoader.js';
import { LineSegments2 } from '../gpu_view/node_modules/three/examples/jsm/lines/LineSegments2.js';
import { LineSegmentsGeometry } from '../gpu_view/node_modules/three/examples/jsm/lines/LineSegmentsGeometry.js';
import { LineMaterial } from '../gpu_view/node_modules/three/examples/jsm/lines/LineMaterial.js';
import { gunzipSync } from '../gpu_view/node_modules/three/examples/jsm/libs/fflate.module.js';
import { Viewer, SceneFormat, SceneRevealMode, RenderMode } from '../gpu_view/node_modules/@mkkellogg/gaussian-splats-3d/build/gaussian-splats-3d.module.js';

const $ = id => document.getElementById(id);
const embedded = window.parent !== window;
document.documentElement.classList.toggle('embedded', embedded);
if (embedded) {
  window.addEventListener('keydown', event => {
    if (event.key === 'Escape') window.parent.postMessage('xmist-close-indoor', '*');
  });
}

async function unpackModel(id) {
  const element = $(id);
  const text = element.textContent.trim();
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  element.remove();
  if (typeof DecompressionStream === 'function') {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Response(stream).arrayBuffer();
  }
  return gunzipSync(bytes).buffer;
}

function splitRoute(frames) {
  const lines = [], gaps = [], isolated = [];
  let missing = -1;
  frames.forEach((frame, i) => {
    if (!frame.position) {
      if (missing < 0) missing = i;
      return;
    }
    if (missing >= 0) {
      gaps.push({ before: Math.max(0, missing - 1), after: i, jump: Math.floor((missing + i - 1) / 2) });
      missing = -1;
    }
    const previous = frames[i - 1];
    const linkedPrevious = previous?.position && !frame.breakBefore;
    if (linkedPrevious) lines.push(...previous.position, ...frame.position);
    if (frame.breakBefore) gaps.push({ before: i - 1, after: i, jump: i });
    const next = frames[i + 1];
    if (!linkedPrevious && !(next?.position && !next.breakBefore)) isolated.push(frame.position);
  });
  if (missing >= 0) gaps.push({ before: Math.max(0, missing - 1), after: frames.length - 1, jump: missing });
  return { lines, gaps, isolated };
}

async function start() {
  const data = JSON.parse($('route-data').textContent);
  $('route-data').remove();
  const query = new URLSearchParams(location.search);
  const level = Number(query.get('level'));
  const returnLevel = Number(query.get('returnLevel'));
  if (Number.isInteger(returnLevel) && returnLevel > 0) $('up-floor').hash = 'F' + returnLevel;
  const floorRoutes = [];
  // 一段楼梯录像可跨层。楼层入口只取已核对的帧区间，保留原有失跟断点。
  for (const item of data.routes) {
    item.floorSpans.forEach((span, i) => {
      if (span.level !== level) return;
      const first = item.frames.findIndex(f => f.frame === span.first);
      const last = item.frames.findIndex(f => f.frame === span.last);
      if (first < 0 || last < first) return;
      floorRoutes.push({ ...item, name: span.name || item.name, spanIndex: i,
        frames: item.frames.slice(first, last + 1), shownLevel: level });
    });
  }
  const choices = query.has('level') ? floorRoutes : data.routes;
  const requested = query.get('route');
  const initial = requested === null ? 0 : choices.findIndex(item => item.id === requested &&
    (!query.has('span') || item.spanIndex === Number(query.get('span'))));
  if (!choices.length || initial < 0) {
    $('scope').textContent = '所选楼层或区段缺少已核对的实拍记录。';
    $('notice').textContent = '请返回 C 栋楼层总览，选择已有片段。';
    return;
  }
  const stage = $('stage'), canvas = stage.querySelector('canvas');
  const renderer = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.setClearColor(0x283533);
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(48, 1, .005, 3000);
  const controls = new OrbitControls(camera, canvas);
  controls.minDistance = .05;
  controls.maxDistance = 100;
  const hasMesh = Boolean($('glb-gzip').textContent.trim());
  if (hasMesh) {
    const model = await new GLTFLoader().parseAsync(await unpackModel('glb-gzip'), '');
    scene.add(model.scene, new T.HemisphereLight(0xffffff, 0xaebeb1, 2));
  }
  const tracks = new T.Group();
  tracks.visible = $('overlay').checked;
  const overlayScene = new T.Scene();
  overlayScene.add(tracks);
  let route, marker, index = 0, mode = 'overview', playing = false, startTime = 0, animation = 0;
  let bounds, autoFramed = true;
  let markByFrame = new Map();
  let splats = null, splatLoad = null, splatFailed = false, splatTick = 0;
  const innerFov = T.MathUtils.radToDeg(2 * Math.atan(data.camera.height / (2 * data.camera.fy)));
  function useSplats() {
    return splats && (!hasMesh || (mode === 'eye' && route?.frames[index]?.position));
  }
  function render(force = true) {
    let drewSplats = false;
    if (useSplats()) {
      splats.update();
      const changed = splats.shouldRender();
      if (!force && !changed) return;
      if (splats.splatMesh?.geometry?.instanceCount > 0) {
        splats.render();
        splats.renderNextFrame = false;
        drewSplats = true;
      }
    }
    if (!drewSplats) renderer.render(scene, camera);
    if (tracks.visible) {
      renderer.autoClear = false;
      renderer.render(overlayScene, camera);
      renderer.autoClear = true;
    }
  }
  function refreshSplats() {
    splatTick = 0;
    if (!useSplats() || document.hidden) return;
    render(false);
    splatTick = requestAnimationFrame(refreshSplats);
  }
  async function prepareSplats() {
    const bytes = await unpackModel('gs-gzip');
    const url = URL.createObjectURL(new Blob([bytes]));
    let viewer;
    try {
      viewer = new Viewer({ renderer, camera, useBuiltInControls:false, selfDrivenMode:false,
        sharedMemoryForWorkers:false, gpuAcceleratedSort:false, integerBasedSort:false,
        sphericalHarmonicsDegree:1, renderMode:RenderMode.OnChange, sceneRevealMode:SceneRevealMode.Instant });
      const basis = data.basis;
      const axes = new T.Matrix4().set(...basis[0],0,...basis[1],0,...basis[2],0,0,0,0,1);
      const rotation = new T.Quaternion().setFromRotationMatrix(axes);
      await viewer.addSplatScene(url, { format:SceneFormat.KSplat, position:data.translation,
        rotation:rotation.toArray(), showLoadingUI:false, progressiveLoad:false, splatAlphaRemovalThreshold:1 });
      splats = viewer;
    } catch (error) {
      if (viewer) await viewer.dispose();
      throw error;
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  controls.addEventListener('change', render);
  controls.addEventListener('start', () => { autoFramed = false; });

  function overview() {
    if (!bounds) return;
    const center = bounds.getCenter(new T.Vector3());
    const span = Math.max(.7, bounds.getSize(new T.Vector3()).length());
    camera.fov = 48;
    camera.up.set(0, 1, 0);
    camera.updateProjectionMatrix();
    const tangent = Math.tan(T.MathUtils.degToRad(camera.fov / 2));
    const axis = new T.Vector3(...data.outside).normalize();
    const right = new T.Vector3().crossVectors(camera.up, axis).normalize();
    const up = new T.Vector3().crossVectors(axis, right);
    let distance = span * .65;
    for (const frame of route.frames) {
      if (!frame.position) continue;
      const delta = new T.Vector3(...frame.position).sub(center);
      const halfSpan = Math.max(Math.abs(delta.dot(up)), Math.abs(delta.dot(right)) / camera.aspect);
      distance = Math.max(distance, delta.dot(axis) + halfSpan / (tangent * .76));
    }
    camera.position.copy(center).addScaledVector(axis, distance);
    controls.target.copy(center);
    controls.update();
    autoFramed = true;
  }

  function eye(frame) {
    camera.fov = innerFov;
    camera.updateProjectionMatrix();
    camera.position.fromArray(frame.position);
    camera.up.fromArray(frame.up).normalize();
    camera.lookAt(new T.Vector3(...frame.forward).add(camera.position));
  }

  function dot(color, radius, position) {
    const mesh = new T.Mesh(new T.SphereGeometry(radius, 14, 10),
      new T.MeshBasicMaterial({ color, depthTest: false, depthWrite: false }));
    mesh.position.fromArray(position);
    mesh.renderOrder = 12;
    tracks.add(mesh);
    return mesh;
  }

  function drawLines(points, color, width, order) {
    if (!points.length) return;
    const geometry = new LineSegmentsGeometry();
    geometry.setPositions(points);
    const material = new LineMaterial({ color, linewidth: width, depthTest: false, depthWrite: false });
    const line = new LineSegments2(geometry, material);
    line.renderOrder = order;
    line.frustumCulled = false;
    tracks.add(line);
  }

  function updateSample(next) {
    index = Math.max(0, Math.min(next, route.frames.length - 1));
    const frame = route.frames[index];
    const last = route.frames.at(-1);
    $('scrub').value = String(index);
    $('time').value = frame.time.toFixed(1) + ' / ' + last.time.toFixed(1) + ' 秒';
    $('photo').src = frame.photo;
    const mark = markByFrame.get(frame.frame);
    const positionStatus = frame.position ? '已恢复机位' : '此帧有实拍，机位缺失';
    $('observation').textContent = frame.time.toFixed(1) + ' 秒 · ' +
      (mark ? mark.name + (frame.position ? '' : ' · 机位缺失') : positionStatus);
    for (const button of $('mark-buttons').children) {
      button.setAttribute('aria-pressed', String(Number(button.dataset.index) === index));
    }
    marker.visible = Boolean(frame.position) && mode === 'overview';
    if (frame.position) marker.position.fromArray(frame.position);
    if (mode === 'eye') {
      if (frame.position) eye(frame);
      else overview();
    }
    const waiting = (!hasMesh || mode === 'eye') && !splats;
    $('notice').hidden = Boolean(frame.position) && !frame.breakBefore && !waiting;
    if (!frame.position) $('notice').textContent = '此处缺少机位，显示路线全景。';
    else if (frame.breakBefore) $('notice').textContent = '相邻机位没有共同重建点，轨迹在此断开。';
    else if (waiting) $('notice').textContent = splatFailed ? '高斯实景载入失败。' : '正在载入实景外观…';
    render();
    if (useSplats() && !splatTick) splatTick = requestAnimationFrame(refreshSplats);
  }

  function stop() {
    playing = false;
    cancelAnimationFrame(animation);
    $('play').textContent = '播放';
    $('play').setAttribute('aria-pressed', 'false');
  }

  function setMode(next) {
    mode = next;
    controls.enabled = next === 'overview';
    $('overview').setAttribute('aria-pressed', String(next === 'overview'));
    $('eye').setAttribute('aria-pressed', String(next === 'eye'));
    if (next === 'overview') overview();
    if ((next === 'eye' || !hasMesh) && !splatLoad) {
      splatLoad = prepareSplats().catch(() => { splatFailed = true; }).then(() => updateSample(index));
    }
    updateSample(index);
  }

  function chooseRoute(which, view = mode) {
    stop();
    route = choices[which];
    for (const object of [...tracks.children]) {
      tracks.remove(object); object.geometry.dispose(); object.material.dispose();
    }
    const valid = route.frames.filter(f => f.position);
    bounds = new T.Box3().setFromPoints(valid.map(f => new T.Vector3(...f.position)));
    const { lines, gaps, isolated } = splitRoute(route.frames);
    drawLines(lines, 0x3e3022, 6.2, 10);
    drawLines(lines, 0xffbc51, 3.6, 11);
    const radius = Math.max(.012, bounds.getSize(new T.Vector3()).length() * .009);
    isolated.forEach(p => dot(0xffbc51, radius * .7, p));
    dot(0x18835d, radius * 1.3, valid[0].position);
    dot(0xbd4c3c, radius * 1.3, valid.at(-1).position);
    markByFrame = new Map(route.marks.map(mark => [mark.frame, mark]));
    const marks = $('mark-buttons');
    marks.replaceChildren();
    route.frames.forEach((frame, i) => {
      const mark = markByFrame.get(frame.frame);
      if (!mark) return;
      if (frame.position && frame !== valid[0] && frame !== valid.at(-1)) dot(0x8c5aaa, radius * .92, frame.position);
      const button = document.createElement('button');
      button.textContent = mark.name;
      button.dataset.index = i;
      button.onclick = () => { stop(); updateSample(i); };
      marks.append(button);
    });
    $('marks').hidden = marks.childElementCount === 0;
    $('mark-legend').hidden = !route.frames.some(frame => frame.position && markByFrame.has(frame.frame)
      && frame !== valid[0] && frame !== valid.at(-1));
    $('scope').textContent = data.scope || (route.shownLevel ? 'C 栋 ' + route.shownLevel + ' 层 · 已归层的实拍片段。' :
      route.floorSpans.length ? '局部走廊完整录像，楼层总览可查看已归层部分。' : '局部走廊实拍重建，拍摄楼层待确认。');
    marker = dot(0x438ef2, radius, valid[0].position);
    marker.renderOrder = 13;
    $('summary').textContent = valid.length + ' / ' + route.frames.length + ' 个采样时刻有机位 · ' +
      (gaps.length ? gaps.length + ' 处断段' : '采样机位连续') + ' · 按机位高度叠加';
    const buttons = $('gap-buttons');
    buttons.replaceChildren();
    for (const gap of gaps) {
      const button = document.createElement('button');
      button.textContent = route.frames[gap.before].time.toFixed(1) + '–' +
        route.frames[gap.after].time.toFixed(1) + ' 秒';
      button.onclick = () => { stop(); updateSample(gap.jump); };
      buttons.append(button);
    }
    $('gaps').hidden = gaps.length === 0;
    $('scrub').max = String(route.frames.length - 1);
    index = 0;
    setMode(view);
  }

  function playFrame(now) {
    if (!playing) return;
    const elapsed = (now - startTime) / 1000;
    let next = index;
    while (next + 1 < route.frames.length && route.frames[next + 1].time <= elapsed) next++;
    if (next !== index) updateSample(next);
    if (index === route.frames.length - 1) stop();
    else animation = requestAnimationFrame(playFrame);
  }

  choices.forEach((item, i) => $('route').add(new Option(item.name, String(i))));
  $('route').onchange = () => chooseRoute(Number($('route').value));
  $('scrub').oninput = event => { stop(); updateSample(Number(event.target.value)); };
  $('overview').onclick = () => setMode('overview');
  $('eye').onclick = () => setMode('eye');
  $('overlay').onchange = event => { tracks.visible = event.target.checked; render(); };
  $('play').onclick = () => {
    if (playing) { stop(); return; }
    if (index === route.frames.length - 1) updateSample(0);
    playing = true;
    $('play').textContent = '暂停';
    $('play').setAttribute('aria-pressed', 'true');
    startTime = performance.now() - route.frames[index].time * 1000;
    animation = requestAnimationFrame(playFrame);
  };
  function resize() {
    if (!stage.clientWidth || !stage.clientHeight) return;
    camera.aspect = stage.clientWidth / stage.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(stage.clientWidth, stage.clientHeight, false);
    if (mode === 'overview' && autoFramed) overview();
    render();
  }
  resize();
  new ResizeObserver(resize).observe(stage);
  $('route').value = String(initial);
  chooseRoute(initial, 'eye');
  for (const id of ['route', 'play', 'scrub']) $(id).disabled = false;
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) stop();
    else if (useSplats() && !splatTick) splatTick = requestAnimationFrame(refreshSplats);
  });
  window.addEventListener('pagehide', event => {
    stop();
    cancelAnimationFrame(splatTick);
    splatTick = 0;
    if (!event.persisted && splats) splats.dispose();
  });
}

start().catch(error => {
  $('notice').hidden = false;
  $('notice').textContent = '室内模型加载失败：' + error.message;
});
