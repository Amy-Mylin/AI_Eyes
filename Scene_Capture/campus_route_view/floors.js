import * as T from '../gpu_view/node_modules/three/build/three.module.js';
import { OrbitControls } from '../gpu_view/node_modules/three/examples/jsm/controls/OrbitControls.js';

const $ = id => document.getElementById(id);
const data = JSON.parse($('floor-data').textContent);
const floors = Array.from({length:data.floorCount}, (_, i) => data.floorCount - i);
const savedLevel = Number(location.hash.match(/^#F(\d+)$/)?.[1]);
let selected = floors.includes(savedLevel) ? savedLevel : null;
let mode = 'explode';
let updateDrawing = () => {};
let resetView = () => {};

document.documentElement.classList.toggle('embedded', window.parent !== window);
window.addEventListener('keydown', event => {
  if (event.key === 'Escape' && window.parent !== window) window.parent.postMessage('xmist-close-indoor', '*');
});

function openUrl(route, spanIndex) {
  const query = new URLSearchParams({route:route.id, from:'floors'});
  if (selected !== null) query.set('returnLevel', String(selected));
  if (spanIndex !== undefined) {
    query.set('level', String(route.floorSpans[spanIndex].level));
    query.set('span', String(spanIndex));
  }
  return route.scenePage + '?' + query;
}

function card(route, spanIndex) {
  const item = document.createElement('div');
  item.className = 'card';
  const img = new Image(); img.src = route.cover; img.alt = '';
  const info = document.createElement('div');
  const title = document.createElement('a');
  title.className = 'card-title'; title.href = openUrl(route, spanIndex);
  title.textContent = spanIndex === undefined ? route.name : route.floorSpans[spanIndex].name || route.name;
  const subtitle = document.createElement('p'); subtitle.className = 'state';
  subtitle.textContent = spanIndex === undefined ? '采样至 ' + route.duration + ' 秒' :
    route.floorSpans[spanIndex].level + ' 层 · 已确认片段';
  const links = document.createElement('div'); links.className = 'links';
  const view = document.createElement('a'); view.href = title.href; view.textContent = '进入高斯实景';
  const video = document.createElement('a');
  links.append(view);
  if (route.originalRel) {
    video.href = route.originalRel; video.title = route.clip;
    video.textContent = '看原视频'; video.target = '_blank'; video.rel = 'noopener';
    links.append(video);
  }
  info.append(title, subtitle, links); item.append(img, info);
  return item;
}

function updatePanel() {
  for (const b of $('levels').children) b.setAttribute('aria-pressed', String(Number(b.value) === (selected ?? 0)));
  for (const v of ['explode','compact','single']) $(v).setAttribute('aria-pressed', String(mode === v));
  $('single').disabled = selected === null;
  $('section-title').textContent = selected === null ? '整栋覆盖' : 'C 栋 ' + selected + ' 层';
  const assigned = $('assigned'); assigned.replaceChildren();
  const unknown = $('unplaced-list'); unknown.replaceChildren();
  const mapped = new Set();
  let hasFloorLines = false;
  for (const route of data.routes) {
    route.floorSpans.forEach((span, i) => {
      mapped.add(span.level);
      if (selected === null || selected === span.level) {
        assigned.append(card(route, i));
        if (span.lines.length) hasFloorLines = true;
      }
    });
    if (!route.fullyAssigned) unknown.append(card(route));
  }
  $('unplaced').hidden = !unknown.children.length;
  const sceneCount = new Set(data.routes.map(r => r.scenePage)).size;
  $('state').textContent = selected === null ? '已有 ' + sceneCount + ' 个局部实景、' + data.routes.length +
    ' 段原片。已归层 ' + mapped.size + ' / ' + data.floorCount + ' 层。' : assigned.children.length ?
    (hasFloorLines ? '橙线为已对齐的拍摄轨迹。选择片段可进入实景。' : '实拍已归到本层，楼板内的线位待对齐。') :
    '这一层暂无已确认归属的实拍区段。';
}

function selectFloor(level) {
  const previousMode = mode;
  selected = level;
  if (selected === null && mode === 'single') mode = 'explode';
  // 返回楼层总览时保留所选层，文件离线打开时也可使用。
  try { history.replaceState(null, '', selected === null ? '#all' : '#F' + selected); } catch (_) { /* 受限文件浏览器仍保留本页状态。 */ }
  updatePanel(); updateDrawing(previousMode !== mode);
}

for (const level of [0, ...floors]) {
  const b = document.createElement('button'); b.value = level;
  b.textContent = level === 0 ? '全部' : level + ' 层';
  b.onclick = () => selectFloor(level || null); $('levels').append(b);
}
for (const v of ['explode','compact','single']) $(v).onclick = () => {
  if (v === 'single' && selected === null) return;
  mode = v; updatePanel(); updateDrawing(true);
};
$('reset-view').onclick = () => resetView();
updatePanel();

function createDrawing() {
  const stage = $('stage'), canvas = stage.querySelector('canvas');
  const renderer = new T.WebGLRenderer({canvas, antialias:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  renderer.setClearColor(0xe8ede4);
  const scene = new T.Scene();
  const camera = new T.OrthographicCamera(-1,1,1,-1,.1,1500);
  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = true; controls.minZoom = .45; controls.maxZoom = 6;
  controls.maxPolarAngle = Math.PI * .49;
  scene.add(new T.HemisphereLight(0xffffff, 0xc1c9b6, 2));
  const sun = new T.DirectionalLight(0xfff5d9, 1.65);
  sun.position.set(-85,120,68); scene.add(sun);

  const outer = data.footprint[0];
  const box = new T.Box2().setFromPoints(outer.map(p=>new T.Vector2(...p)));
  const origin = box.getCenter(new T.Vector2());
  const m = Math.PI / 180 * 6378137, east = m * Math.cos(origin.y * Math.PI / 180);
  const rings = data.footprint.map(ring=>ring.map(([lon,lat])=>new T.Vector2((lon-origin.x)*east,(lat-origin.y)*m)));
  const shape = new T.Shape(rings[0]); shape.holes = rings.slice(1).map(r => new T.Path(r));
  // 只用真实建筑投影标识各层。垂直尺寸用于分层浏览，未作实测。
  const geo = new T.ExtrudeGeometry(shape, {depth:2.8, bevelEnabled:false}); geo.rotateX(-Math.PI/2);
  geo.computeBoundingBox();
  const outline = new T.EdgesGeometry(geo);
  const edgeMaterial = new T.LineBasicMaterial({color:0x4b6c63, transparent:true, opacity:.7});
  const stack = new T.Group(); scene.add(stack);
  const decks = [], tags = [];
  const tones = [0xbdd5c9,0xb0cfc2,0xa6c7be,0x9ac0b7,0x8eb9b0];
  const bottom = new T.Mesh(new T.PlaneGeometry(520,520), new T.MeshLambertMaterial({color:0xe0e8da}));
  bottom.rotation.x = -Math.PI/2; bottom.position.y = -.6; scene.add(bottom);
  const grid = new T.GridHelper(380,38,0xb1c5b5,0xc3d2c4); grid.position.y = -.5; scene.add(grid);
  for (const level of [...floors].reverse()) {
    const mesh = new T.Mesh(geo, [
      new T.MeshLambertMaterial({color:tones[(level-1)%tones.length]}),
      new T.MeshLambertMaterial({color:0x87aba1})
    ]);
    mesh.userData.level=level;mesh.add(new T.LineSegments(outline,edgeMaterial));stack.add(mesh);decks.push(mesh);
    const button=document.createElement('button');button.className='floating';
    button.textContent=level+'F';button.setAttribute('aria-label','选中模型第 '+level+' 层');
    button.onclick=()=>selectFloor(level);stage.append(button);tags.push(button);
  }
  // 路线和对应楼板共用父对象，展开/合拢/单层查看时始终一起移动。
  const tracePaint = new T.MeshBasicMaterial({color:0xd46d28,side:T.DoubleSide});
  for (const route of data.routes) {
    for (const span of route.floorSpans) {
      const vertices = [];
      for (const line of span.lines) {
        for (let i=1;i<line.length;i++) {
          const [ax,az]=line[i-1], [bx,bz]=line[i];
          const len=Math.hypot(bx-ax,bz-az);
          if (len < 1e-6) continue;
          const dx=(az-bz)*.32/len, dz=(bx-ax)*.32/len, y=2.87;
          vertices.push(ax+dx,y,az+dz, ax-dx,y,az-dz, bx-dx,y,bz-dz,
                        ax+dx,y,az+dz, bx-dx,y,bz-dz, bx+dx,y,bz+dz);
        }
      }
      if (vertices.length) {
        const path = new T.BufferGeometry();
        path.setAttribute('position',new T.Float32BufferAttribute(vertices,3));
        decks[span.level-1].add(new T.Mesh(path,tracePaint));
      }
    }
  }
  const labelX = geo.boundingBox.max.x + 5;
  const buildingWidth = geo.boundingBox.max.x - geo.boundingBox.min.x;
  const ray = new T.Raycaster();
  function gap() { return mode === 'compact' ? 3.3 : 16; }
  function focusY() { return mode === 'single' ? 1.4 : 1.4 + gap()*(data.floorCount-1)/2; }
  function fit() {
    const ratio = Math.max(.1,stage.clientWidth / stage.clientHeight);
    const half = Math.max(mode === 'explode' ? 45 : 20, (buildingWidth + 22)*.52/ratio);
    camera.left=-half*ratio;camera.right=half*ratio;camera.top=half;camera.bottom=-half;camera.updateProjectionMatrix();
  }
  function draw() {
    renderer.render(scene,camera);
    decks.forEach((mesh,i)=>{
      const btn=tags[i];
      const pt=new T.Vector3(labelX,mesh.position.y+1.5,geo.boundingBox.min.z+3).project(camera);
      const x=(pt.x+1)*stage.clientWidth/2,y=(1-pt.y)*stage.clientHeight/2;
      btn.hidden=!mesh.visible || x<14 || x>stage.clientWidth-14 || y<9 || y>stage.clientHeight-9 ||
        (mode === 'compact' && mesh.userData.level !== selected && mesh.userData.level !== data.floorCount);
      btn.style.left=x+'px';btn.style.top=y+'px';
      btn.setAttribute('aria-pressed',String(mesh.userData.level===selected));
    });
  }
  controls.addEventListener('change',draw);
  resetView=()=>{
    camera.zoom=1; controls.target.set(0,focusY(),0);
    camera.position.copy(controls.target).add(new T.Vector3(62,62,136));
    fit();controls.update();draw();
  };
  updateDrawing=reframe=>{
    decks.forEach((mesh,i)=>{
      const chosen=mesh.userData.level===selected;
      mesh.visible=mode!=='single'||chosen;
      mesh.position.y=mode==='single'?0:i*gap();
      mesh.material[0].color.setHex(chosen?0xe8af58:tones[i%tones.length]);
      mesh.material[1].color.setHex(chosen?0xab772d:0x87aba1);
    });
    if(reframe) resetView(); else draw();
  };
  let down=null;
  canvas.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY]});
  canvas.addEventListener('click',e=>{
    if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>5)return;
    const rect=canvas.getBoundingClientRect();
    ray.setFromCamera(new T.Vector2((e.clientX-rect.x)/rect.width*2-1,1-(e.clientY-rect.y)/rect.height*2),camera);
    const hit=ray.intersectObjects(decks.filter(d=>d.visible),false)[0];
    if(hit)selectFloor(hit.object.userData.level);
  });
  const resize=()=>{
    if(!stage.clientWidth||!stage.clientHeight)return;
    renderer.setSize(stage.clientWidth,stage.clientHeight,false);fit();draw();
  };
  resize(); updateDrawing(true); new ResizeObserver(resize).observe(stage);
}
try { createDrawing(); } catch (error) {
  $('map-error').hidden=false; $('map-error').textContent='三维示意不可用，仍可从楼层与实拍列表查看。';
}
