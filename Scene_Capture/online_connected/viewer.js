import * as THREE from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/three/build/three.module.js';
import {TrackballControls} from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/three/examples/jsm/controls/TrackballControls.js';
import {PLYLoader} from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/three/examples/jsm/loaders/PLYLoader.js';
import {photoMesh} from './display_model.js';

const canvas=document.querySelector('canvas');
let dirty=true,lastW=0,lastH=0;
const renderer=new THREE.WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));
renderer.setClearColor('#15232b');
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(58,1,.03,100);
const controls=new TrackballControls(camera,canvas);
// 自由翻转查看模型上下和背面，松手即停，避免视角继续滑动。
controls.staticMoving=true;
controls.rotateSpeed=.8;
controls.panSpeed=.35;
controls.zoomSpeed=.40;
controls.addEventListener('change',()=>{dirty=true;});
controls.minDistance=.05;
controls.maxDistance=50;
let cloud=null,folder=null,revision='',coordinate='',firstPose=null,center=new THREE.Vector3(),extent=5,lastCameraFrame=null,userPickedMode=false;
const chunks=new Map();
const modeSelect=document.querySelector('#mode');
modeSelect.onchange=()=>{userPickedMode=true;revision='';};

function clearCloud(){
 dirty=true;
 chunks.clear();
 if(!cloud)return;
 const geometries=new Set(),materials=new Set(),textures=new Set();
 cloud.traverse(object=>{
  if(object.geometry)geometries.add(object.geometry);
  for(const material of (Array.isArray(object.material)?object.material:object.material?[object.material]:[])){
   materials.add(material);
   for(const value of Object.values(material))if(value?.isTexture)textures.add(value);
  }
 });
 scene.remove(cloud);
 for(const resource of [...textures,...materials,...geometries])resource.dispose();
 cloud=null;
}

async function loadParts(run){
 const manifest=await (await fetch(`/runs/${run}/graph.json`,{cache:'no-store'})).json();
 if(!manifest.incremental)return null;
 if(!cloud?.userData.parts){clearCloud();cloud=new THREE.Group();cloud.userData.parts=true;scene.add(cloud);}
 const ids=new Set(manifest.poses.map(([id])=>id));
 for(const [id,part] of chunks)if(!ids.has(id)){
  cloud.remove(part);part.geometry.dispose();part.material.dispose();chunks.delete(id);
 }
 const missing=manifest.poses.filter(([id])=>!chunks.has(id)).reverse().slice(0,24);
 for(let i=0;i<missing.length;i+=6){
  await Promise.all(missing.slice(i,i+6).map(async ([id])=>{
   const response=await fetch(`/runs/${run}/part-${id}.ply`,{cache:'no-store'});
   if(!response.ok)throw new Error('正在读取已建区域…');
   const geometry=new PLYLoader().parse(await response.arrayBuffer());
   const part=new THREE.Points(geometry,new THREE.PointsMaterial({vertexColors:true,size:.05,sizeAttenuation:true}));
   part.matrixAutoUpdate=false;cloud.add(part);chunks.set(id,part);
  }));
 }
 for(const [id,pose] of manifest.poses){
  const part=chunks.get(id);if(part){part.matrix.set(...pose);part.matrixWorldNeedsUpdate=true;}
 }
 cloud.updateMatrixWorld(true);
 dirty=true;
 const box=new THREE.Box3().setFromObject(cloud);
 if(!box.isEmpty()){box.getCenter(center);extent=box.getSize(new THREE.Vector3()).length();}
 if(!firstPose){firstPose=new THREE.Matrix4().set(...manifest.first_camera);front();}
 return manifest;
}

function front(){
 if(!firstPose)return;
 camera.up.set(0,-1,0).transformDirection(firstPose);
 camera.position.setFromMatrixPosition(firstPose);
 controls.target.copy(camera.position).addScaledVector(new THREE.Vector3(0,0,1).transformDirection(firstPose),3);
 controls.update();
}
document.querySelector('#front').onclick=front;
document.querySelector('#full').onclick=()=>{
 if(!firstPose)return;
 camera.up.set(0,-1,0).transformDirection(firstPose);
 camera.position.copy(center).addScaledVector(new THREE.Vector3(0,-.4,-1).transformDirection(firstPose),extent*.65);
 controls.target.copy(center);
 controls.update();
};
async function post(path,value){
 const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(value)});
 const result=await response.json();
 if(!response.ok)throw new Error(result.error||'操作失败');
 return result;
}
for(const [id,mode] of [['live','live'],['replay','paced_replay']]){
 document.querySelector('#'+id).onclick=()=>post('/start',{mode}).catch(showError);
}
document.querySelector('#stop').onclick=()=>post('/stop',{}).catch(showError);
document.querySelector('#import').onclick=async()=>{
 try{const r=await post('/import',{});document.querySelector('#metrics').textContent='已读取 '+r.sessions.length+' 条实拍，可在已存路线中选择';}
 catch(error){showError(error);}
};
function showError(error){document.querySelector('#status').textContent=String(error);}

async function update(){
 try{
  const state=await(await fetch('/state',{cache:'no-store'})).json();
  const running=['running','starting','stopping'].includes(state.phase);
  const sweep=state.standing_sweep;
  if(sweep){
   document.title=document.querySelector('h1').textContent='原地扫一圈';
   document.querySelector('#live').textContent='开始原地环扫';
   document.querySelector('#replay').hidden=true;
   modeSelect.hidden=true;
   document.querySelector('a[href="routes.html"]').hidden=true;
   document.querySelector('#metrics + p').textContent='双脚留在原地，平视转身。起始方向是 12 点钟，转回来后自动核对并保存。';
  }
  document.querySelector('#live').hidden=!!state.offline_preview;
  document.querySelector('#import').hidden=!state.offline_preview;
  document.querySelector('#capturePage').hidden=!state.offline_preview;
  if(state.offline_preview)document.querySelector('h1').textContent='教室扫描回放';
  for(const id of ['live','replay'])document.querySelector('#'+id).disabled=running;
  if(state.camera_available===false)document.querySelector('#live').disabled=true;
  if(state.replay_available===false)document.querySelector('#replay').disabled=true;
  document.querySelector('#stop').disabled=!running;
  const label={live:running?'实时相机':'已存实拍',paced_replay:sweep?'已存录像验证':'原速录像回放',shared_replay:'佩戴录像回放',pc_refined:'电脑采后精修'}[state.source_mode]||'';
  const status=document.querySelector('#status');
  status.textContent=[label,state.message].filter(Boolean).join(' · ');
  if(['queued','running'].includes(state.surface_state?.phase))status.textContent+=' · 正在生成融合表面，可继续查看点云';
  if(state.surface_state?.phase==='error')status.textContent+=' · 表面生成未完成，点云已保存';
  if(state.texture_state?.phase==='running')status.textContent+=' · 正在贴合原生照片';
  if(state.recovery_state?.phase==='running')status.textContent+=' · 正在用原片核验断点';
  status.className=state.tracking===false?'lost':'';
  document.querySelector('#source').textContent=label||'等待输入';
  const reference=state.return_view,returnPanel=document.querySelector('#returnView');
  returnPanel.hidden=!(reference?.phase==='searching'&&running);
  if(!returnPanel.hidden){
   const img=returnPanel.querySelector('img'),url='/runs/'+state.folder+'/'+reference.image;
   if(img.getAttribute('src')!==url)img.src=url;
   returnPanel.querySelector('span').textContent='失跟前的已定位画面 · 帧 '+reference.reference_frame+'。缓慢回看这处视野。';
  }
  if(folder!==state.folder){
   folder=state.folder;revision='';coordinate='';firstPose=null;userPickedMode=false;modeSelect.value='points';
   modeSelect.querySelectorAll('[data-fragment]').forEach(option=>option.remove());
   lastCameraFrame=null;
   clearCloud();
   document.querySelector('#camera').removeAttribute('src');
   document.querySelector('#map').textContent='等待三维表面';
  }
  document.querySelector('#metrics').textContent=state.source_mode==='pc_refined'?`抽取 ${state.frames} 个实拍视角 · ${state.tracked} 个机位通过几何与原深度核验`:
    state.frames?`已处理 ${state.frames} 帧 · 有机位估计 ${state.tracked} 帧 · 失跟 ${state.lost} 帧`+(state.track_ms!=null?` · 当前帧处理约 ${Math.round(state.track_ms)} 毫秒`:'')+
      (state.tracking_rgb_px?' · 定位输入 '+state.tracking_rgb_px.join('×')+'，彩色原片 '+state.input_rgb_px.join('×'):''):'';
  if(sweep){
   const seen=new Set(state.sweep_bins||[]);
   const gaps=Array.from({length:12},(_,i)=>i).filter(i=>!seen.has(i));
   document.querySelector('#metrics').textContent='已扫 '+seen.size+'/12 个方向'+
     (gaps.length&&seen.size?' · 待补 '+gaps.map(i=>(i===0?12:i)+' 点钟').join('、'):'');
  }
  if(state.camera_ready && lastCameraFrame!==state.frame){
   document.querySelector('#camera').src=`/runs/${folder}/camera.jpg?v=${state.frame}`;
   lastCameraFrame=state.frame;
  }
  const graph=state.graph;
  for(const item of state.local_sections||[]){
   if([...modeSelect.options].some(option=>option.value===item.asset))continue;
   const option=new Option((item.origin?'采后片段 ':'独立片段 ')+item.group+'.'+item.section,item.asset);option.dataset.fragment='1';modeSelect.add(option);
  }
  modeSelect.querySelector('option[value=surface]').disabled=!graph?.surface;
  modeSelect.querySelector('option[value=textured]').disabled=!graph?.textured;
  if(!userPickedMode){if(graph?.textured)modeSelect.value='textured';else if(graph?.surface)modeSelect.value='surface';}
  const surface=modeSelect.value==='surface' && graph?.surface;
  const textured=modeSelect.value==='textured' && graph?.textured;
  const local=(state.local_sections||[]).find(item=>item.asset===modeSelect.value);
  const coordinates=local?local.asset:'world';
  if(coordinates!==coordinate){coordinate=coordinates;firstPose=null;}
  const renderRevision=local?local.asset+'/'+local.version:graph?`${graph.revision}/${modeSelect.value}`:'';
  if(graph?.incremental && !local && renderRevision!==revision){
   const started=performance.now();
   const displayed=await loadParts(folder);
   if(displayed){
    document.querySelector('#map').textContent=`已显示 ${chunks.size}/${displayed.nodes} 个机位 · 第 ${displayed.revision} 次更新`;
    if(chunks.size===displayed.nodes){
     revision=displayed.revision+'/points';
     renderer.render(scene,camera);renderer.getContext().finish();
     await post('/viewed',{folder,revision:displayed.revision,display_mode:'parts',source_frame:displayed.frame,
       capture_wall_s:displayed.capture_wall_s,published_wall_s:displayed.published_wall_s,fetch_and_render_ms:performance.now()-started});
    }
   }
  }else if((local||graph && !graph.incremental) && renderRevision!==revision){
   const requestedFolder=folder;
   const fetchStarted=performance.now();
   const response=await fetch(`/runs/${folder}/${local?.asset||(textured?graph.textured:surface?graph.surface:graph.cloud)}`,{cache:'no-store'});
   if(!response.ok)throw new Error('三维数据更新中，正在重试');
   const bytes=await response.arrayBuffer();
   if(requestedFolder!==folder)return;
   clearCloud();
   let geometry=null;
   if(textured){
    cloud=await photoMesh(bytes);
   }else{
    geometry=new PLYLoader().parse(bytes);
    cloud=surface?new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide})):
       new THREE.Points(geometry,new THREE.PointsMaterial({vertexColors:true,size:.035,sizeAttenuation:true}));
   }
   scene.add(cloud);
   dirty=true;
   const bounds=new THREE.Box3().setFromObject(cloud);bounds.getCenter(center);extent=bounds.getSize(new THREE.Vector3()).length();
   if(!firstPose){firstPose=new THREE.Matrix4().set(...(local?state.local_first_camera:graph.first_camera));front();}
   revision=renderRevision;
   document.querySelector('#map').textContent=local?`独立片段 ${local.group}.${local.section} · 房间位置待核对 · ${local.points.toLocaleString()} 点`:textured?'已观测表面 · 原生照片贴图':surface?`融合表面 · ${(geometry.index.count/3).toLocaleString()} 个三角面`:
      `已建表面 ${graph.points.toLocaleString()} 点 · ${graph.nodes} 个机位 · 第 ${graph.revision} 次更新`;
   renderer.render(scene,camera);
   renderer.getContext().finish();
   if(!local)await post('/viewed',{folder,revision:graph.revision,display_mode:modeSelect.value,source_frame:graph.frame,capture_wall_s:graph.capture_wall_s,
      published_wall_s:graph.published_wall_s,fetch_and_render_ms:performance.now()-fetchStarted});
  }
  const download=document.querySelector('#download');
  download.hidden=state.phase!=='finished'||!graph;
  if(!download.hidden){download.href=`/runs/${folder}/${local?.asset||(textured?graph.textured:surface?'surface.ply':'final.ply')}`;download.download=folder+'-'+download.href.split('/').pop();download.textContent=local?'下载独立片段':textured?'下载贴图模型':surface?'下载融合表面':'下载已保存点云';}
 }catch(error){showError(error);}
 finally{setTimeout(update,350);}
}
function draw(){
 const width=canvas.clientWidth,height=canvas.clientHeight;
 if(width>0&&height>0&&(width!==lastW||height!==lastH)){
  lastW=width;lastH=height;renderer.setSize(width,height,false);camera.aspect=width/height;camera.updateProjectionMatrix();controls.handleResize();dirty=true;
 }
 controls.update();if(dirty){renderer.render(scene,camera);dirty=false;}requestAnimationFrame(draw);
}
draw();update();
