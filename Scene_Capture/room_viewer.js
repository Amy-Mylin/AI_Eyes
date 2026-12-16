import * as THREE from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/three/build/three.module.js';
import {OrbitControls} from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/three/examples/jsm/controls/OrbitControls.js';
import {Viewer,SceneFormat,SceneRevealMode,RenderMode} from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/@mkkellogg/gaussian-splats-3d/build/gaussian-splats-3d.module.js';
const base=location.pathname.replace(/\/viewer$/,'');
let selection=new URLSearchParams(location.search).get('region')||(new URLSearchParams(location.search).get('quality')==='refined'?'refined':'live');
const canvas=document.querySelector('canvas');
const renderer=new THREE.WebGLRenderer({canvas,antialias:false,powerPreference:'high-performance',preserveDrawingBuffer:true});
const camera=new THREE.PerspectiveCamera(47,1,.015,80);camera.up.set(0,-1,0);
const controls=new OrbitControls(camera,canvas);controls.minDistance=.03;controls.maxDistance=25;
const viewer=new Viewer({renderer,camera,useBuiltInControls:false,selfDrivenMode:false,sharedMemoryForWorkers:false,gpuAcceleratedSort:false,integerBasedSort:false,sphericalHarmonicsDegree:1,sceneRevealMode:SceneRevealMode.Instant,renderMode:RenderMode.Always});
let version=0,epoch=null,loaded=false,updating=false,boundCapture=null,viewPose=null;
let menuSignature='';
const region=document.querySelector('#region');
if(region)region.onchange=()=>{selection=region.value;version=0;epoch=null;};
function resize(){renderer.setSize(canvas.clientWidth,canvas.clientHeight,false);camera.aspect=canvas.clientWidth/canvas.clientHeight;camera.updateProjectionMatrix();}
function front(){
 if(viewPose){
  const p=viewPose;camera.position.set(p[0][3],p[1][3],p[2][3]);camera.up.set(-p[0][1],-p[1][1],-p[2][1]);
  controls.target.set(p[0][3]+1.5*p[0][2],p[1][3]+1.5*p[1][2],p[2][3]+1.5*p[2][2]);
 }else{camera.position.set(0,0,0);camera.up.set(0,-1,0);controls.target.set(0,0,1.5);}
 camera.lookAt(controls.target);controls.update();
}
async function removeScene(){
 const uniforms=viewer.splatMesh?.material?.uniforms||{};
 const textures=new Set(Object.values(uniforms).map(uniform=>uniform.value).filter(value=>value?.isTexture));
 await viewer.removeSplatScene(0,false);
 // 渲染库的空占位纹理只保存在uniform，显式释放可避免连续重载时累积。
 for(const texture of textures)texture.dispose();
 renderer.renderLists.dispose();
}
resize();front();window.addEventListener('resize',resize);document.querySelector('#front').onclick=front;
function draw(){controls.update();if(!updating){viewer.update();viewer.render();}requestAnimationFrame(draw);}draw();
async function poll(){
 try{
  const status=await(await fetch(base+'/state')).json();
  if(boundCapture!==null&&boundCapture!==status.folder){
   if(loaded){await removeScene();loaded=false;}
   version=0;epoch=null;
  }
  boundCapture=status.folder;
  const coverage=await(await fetch(base+'/coverage')).json();
  const signature=JSON.stringify([coverage.capture_id,coverage.items]);
  if(region&&signature!==menuSignature){
   region.replaceChildren(new Option('实时房间模型','live'),new Option('电脑精修模型','refined'));
   for(const item of coverage.items)region.add(new Option(item.label,item.key));
   if(![...region.options].some(option=>option.value===selection)){selection='live';version=0;epoch=null;}
   region.value=selection;menuSignature=signature;
  }
  const refined=selection==='refined',scoped=selection!=='live'&&!refined;
  const endpoint=scoped?'/coverage-model?key='+encodeURIComponent(selection):(refined?'/refined-state':'/model-state');
  const r=await fetch(base+endpoint);if(!r.ok)throw Error(refined?'精修模型尚未完成':'等待首个可用三维模型');
  const state=await r.json();
  viewPose=state.view_pose||(refined?status.refinement?.view_pose:null)||null;
  if(state.capture_id&&state.capture_id!==boundCapture)throw Error('正在切换采集记录');
  if(state.revision!==version){
   const response=await fetch(base+(scoped?'/coverage-bytes?key='+encodeURIComponent(selection)+'&rev=':'/model?rev=')+state.revision);
   if(!response.ok)throw Error('模型正在更新，稍后自动重试');
   const data=await response.blob();
   const url=URL.createObjectURL(data);
   updating=true;
   try{
    // 先准备好快照，再替换场景；相机位置和用户旋转视角持续保留。
    if(loaded){await removeScene();loaded=false;}
    await viewer.addSplatScene(url,{format:state.format==='splat'?SceneFormat.Splat:SceneFormat.Ply,showLoadingUI:false,progressiveLoad:false,splatAlphaRemovalThreshold:1});
    if(epoch!==state.root){front();epoch=state.root;}
    camera.updateMatrixWorld(true);
    await viewer.runSplatSort(true);
    loaded=true;version=state.revision;
   }finally{updating=false;URL.revokeObjectURL(url);}
  }
  const kind=state.label||(refined?'电脑精修模型':state.scope==='verified_asset'?'已保存的回接房间':'当前局部模型');
  const coverageText=refined&&state.coverage?' · 采用 '+state.coverage.used_keyframes+'/'+state.coverage.saved_keyframes+' 张快照关键帧':'';
  const referenceText=scoped?'':' · 房间参考 '+(state.reference_label||state.root);
  document.querySelector('#status').textContent=kind+coverageText+referenceText+' · '+state.gaussians.toLocaleString()+' 个高斯 · 观测于 '+new Date(state.observed_ms).toLocaleTimeString()+' · '+status.label;
 }catch(e){document.querySelector('#status').textContent=String(e.message);}
 setTimeout(poll,600);
}
poll();window.room={viewer,renderer,camera,controls,get revision(){return version;},get updating(){return updating;}};
