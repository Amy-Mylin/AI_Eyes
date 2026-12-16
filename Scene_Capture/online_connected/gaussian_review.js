import * as THREE from '../gpu_view/node_modules/three/build/three.module.js';
import {OrbitControls} from '../gpu_view/node_modules/three/examples/jsm/controls/OrbitControls.js';
import {Viewer,SceneFormat,SceneRevealMode,RenderMode} from '../gpu_view/node_modules/@mkkellogg/gaussian-splats-3d/build/gaussian-splats-3d.module.js';

const ui=id=>document.getElementById(id);
async function start(){
 const opened=performance.now();
 const id=new URLSearchParams(location.search).get('id')||'';
 if(!/^[0-9]{8}_[0-9]{6}_(live|paced_replay|pc_refined)_[0-9a-f]{8}$/.test(id))throw new Error('请从已存记录选择高斯模型');
 const api='/notebook/'+id+'/';
 ui('back').href='routes.html?id='+id;
 const response=await fetch(api+'gaussian-info');if(!response.ok)throw new Error('这次扫描尚无电脑精修高斯');
 const info=await response.json(),canvas=document.querySelector('.view');
 const renderer=new THREE.WebGLRenderer({canvas,powerPreference:'high-performance',antialias:false,preserveDrawingBuffer:true});
 renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));
 const camera=new THREE.PerspectiveCamera(info.vertical_fov_deg,1,.025,120);
 const controls=new OrbitControls(camera,canvas);
 controls.enableDamping=true;controls.dampingFactor=.28;controls.rotateSpeed=.23;controls.panSpeed=.32;controls.zoomSpeed=.4;
 controls.minDistance=.045;controls.maxDistance=60;
 const splats=new Viewer({renderer,camera,useBuiltInControls:false,selfDrivenMode:false,sharedMemoryForWorkers:false,
      gpuAcceleratedSort:false,integerBasedSort:false,sphericalHarmonicsDegree:1,sceneRevealMode:SceneRevealMode.Instant,renderMode:RenderMode.OnChange});
 let loaded=false,activeUntil=performance.now()+450,pendingSort=false,lastWidth=0,lastHeight=0;
 const wake=()=>{activeUntil=performance.now()+450;};
 controls.addEventListener('change',wake);
 function view(){
  wake();
  const row=info.views[Number(ui('views').value)||0],pose=new THREE.Matrix4().set(...row.pose);
  camera.up.set(0,-1,0).transformDirection(pose);camera.position.setFromMatrixPosition(pose);
  controls.target.copy(camera.position).addScaledVector(new THREE.Vector3(0,0,1).transformDirection(pose),1.8);
  controls.update();camera.updateMatrixWorld(true);
  ui('source').src=api+'gaussian-photo/'+row.frame+'.jpg';
  if(loaded)splats.runSplatSort(true);
 }
 for(const [i,row] of info.views.entries())ui('views').add(new Option(row.label+' · 帧 '+row.frame,String(i)));
 ui('front').onclick=view;ui('views').onchange=view;
 ui('reference').onchange=()=>{document.querySelector('figure').hidden=!ui('reference').checked;};
 ui('full').onclick=()=>{
  wake();
  controls.target.fromArray(info.center);camera.up.set(0,0,1);
  camera.position.copy(controls.target).addScaledVector(new THREE.Vector3(-.85,-.65,.55).normalize(),info.extent*.80);
  controls.update();camera.updateMatrixWorld(true);if(loaded)splats.runSplatSort(true);
 };
 function resize(){const w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h||(w===lastWidth&&h===lastHeight))return;
  lastWidth=w;lastHeight=h;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();wake();}
 resize();new ResizeObserver(resize).observe(canvas);view();
 ui('download').href=api+'gaussian.ply';ui('download').download=id+'-gaussian.ply';ui('download').hidden=false;
 await splats.addSplatScene(api+'gaussian.ply',{format:SceneFormat.Ply,showLoadingUI:false,progressiveLoad:false,splatAlphaRemovalThreshold:1});
 loaded=true;view();await splats.runSplatSort(true);
 splats.update();splats.render();renderer.getContext().finish();
 const loadSeconds=((performance.now()-opened)/1000).toFixed(1);
 ui('status').textContent=info.gaussians.toLocaleString()+' 个高斯 · '+info.views_used+' 个实拍机位 · 电脑采后训练 · 本次加载 '+loadSeconds+' 秒 · 拖动旋转，右键平移，滚轮缩放';
 const diagnostics=new URLSearchParams(location.search).has('renderStats');
 function render(){
  controls.update();
  if(performance.now()<activeUntil||pendingSort||splats.sortRunning){
   splats.update();splats.render();pendingSort=!!splats.sortRunning;
  }
  if(diagnostics&&canvas.dataset.draws!==String(renderer.info.render.frame))canvas.dataset.draws=String(renderer.info.render.frame);
  requestAnimationFrame(render);
 }
 render();
}
start().catch(error=>{ui('status').textContent=error.message;});
