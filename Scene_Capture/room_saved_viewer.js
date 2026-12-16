import * as THREE from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/three/build/three.module.js';
import {OrbitControls} from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/three/examples/jsm/controls/OrbitControls.js';
import {Viewer,SceneFormat,SceneRevealMode,RenderMode} from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/@mkkellogg/gaussian-splats-3d/build/gaussian-splats-3d.module.js';
(async()=>{
 const canvas=document.querySelector('canvas');
 const renderer=new THREE.WebGLRenderer({canvas,antialias:false,powerPreference:'high-performance',preserveDrawingBuffer:true});
 const camera=new THREE.PerspectiveCamera(47,1,.015,100);camera.up.set(0,-1,0);
 const controls=new OrbitControls(camera,canvas);controls.minDistance=.03;controls.maxDistance=30;
 function resize(){renderer.setSize(canvas.clientWidth,canvas.clientHeight,false);camera.aspect=canvas.clientWidth/canvas.clientHeight;camera.updateProjectionMatrix();}
 const view=JSON.parse(document.querySelector('#info').textContent);
 function front(){
  camera.position.set(view[0][3],view[1][3],view[2][3]);camera.up.set(-view[0][1],-view[1][1],-view[2][1]);
  controls.target.set(view[0][3]+1.5*view[0][2],view[1][3]+1.5*view[1][2],view[2][3]+1.5*view[2][2]);controls.update();
 }
 front();resize();camera.updateMatrixWorld(true);window.addEventListener('resize',resize);
 document.querySelector('#front').onclick=front;
 document.querySelector('#overview').onclick=()=>{camera.position.set(-1.6,-2.4,-2.2);controls.target.set(0,0,1.5);controls.update();};
 const viewer=new Viewer({renderer,camera,useBuiltInControls:false,selfDrivenMode:false,sharedMemoryForWorkers:false,gpuAcceleratedSort:false,integerBasedSort:false,sphericalHarmonicsDegree:1,sceneRevealMode:SceneRevealMode.Instant,renderMode:RenderMode.Always});
 const bytes=Uint8Array.from(atob(document.querySelector('#data').textContent),v=>v.charCodeAt(0));
 const url=URL.createObjectURL(new Blob([bytes]));
 try{await viewer.addSplatScene(url,{format:SceneFormat.Ply,showLoadingUI:false,progressiveLoad:false,splatAlphaRemovalThreshold:1});}finally{URL.revokeObjectURL(url);}
 front();
 camera.updateMatrixWorld(true);
 await viewer.runSplatSort(true);
 document.querySelector('#state').textContent='左键旋转，右键平移，滚轮缩放。';
 function draw(){controls.update();viewer.update();viewer.render();requestAnimationFrame(draw);}draw();
 window.room={viewer,renderer,camera,controls};
})().catch(error=>document.querySelector('#state').textContent='加载失败 '+error.message);
