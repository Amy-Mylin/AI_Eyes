import * as THREE from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/three/build/three.module.js';
import {OrbitControls} from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/three/examples/jsm/controls/OrbitControls.js';
import {Viewer,SceneFormat,SceneRevealMode,RenderMode} from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/@mkkellogg/gaussian-splats-3d/build/gaussian-splats-3d.module.js';
const canvas=document.querySelector('canvas'),renderer=new THREE.WebGLRenderer({canvas,antialias:false,powerPreference:'high-performance',preserveDrawingBuffer:true});
const camera=new THREE.PerspectiveCamera(44,1,.02,100),controls=new OrbitControls(camera,canvas);controls.enableDamping=true;controls.minDistance=.05;controls.maxDistance=45;
const viewer=new Viewer({renderer,camera,useBuiltInControls:false,selfDrivenMode:false,sharedMemoryForWorkers:false,gpuAcceleratedSort:false,integerBasedSort:false,sphericalHarmonicsDegree:1,sceneRevealMode:SceneRevealMode.Instant,renderMode:RenderMode.Always});
const requested=new URLSearchParams(location.search).get('model')||'gaussian_ba';
const kind=/^(gaussian_ba|surface_gaussian|data\/[A-Za-z0-9_-]+\/gaussian)$/.test(requested)?requested:'gaussian_ba';
const data=await (await fetch(kind+'/model.json')).json();const pose=new THREE.Matrix4().set(...data.first_camera.flat());camera.up.set(0,-1,0).transformDirection(pose);
let loaded=false;
function front(){camera.position.setFromMatrixPosition(pose);controls.target.copy(camera.position).addScaledVector(new THREE.Vector3(0,0,1).transformDirection(pose),3);camera.lookAt(controls.target);controls.update();camera.updateMatrixWorld(true);if(loaded)viewer.runSplatSort(true);}
document.querySelector('#front').onclick=front;
document.querySelector('#full').onclick=()=>{const center=new THREE.Vector3(...data.center);camera.position.copy(center).addScaledVector(new THREE.Vector3(0,-.3,-1).transformDirection(pose),data.extent*.75);controls.target.copy(center);camera.lookAt(center);controls.update();camera.updateMatrixWorld(true);viewer.runSplatSort(true);};
function resize(){renderer.setSize(canvas.clientWidth,canvas.clientHeight,false);camera.aspect=canvas.clientWidth/canvas.clientHeight;camera.updateProjectionMatrix();}resize();window.addEventListener('resize',resize);
await viewer.addSplatScene(kind+'/scene.ply',{format:SceneFormat.Ply,showLoadingUI:false,progressiveLoad:false,splatAlphaRemovalThreshold:1});front();await viewer.runSplatSort(true);loaded=true;
document.querySelector('#status').textContent=data.mode==='fixed_surface'?`深度表面高斯（几何固定） · ${data.mapped_frames}帧连续机位 · ${data.fused_frames}帧深度融合 · ${data.gaussians.toLocaleString()}个高斯。已有录像离线重建，固定已重建表面；未作尺寸验收。`:`连续位姿高斯 · ${data.used_keyframes}/${data.source_keyframes}个原生720p输入视角 · ${data.gaussians.toLocaleString()}个高斯 · ${data.steps}步。已有录像离线重建；几何仍有误差，不作尺寸标注依据。`;
function draw(){controls.update();viewer.update();viewer.render();requestAnimationFrame(draw);}draw();
