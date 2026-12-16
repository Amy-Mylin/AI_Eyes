import { Viewer, SceneFormat, SceneRevealMode, RenderMode } from '../gpu_view/node_modules/@mkkellogg/gaussian-splats-3d/build/gaussian-splats-3d.module.js';
import { gunzipSync } from '../gpu_view/node_modules/three/examples/jsm/libs/fflate.module.js';

// 高斯模型沿重建机位查看，复用校园的渲染器。关闭后由校园相机继续绘制。
window.openCampusSplat = async function({T,renderer,stage}, data, signal, onLook) {
  const intrinsic = data.camera;
  const fov = T.MathUtils.radToDeg(2*Math.atan(intrinsic.height/(2*intrinsic.fy)));
  const camera = new T.PerspectiveCamera(fov,1,.005,3000);
  const viewer = new Viewer({renderer,camera,useBuiltInControls:false,selfDrivenMode:false,
    sharedMemoryForWorkers:false,gpuAcceleratedSort:false,integerBasedSort:false,
    sphericalHarmonicsDegree:1,renderMode:RenderMode.OnChange,sceneRevealMode:SceneRevealMode.Instant});
  const matrix = new T.Matrix4().set(...data.basis[0],0,...data.basis[1],0,...data.basis[2],0,0,0,0,1);
  const rotation = new T.Quaternion().setFromRotationMatrix(matrix);
  let url,iteration=0,frame=null,drag=null,yaw=0,pitch=0,dirty=true;
  let disposed=false, release;
  const canvas=renderer.domElement;

  function pose(){
    if(!frame?.position){onLook?.(null);return;}
    const up=new T.Vector3(...frame.up).normalize();
    const forward=new T.Vector3(...frame.forward).normalize().applyAxisAngle(up,yaw);
    const right=new T.Vector3().crossVectors(forward,up).normalize();
    forward.applyAxisAngle(right,pitch);
    onLook?.(forward);
    camera.position.fromArray(frame.position);camera.up.copy(up);camera.lookAt(forward.add(camera.position));
    camera.aspect=stage.clientWidth/Math.max(1,stage.clientHeight);
    camera.updateProjectionMatrix();camera.updateMatrixWorld();dirty=true;
  }
  function loop(){
    if(disposed||signal.aborted)return;
    if(!document.hidden && frame?.position){
      if(Math.abs(camera.aspect-stage.clientWidth/Math.max(1,stage.clientHeight))>.001)pose();
      viewer.update();
      if(dirty||viewer.shouldRender()){viewer.render();dirty=false;}
    }
    iteration=requestAnimationFrame(loop);
  }
  function dispose(){
    if(!release){
      disposed=true;cancelAnimationFrame(iteration);release=viewer.dispose();
    }
    return release;
  }
  try{
    const zipped=Uint8Array.from(atob(data.splats),c=>c.charCodeAt(0));
    const bytes=typeof DecompressionStream==='function'
      ? await new Response(new Blob([zipped]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
      : gunzipSync(zipped);
    if(signal.aborted)throw new DOMException('已关闭','AbortError');
    url=URL.createObjectURL(new Blob([bytes]));
    await viewer.addSplatScene(url,{format:SceneFormat.KSplat,position:data.translation,rotation:rotation.toArray(),
      progressiveLoad:false,showLoadingUI:false,splatAlphaRemovalThreshold:1});
    if(signal.aborted)throw new DOMException('已关闭','AbortError');
    signal.addEventListener('abort',dispose,{once:true});
    canvas.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);},{signal});
    canvas.addEventListener('pointermove',e=>{
      if(!drag)return;
      yaw-=(e.clientX-drag[0])*.004;pitch=Math.max(-1.25,Math.min(1.25,pitch+(e.clientY-drag[1])*.004));
      drag=[e.clientX,e.clientY];pose();
    },{signal});
    for(const name of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(name,()=>{drag=null;},{signal});
    canvas.addEventListener('wheel',e=>{e.preventDefault();camera.fov=Math.max(25,Math.min(90,camera.fov+Math.sign(e.deltaY)*3));pose();},
      {passive:false,signal});
    loop();
    return {show(value){frame=value;yaw=0;pitch=0;pose();},dispose};
  }catch(error){await dispose();throw error;}
  finally{if(url)URL.revokeObjectURL(url);}
};
