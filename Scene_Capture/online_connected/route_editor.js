import * as THREE from '../gpu_view/node_modules/three/build/three.module.js';
import {TrackballControls} from '../gpu_view/node_modules/three/examples/jsm/controls/TrackballControls.js';
import {PLYLoader} from '../gpu_view/node_modules/three/examples/jsm/loaders/PLYLoader.js';
import {photoMesh} from './display_model.js';

const element=id=>document.getElementById(id);
const canvas=document.querySelector('.view3d');
let dirty=true,lastW=0,lastH=0;
const renderer=new THREE.WebGLRenderer({canvas,antialias:true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio,1.5));
renderer.setClearColor('#10222a');
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(55,1,.02,150);
camera.up.set(0,0,1);
const controls=new TrackballControls(camera,canvas);
// 路线复查也可翻到模型背面和下方，停止拖动后立即停稳。
controls.staticMoving=true;
controls.rotateSpeed=.8;
controls.panSpeed=.35;
controls.zoomSpeed=.4;
controls.addEventListener('change',()=>{dirty=true;});
const model=new THREE.Group(),paths=new THREE.Group(),labels=new THREE.Group();
const gaze=new THREE.ArrowHelper(new THREE.Vector3(1,0,0),new THREE.Vector3(),.35,0xf6ce65,.09,.055);
const travel=new THREE.ArrowHelper(new THREE.Vector3(1,0,0),new THREE.Vector3(),.47,0x64aeff,.12,.065);
for(const arrow of [gaze,travel])for(const item of arrow.children){item.material.depthTest=false;item.renderOrder=6;}
const selected=new THREE.Mesh(new THREE.SphereGeometry(.065,12,10),new THREE.MeshBasicMaterial({color:0xff924f,depthTest:false}));
selected.renderOrder=4;
scene.add(model,paths,labels,selected,gaze,travel);
let pack=null,session='',generation=0,editing=null,repeating=false,pixels=[],center=new THREE.Vector3(),extent=3;
let imageReady=false,modelRequest=0,viewRevision=0,playTimer=null,followingGap=false,reviewing=null;
let readOnly=false;
const api=(operation)=>'/notebook/'+session+'/'+operation;
const when=t=>t.toFixed(1)+'秒';
function option(label,value){return new Option(label,String(value));}
function message(text){element('notice').textContent=text;}
async function read(url,options={}){
 const response=await fetch(url,options);
 const value=await response.json();
 if(!response.ok)throw new Error(value.error||'操作失败');
 return value;
}
function clear(group){
 dirty=true;
 group.traverse(item=>{
  item.geometry?.dispose();
  for(const m of (Array.isArray(item.material)?item.material:[item.material])){m?.map?.dispose();m?.dispose();}
 });
 group.clear();
}
function line(points,color){
 const obj=new THREE.Line(new THREE.BufferGeometry().setFromPoints(points.map(p=>new THREE.Vector3(...p))),
   new THREE.LineBasicMaterial({color,depthTest:false}));
 obj.renderOrder=3;return obj;
}
function tag(position,text,color){
 const c=document.createElement('canvas');c.width=384;c.height=64;
 const ctx=c.getContext('2d');
 ctx.fillStyle='#12272fe6';ctx.fillRect(0,0,384,64);ctx.fillStyle=color;
 ctx.font='28px system-ui';ctx.textBaseline='middle';ctx.fillText(text,9,32,365);
 const texture=new THREE.CanvasTexture(c);texture.colorSpace=THREE.SRGBColorSpace;
 const material=new THREE.SpriteMaterial({map:texture,depthTest:false,sizeAttenuation:false});
 const sprite=new THREE.Sprite(material);sprite.center.set(0,.08);sprite.position.fromArray(position);
 sprite.scale.set(.19,.032,1);sprite.renderOrder=5;return sprite;
}
function setView(top){
 const direction=top?new THREE.Vector3(.0001,0,1):new THREE.Vector3(-.85,-.6,.65).normalize();
 camera.up.set(0,0,1);controls.target.copy(center);camera.position.copy(center).addScaledVector(direction,Math.max(1.2,extent*.85));controls.update();
}
controls.addEventListener('start',()=>{viewRevision++;});
element('overview').onclick=()=>{viewRevision++;setView(false);};
element('top').onclick=()=>{viewRevision++;setView(true);};
element('recordedView').onclick=()=>{
 if(!pack||fragmentSelected())return;
 const frame=element('kind').value==='waypoint'?node()?.frame:Number(element('frame').value);
 const pose=timeline().find(p=>p.frame===frame);
 if(!pose)return;
 viewRevision++;
 camera.up.fromArray(pose.up||[0,0,1]);
 camera.position.fromArray(pose.xyz_m);
 controls.target.copy(camera.position).addScaledVector(new THREE.Vector3(...pose.look),2);
 controls.update();element('assetNote').textContent='从原帧 '+pose.frame+' 的相机位置和方向查看';
};
element('showmodel').onchange=()=>{model.visible=element('showmodel').checked;dirty=true;};
element('showroute').onchange=()=>{paths.visible=element('showroute').checked&&!fragmentSelected();updateNode();};
function fragmentSelected(){return /^(local|review)-/.test(element('asset').value);}

async function loadAsset(){
 const request=++modelRequest,viewAtStart=viewRevision,data=pack,filename=element('asset').value,local=fragmentSelected();
 clear(model);paths.visible=element('showroute').checked&&!local;labels.visible=!local;updateNode();
 element('showroute').disabled=local;element('recordedView').disabled=local;element('playRoute').disabled=local||!data;const download=element('assetDownload');
 download.hidden=!filename;element('assetNote').textContent=local?'独立坐标中的实拍片段，房间位置待核对。':'';
 if(!filename||!data)return;
 const url=api(filename);download.href=url;download.download=session+'-'+filename;
 const response=await fetch(url);if(!response.ok)throw new Error('三维文件暂时无法打开');
 const bytes=await response.arrayBuffer();
 if(request!==modelRequest||data!==pack)return;
 let asset;
 if(filename.endsWith('.glb'))asset=await photoMesh(bytes);
 else{
  const geom=new PLYLoader().parse(bytes);
  asset=filename==='surface.ply'?new THREE.Mesh(geom,new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide})):
   new THREE.Points(geom,new THREE.PointsMaterial({vertexColors:true,size:.035}));
 }
 if(request!==modelRequest||data!==pack){const stale=new THREE.Group();stale.add(asset);clear(stale);return;}
 model.add(asset);
 dirty=true;
 const box=new THREE.Box3().setFromObject(asset);
 if(!local)for(const p of data.route.points)box.expandByPoint(new THREE.Vector3(...p.xyz_m));
 if(!box.isEmpty()){box.getCenter(center);extent=box.getSize(new THREE.Vector3()).length();if(viewAtStart===viewRevision)setView(false);}
}
element('asset').onchange=()=>{stopPlayback();loadAsset().catch(e=>message(e.message));};
function plotRoute(){
 clear(paths);
 const segments=new Map();
 for(const pt of timeline()){
  const part=pt.trace_segment??pt.segment;
  if(!segments.has(part))segments.set(part,[]);
  segments.get(part).push(pt.xyz_m);
 }
 for(const points of segments.values()){
  if(points.length>=2)paths.add(line(points,0x79eddf));
  const dots=new THREE.Points(new THREE.BufferGeometry().setFromPoints(points.map(p=>new THREE.Vector3(...p))),
   new THREE.PointsMaterial({size:3.4,sizeAttenuation:false,color:0x99ffee,depthTest:false}));dots.renderOrder=3;paths.add(dots);
 }
 const reviewed=pack.route.reviewed_points||[];
 if(reviewed.length){
  const geometry=new THREE.BufferGeometry().setFromPoints(reviewed.map(p=>new THREE.Vector3(...p.xyz_m)));
  const recovered=new THREE.Points(geometry,new THREE.PointsMaterial({size:4.5,sizeAttenuation:false,color:0xd698ff,depthTest:false}));
  recovered.renderOrder=4;paths.add(recovered);
 }
}
const timeline=()=>pack?.route.observed_track||pack?.route.points||[];
const node=()=>timeline()[Number(element('node').value)];
function updateNode(){
 dirty=true;
 const point=node();selected.visible=!!point&&element('kind').value==='waypoint'&&paths.visible;
 gaze.visible=selected.visible;travel.visible=selected.visible&&!!point?.travel_direction;
 if(!point)return;
 selected.position.fromArray(point.xyz_m);
 gaze.position.copy(selected.position);gaze.setDirection(new THREE.Vector3(...point.look).normalize());
 if(travel.visible){travel.position.copy(selected.position);travel.setDirection(new THREE.Vector3(...point.travel_direction).normalize());}
 element('nodeinfo').textContent='第 '+((point.trace_segment??point.segment)+1)+' 段 · '+when(point.elapsed_s)+' · 原帧 '+point.frame+' · '+(point.movement||'位移依据不足');
}
function stopPlayback(text=''){
 clearTimeout(playTimer);playTimer=null;followingGap=false;
 element('playRoute').textContent='回看这段路线';element('playInfo').textContent=text;
}
element('node').oninput=()=>{stopPlayback();updateNode();};
element('playRoute').onclick=()=>{
 if(playTimer!==null){stopPlayback('已暂停');return;}
 if(!pack?.route.points.length||fragmentSelected())return;
 const slider=element('node'),points=timeline();
 if(Number(slider.value)>=points.length-1)slider.value=0;
 else if(followingGap)slider.value=Number(slider.value)+1;
 followingGap=false;
 element('showroute').checked=true;paths.visible=true;
 if(element('kind').value!=='waypoint'){resetEditor();element('kind').value='waypoint';showFields();}
 function advance(){
  updateNode();const i=Number(slider.value),p=points[i],next=points[i+1];
  if(!next){stopPlayback('已到这次记录的末端');return;}
  if((p.trace_segment??p.segment)!==(next.trace_segment??next.segment)){
   stopPlayback('记录在此中断，下一段从 '+when(next.elapsed_s)+' 开始');followingGap=true;
   element('playRoute').textContent='回看下一段';return;
  }
  element('playRoute').textContent='暂停回看';element('playInfo').textContent=when(p.elapsed_s);
  playTimer=setTimeout(()=>{slider.value=i+1;advance();},Math.max(10,1000*(next.stamp_s-p.stamp_s)));
 }
 advance();
};
// 在模型中就近选择屏幕上的已知轨迹点，不把点击空白处当作行走坐标。
let pointerDown=null;
canvas.addEventListener('pointerdown',event=>{pointerDown=[event.clientX,event.clientY];});
canvas.addEventListener('pointerup',event=>{
 if(!pointerDown||!pack||!paths.visible||event.button!==0||element('kind').value!=='waypoint')return;
 if(Math.hypot(event.clientX-pointerDown[0],event.clientY-pointerDown[1])>4)return;
 const rect=canvas.getBoundingClientRect();let best=14,choice=-1;
 timeline().forEach((p,index)=>{
  const v=new THREE.Vector3(...p.xyz_m).project(camera);if(v.z>1||v.z< -1)return;
  const distance=Math.hypot(rect.left+(v.x+1)*rect.width/2-event.clientX,rect.top+(1-v.y)*rect.height/2-event.clientY);
  if(distance<best){best=distance;choice=index;}
 });
 if(choice>=0){stopPlayback();element('node').value=choice;updateNode();}
});
function allNotes(){
 clear(labels);const container=element('items');container.replaceChildren();
 for(const item of [...pack.annotations.items].sort((a,b)=>a.stamp_s-b.stamp_s)){
  const div=document.createElement('div');div.className='item';
  const title=document.createElement('span');
  let value=item.kind==='waypoint'?(item.role||'地标')+' · '+item.name:item.name;
  if(item.kind==='spacing'){
   value+=(item.section?' · 指定断面宽度 ':' · 端点距离 ')+(item.distance_m*100).toFixed(1)+' cm';
   if(item.section)value+=' · 横向基准外偏差 '+(item.section.off_axis_m*100).toFixed(1)+' cm';
   value+=item.tape_cm==null?' · 待尺量':' · 尺量 '+item.tape_cm+' cm · 差 '+item.abs_error_cm.toFixed(1)+' cm';
   for(const check of item.crossviews||[])value+=' · 帧 '+check.frame+' 复测 '+(check.distance_m*100).toFixed(1)+' cm（两次长度差 '+check.difference_cm.toFixed(1)+' cm，两组端点最大偏差 '+check.max_endpoint_difference_cm.toFixed(1)+' cm）';
   const pts=item.endpoints.map(p=>p.xyz_m);labels.add(line(pts,0xffbd75));
   labels.add(tag(pts[0],item.name+' '+(item.distance_m*100).toFixed(1)+' cm','#ffca8e'));
  }else{
   labels.add(tag(item.kind==='waypoint'?item.xyz_m:item.endpoints[0].xyz_m,item.name,'#a5f0e8'));
  }
  title.textContent=value;div.append(title);
  const modify=document.createElement('button');modify.textContent=readOnly?'查看':'修改';modify.onclick=()=>editItem(item);
  const remove=document.createElement('button');remove.textContent='删除';remove.onclick=async()=>{
   try{await change({action:'delete',id:item.id});resetEditor();message('已删除 '+item.name);}
   catch(error){message(error.message);}
  };
  div.append(modify,remove);
  if(readOnly)remove.hidden=true;
  if(item.kind==='spacing' && pack.photos.length>=2 && !readOnly){
   const repeat=document.createElement('button');repeat.textContent='换视角复测';
   repeat.onclick=()=>{
    editItem(item);repeating=true;pixels=[];element('name').disabled=true;element('tapeBox').hidden=true;
    element('editHeading').textContent='换视角复测';element('frame').value=pack.photos.find(p=>p.frame!==item.frame).frame;
    loadImage();message('请对照原物品，在另一个视角选择同一对端点。');
   };
   div.append(repeat);
  }
  container.append(div);
 }
 if(!pack.annotations.items.length)container.textContent='此记录尚无人工标注。';
 proposalList();
}
function proposalList(){
 const box=element('proposals');box.replaceChildren();
 const proposals=pack.object_proposals||[],reviews=pack.annotations.candidate_reviews||{};
 element('proposalBox').hidden=!proposals.some(v=>reviews[v.id]!=='accepted');
 for(const item of proposals){
  if(reviews[item.id]==='accepted')continue;
  const row=document.createElement('div');row.className='item';
  const name=document.createElement('span');name.textContent=item.name+' · '+item.evidence_frames.length+' 个视角 · 原帧 '+item.frame;row.append(name);
  if(reviews[item.id]!=='dismissed'){
   const inspect=document.createElement('button');inspect.textContent=readOnly?'查看原图':'看图与修改';inspect.onclick=()=>{
    resetEditor();reviewing=item;candidateFields(item);message(readOnly?'绿色轮廓是模型建议，圆点有原深度依据。':'核对轮廓和实拍端点，可改名称或重新选点。');
   };row.append(inspect);
  }
  const skip=document.createElement('button');const ignored=reviews[item.id]==='dismissed';skip.textContent=ignored?'恢复候选':'忽略';
  skip.hidden=readOnly;
  skip.onclick=async()=>{try{await change({action:ignored?'restore_candidate':'dismiss_candidate',candidate_id:item.id});
    if(reviewing?.id===item.id)resetEditor();message(ignored?'已恢复待核对建议':'已忽略这一条建议');}catch(e){message(e.message);}};
  row.append(skip);box.append(row);
 }
}
function candidateFields(item){
 stopPlayback();element('kind').value='object';element('kind').disabled=true;element('editHeading').textContent='核对物品建议';
 element('name').value=item.name;element('frame').value=String(item.frame);pixels=[[...item.pixel]];
 element('save').textContent='确认并保存物品';element('cancel').hidden=false;showFields();
 if(!element('frame').value){pixels=[];message('该建议的原片已不可用');}
}
function drawPixels(){
 const svg=element('pixels');svg.replaceChildren();const image=element('photo');
 if(!imageReady)return;
 svg.setAttribute('viewBox',`0 0 ${image.naturalWidth} ${image.naturalHeight}`);
 const ns='http://www.w3.org/2000/svg';
 if(reviewing&&String(reviewing.frame)===element('frame').value){
  const mask=document.createElementNS(ns,'polygon');mask.setAttribute('points',reviewing.polygon.map(p=>p.join(',')).join(' '));
  mask.setAttribute('fill','#59dc9640');mask.setAttribute('stroke','#83f2a9');mask.setAttribute('stroke-width',3);svg.append(mask);
 }
 if(pixels.length>=2){
  const l=document.createElementNS(ns,'line');
  ['x1','y1','x2','y2'].forEach((key,index)=>l.setAttribute(key,pixels.flat()[index]));
  svg.append(l);
 }
 if(pixels.length===4){
  const axis=document.createElementNS(ns,'line');
  ['x1','y1','x2','y2'].forEach((s,i)=>axis.setAttribute(s,pixels.slice(2).flat()[i]));
  axis.style.stroke='#57d8df';axis.setAttribute('stroke-dasharray','9 4');svg.append(axis);
 }
 for(const [x,y] of pixels){
  const c=document.createElementNS(ns,'circle');c.setAttribute('cx',x);c.setAttribute('cy',y);c.setAttribute('r',6);
  svg.append(c);
 }
}
function loadImage(){
 imageReady=false;drawPixels();
 const frame=element('frame').value;
 if(!frame){element('photo').removeAttribute('src');return;}
 const image=element('photo');image.onload=()=>{imageReady=true;drawPixels();};image.onerror=()=>{imageReady=false;message('照片无法打开，请选择其他视角');};
 image.src=api('photo/'+frame+'.png');
}
element('photozoom').onchange=()=>element('photowrap').classList.toggle('zoomed',element('photozoom').checked);
let pointRequest=0;
element('photo').onclick=async event=>{
 if(!imageReady||readOnly)return;
 const image=element('photo');const rect=image.getBoundingClientRect();
 const px=Math.min(image.naturalWidth-1,Math.max(0,Math.floor((event.clientX-rect.left)*image.naturalWidth/rect.width)));
 const py=Math.min(image.naturalHeight-1,Math.max(0,Math.floor((event.clientY-rect.top)*image.naturalHeight/rect.height)));
 const limit=element('kind').value!=='spacing'?1:(!repeating && element('method').value==='指定断面净距估计' && element('axis').value==='measured_line'?4:2);
 if(pixels.length>=limit){message('端点已选满；可撤回一点或重选。');return;}
 const input=pack,frame=element('frame').value,ticket=++pointRequest;
 try{
  const point=await read(api('point'),{method:'POST',headers:{'Content-Type':'application/json'},
     body:JSON.stringify({map_version:input.route.map_version,frame:Number(frame),pixel:[px,py]})});
  if(ticket!==pointRequest||input!==pack||frame!==element('frame').value)return;
  pixels.push(point.pixel);drawPixels();message('已选 '+pixels.length+'/'+limit+' 个端点，本点深度 '+point.depth_m.toFixed(3)+' 米。');
 }catch(e){if(ticket===pointRequest)message(e.message);}
};
element('undo').onclick=()=>{pointRequest++;pixels.pop();drawPixels();};
element('resetpoints').onclick=()=>{pointRequest++;pixels=[];drawPixels();};
element('frame').onchange=()=>{pointRequest++;pixels=[];loadImage();};
function showFields(){
 const kind=element('kind').value;
 element('pathpick').hidden=kind!=='waypoint';element('imagepick').hidden=kind==='waypoint';
 element('tapeBox').hidden=kind!=='spacing';
 const section=kind==='spacing'&&element('method').value==='指定断面净距估计';
 element('axisBox').hidden=!section||repeating;
 element('pickhint').textContent=kind!=='spacing'?'点击物品上可清楚辨认的一点。':!section?'依次选择两件物品上的可辨认标记。数字是这两个点的三维直线距离。':
    repeating?'在另一张照片上重选同一对相向边缘，沿原断面的宽度方向复测。':
    element('axis').value==='measured_line'?'先选同一断面的两个相向边缘，再沿门槛或横向直边另外选两点确定宽度方向。':
    '镜头正对开口并保持水平，在同一高度选两侧相向边缘。结果仅代表所选断面。';
 if(kind!=='waypoint')loadImage();updateNode();drawPixels();
}
element('kind').onchange=()=>{stopPlayback();pointRequest++;pixels=[];message('');showFields();};
for(const id of ['method','axis'])element(id).onchange=()=>{pointRequest++;pixels=pixels.slice(0,2);showFields();};
function resetEditor(){
 pointRequest++;editing=null;repeating=false;reviewing=null;pixels=[];element('save').textContent='保存标注';element('name').value='';element('name').disabled=false;element('tape').value='';
 element('kind').disabled=false;element('cancel').hidden=true;element('editHeading').textContent=readOnly?'查看已存标注':'新增标注';
 element('tapeBox').hidden=element('kind').value!=='spacing';drawPixels();updateNode();
}
element('cancel').onclick=()=>{resetEditor();message('');};
function editItem(item){
 reviewing=null;element('save').textContent='保存标注';repeating=false;editing=item.id;element('kind').value=item.kind;element('kind').disabled=true;element('name').disabled=false;
 element('role').value=item.role||'地标';element('method').value=item.measure_type==='指定断面净距估计'?item.measure_type:'两点直线距离';
 element('axis').value=item.section?.axis_source||'camera_horizontal';
 element('name').value=item.name;element('tape').value=item.tape_cm??'';
 element('node').value=timeline().findIndex(p=>p.frame===item.frame);
 if(item.kind!=='waypoint')element('frame').value=String(item.frame);
 pixels=[...(item.endpoints||[]),...(item.section?.reference_points||[])].map(p=>[...p.pixel]);element('cancel').hidden=false;
 element('editHeading').textContent=readOnly?'查看已存标注':'修改标注';showFields();message('');
}
async function change(body){
 if(!pack)throw new Error('请先选一条已存记录');
 const active=pack;
 const updated=await read(api('annotations'),{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({...body,revision:active.annotations.revision,map_version:active.route.map_version})});
 if(pack===active){pack.annotations=updated;allNotes();}
}
element('save').onclick=async()=>{
 const button=element('save');button.disabled=true;
 try{
  const kind=element('kind').value;
  const frame=kind==='waypoint'?node()?.frame:Number(element('frame').value);
  const tape=element('tape').value;
  await change({action:repeating?'repeat_spacing':'save',id:editing,kind,frame,name:element('name').value,pixels:pixels.slice(0,2),candidate_id:reviewing?.id,
                axis_source:element('axis').value,axis_pixels:pixels.slice(2),
                measure_type:element('method').value,role:element('role').value,
                tape_cm:kind==='spacing'&&tape!==''?Number(tape):null});
  resetEditor();message('已保存到这次扫描记录');
 }catch(error){message(error.message);}
 finally{button.disabled=false;}
};
element('rename').onclick=async()=>{
 if(!pack)return;
 const name=window.prompt('路线名称',pack.annotations.name);if(!name)return;
 try{await change({action:'rename_session',name});element('session').selectedOptions[0].textContent=name+' · '+session;message('名称已保存');}
 catch(error){message(error.message);}
};
element('rebuild').onclick=async()=>{
 if(!pack)return;const button=element('rebuild');button.disabled=true;
 try{await read('/start',{method:'POST',headers:{'Content-Type':'application/json'},
     body:JSON.stringify({mode:'paced_replay',record:session})});location.assign('index.html');}
 catch(error){message(error.message);button.disabled=false;}
};
async function openSession(id){
 stopPlayback();const ticket=++generation;session=id;pack=null;resetEditor();clear(model);clear(paths);clear(labels);
 element('rebuild').disabled=true;element('rename').disabled=true;element('save').disabled=true;
 modelRequest++;element('asset').replaceChildren();element('assetDownload').hidden=true;element('assetNote').textContent='';
 element('gapMovieBox').hidden=true;element('clip').pause();element('clip').removeAttribute('src');element('clip').load();
 element('gaussian').hidden=true;
 element('export').hidden=true;element('items').replaceChildren();element('info').textContent='正在读取这次扫描…';
 message('');element('frame').replaceChildren();imageReady=false;element('photo').removeAttribute('src');
 const data=await read(api('package'));if(ticket!==generation)return;
 pack=data;const {route}=pack;
 element('rebuild').disabled=false;element('rename').disabled=false;element('save').disabled=false;
 const url=new URL(location.href);url.searchParams.set('id',id);history.replaceState(null,'',url);
 if(readOnly)element('editOnBox').href='http://127.0.0.1:34748/routes.html?id='+encodeURIComponent(id);
 element('export').href=api('export');element('export').hidden=false;
 if(data.gaussian){element('gaussian').href='gaussian.html?id='+encodeURIComponent(id);element('gaussian').hidden=false;}
 element('info').textContent=`${route.points.length} 个地图机位 · ${timeline().length} 帧轨迹 · ${route.observed_segments??route.segment_count} 段 · ${when(route.duration_s)}`+
   (route.reviewed_points?.length?' · 采后核验 '+route.reviewed_points.length+' 个机位':'')+
   (route.review_pending?.length?' · '+route.review_pending.length+' 帧待复核':'');
 const observed=route.gaps.map(g=>when(g.start_s)+'–'+when(g.end_s)+' '+g.reason).join('；');
 const remaining=(route.remaining_gaps_over_one_second||[]).map(g=>when(g.start_s)+'–'+when(g.end_s)).join('、');
 element('gaps').textContent=(route.during_max_gap_s!=null?'相邻有效位置的最长间隔 '+when(route.during_max_gap_s)+
   (route.reviewed_points?.length?'，采后核验后为 '+when(route.after_review_max_gap_s):'')+'。':'')+
   (remaining?'仍超过一秒的区间有 '+remaining+'。':'')+(observed?'原始记录标出的断点为 '+observed:'');
 const returns=element('returns'),returnPhoto=element('returnPhoto');returns.replaceChildren();returnPhoto.hidden=true;returnPhoto.removeAttribute('src');
 if(pack.gap_movie){
  const c=pack.gap_movie;element('gapMovieBox').hidden=false;element('clip').src=api(c.url);
  element('clipTitle').textContent='最长未定位区间 '+when(c.interval_s[0])+'–'+when(c.interval_s[1])+'。可回放这段实拍及两端的参照画面，共 '+c.source_frames+' 帧。';
 }
 for(const observation of pack.returns||[]){
  const b=document.createElement('button');b.textContent=when(observation.elapsed_s)+' 的实拍参照';
  b.onclick=()=>{returnPhoto.alt=observation.origin+'，原帧 '+observation.frame+'，早于断点 '+when(observation.reference_age_s);
     returnPhoto.src=api(observation.image);returnPhoto.hidden=false;message(returnPhoto.alt);};returns.append(b);
 }
 if(pack.annotations.prior_item_count)message('旧地图的 '+pack.annotations.prior_item_count+' 个标注需按新地图重新复核。');
 element('node').max=timeline().length-1;element('node').value=0;
 for(const p of pack.photos)element('frame').append(option(when(p.elapsed_s)+' · 帧 '+p.frame,p.frame));
 if(!pack.photos.length)element('frame').append(option('暂无可量距原图',''));
 plotRoute();allNotes();showFields();
 let box=new THREE.Box3().setFromPoints(route.points.map(p=>new THREE.Vector3(...p.xyz_m)));
 box.getCenter(center);extent=box.getSize(new THREE.Vector3()).length();setView(false);
 if(data.surface)element('asset').add(option('融合表面','surface.ply'));
 if(data.texture)element('asset').add(option('实拍贴图',data.texture));
 if(data.pointcloud)element('asset').add(option('彩色点云','final.ply'));
 for(const s of data.local_sections||[])element('asset').add(option((s.origin?'采后片段 ':'独立片段 ')+s.group+'.'+s.section,s.asset));
 await loadAsset();
}
async function init(){
 try{const config=await read('/runtime');readOnly=config.can_edit===false;}catch(_){readOnly=false;}
 if(readOnly){
  element('rename').hidden=true;element('rebuild').hidden=true;element('save').hidden=true;element('scanBack').hidden=true;
  element('localHint').hidden=false;element('editOnBox').hidden=false;element('name').readOnly=true;element('tape').readOnly=true;
  element('undo').hidden=true;element('resetpoints').hidden=true;
 }
 const entries=await read('/notebook/catalog');
 for(const entry of entries){
  const [d,t]=entry.id.split('_');
  const source=entry.mode==='live'?'相机实拍':entry.mode==='pc_refined'?'电脑精修':'录像回放';
  const label=(entry.name&&entry.name!==entry.id?entry.name+' · ':'')+d.slice(4,6)+'月'+d.slice(6)+'日 '+
     t.slice(0,2)+':'+t.slice(2,4)+':'+t.slice(4)+' · '+source;
  element('session').append(option(label,entry.id));
 }
 if(!entries.length){element('info').textContent='没有可复查的已结束扫描。';return;}
 const desired=new URL(location.href).searchParams.get('id');
 element('session').value=entries.some(e=>e.id===desired)?desired:(entries.find(e=>e.mode===(readOnly?'pc_refined':'live'))||entries[0]).id;
 element('session').onchange=()=>openSession(element('session').value).catch(e=>message(e.message));
 await openSession(element('session').value);
}
function draw(){
 const w=canvas.clientWidth,h=canvas.clientHeight;
 if(w>0&&h>0&&(w!==lastW||h!==lastH)){lastW=w;lastH=h;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();controls.handleResize();dirty=true;}
 controls.update();if(dirty){renderer.render(scene,camera);dirty=false;}requestAnimationFrame(draw);
}
draw();init().catch(e=>{element('info').textContent=e.message;});
