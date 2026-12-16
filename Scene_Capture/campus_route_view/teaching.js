import markup from './teaching.html';
import recordings from './teaching_recordings.json';
import { groups,covers,shaftName } from './teaching_plans.js';
import { doors,doorName,landmarks,presets,findRoute,findCrossRoute,reachableDestinations,searchRooms,routeDirections } from './teaching_routes.js';
import { createTeachingScene } from './teaching_scene.js';

const $ = id => document.getElementById(id);
const assets='教学楼素材/';
const runtime='教学楼图层/';
const groupOf=b=>Object.keys(groups).find(s=>groups[s].buildings.includes(b));
const clock=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');
const dataFor=file=>recordings.find(c=>c.file===file);
const loaded=new Map();
const scenes={
  floor2:{file:'二楼实景.js',option:'C 栋二楼 · C204 至 C202',name:'二楼走廊'},
  floor5:{file:'五楼实景.js',option:'C 栋五楼 · C501 至 C503',name:'五楼走廊',
    clip:'b1e10ba2ecefb27ecff51ebd738f2278.mp4'},
  old:{file:'早期实景.js',option:'C 栋早期走廊 · 楼层待核',name:'早期走廊'},
};

function corridorAxis(tracks){
  function direction(trackId,first,last){
    const track=tracks.find(t=>t.id===trackId);
    const a=track?.frames.find(f=>f.time===first)?.position;
    const b=track?.frames.find(f=>f.time===last)?.position;
    if(!a||!b)return null;
    const x=b[0]-a[0],z=b[2]-a[2],length=Math.hypot(x,z);
    return length>0?[x/length,z/length]:null;
  }
  // 两段原片的宽景均沿直走廊朝壁画梯口。交叉核对重建方向，再给出相对走廊的朝向。
  const primary=direction('a',44,150),check=direction('b',96,162);
  if(!primary||!check||primary[0]*check[0]+primary[1]*check[1]<.99)return null;
  return primary;
}

function loadCode(file) {
  if(!loaded.has(file)){
    loaded.set(file,new Promise((resolve,reject)=>{
      const script=document.createElement('script');script.src=runtime+file;
      script.onload=resolve;
      script.onerror=()=>{loaded.delete(file);script.remove();reject(new Error('离线文件未能加载'))};
      document.head.append(script);
    }));
  }
  return loaded.get(file);
}
function control(text,action){
  const b=document.createElement('button');b.type='button';b.textContent=text;b.onclick=action;
  return b;
}

window.createCampusTeaching = function(host){
  const {T,stage,camera,controls,buildings,buildingNames,render,resizeCampus}=host;
  const fragment=document.createElement('template');fragment.innerHTML=markup;
  const take=id=>fragment.content.getElementById(id);
  $('layout').before(take('t-room-search'));
  stage.before(take('teach-bar'));stage.after(take('teach-strip'));
  $('layout').append(take('teach-panel'));
  stage.append(take('t-annotations'),take('t-stage-notice'),take('t-splat-fallback'));
  document.body.append(take('t-lightbox'));
  const video=$('t-video');
  const state={active:false,section:'B',wing:null,level:null,mode:'explode',route:null,routePart:'inside',pane:null,focusMark:null,room:null};
  let saved=null,clip=null,splat=null,epoch=0,scrubIndex=0,trackIndex=0;
  let fieldMessage='',routeMessage='',activeOpener=null;
  let roomBeforeVideo=null;
  let routeBeforeVideo=null;
  let mediaAbort=null, switchQueue=Promise.resolve(), playFrame=0, pendingSeek=null;
  const rememberedMesh=new Map();
  const outdoorColors=new Map();
  const ghost=new T.MeshLambertMaterial({color:0xc9d3c6,side:T.DoubleSide});
  const layout=createTeachingScene(host,{selectFloor,openPoint,showRoom,selectSpace,selectConnector,openCorridor});
  const site=$('t-site'),floor=$('t-floor');
  for(const [section, info] of Object.entries(groups)){
    const opt=document.createElement('optgroup');opt.label=section+' 部';
    opt.append(new Option(section+' 部 · '+info.buildings.join('、')+' 栋',section));
    for(const building of info.buildings)opt.append(new Option('只看 '+building+' 栋',section+building));
    site.append(opt);
  }
  function floorOptions(){
    floor.replaceChildren(new Option('全部楼层',''));
    for(let i=1;i<=5;i++)floor.add(new Option(i+'F'+(state.wing&&!covers(state.wing,i)?' · 缺图':''),String(i)));
    floor.value=state.level?String(state.level):'';
  }
  const destinations=new Map(doors.map(id=>[id,new Set(reachableDestinations(id))]));
  const hasIncoming=id=>doors.some(start=>destinations.get(start).has(id));
  const sortedDoors=doors.slice().sort((a,b)=>doorName(a).localeCompare(doorName(b),'zh-CN',{numeric:true}));
  let chosenStart='',chosenEnd='';
  function setRouteOptions(from,to){
    const outside=host.outdoorStart();
    const outsideReaches=id=>Boolean(findCrossRoute(outside.id,id,host.outdoorApproach).route);
    const outsideTo=new Set(sortedDoors.filter(outsideReaches));
    function fill(select,placeholder,ids,isAvailable,selected){
      const groups=['已收录方向','方向待核'].map(label=>{
        const group=document.createElement('optgroup');group.label=label;return group;
      });
      for(const id of ids){
        const text=id==='outdoor'?'室外 · '+outside.label:doorName(id);
        groups[isAvailable(id)?0:1].append(new Option(text,id));
      }
      select.replaceChildren(new Option(placeholder,''),...groups.filter(group=>group.childElementCount));
      select.value=selected;
    }
    fill($('t-from'),'选择起点',[...sortedDoors,'outdoor'],id=>{
      if(id==='outdoor')return to?outsideTo.has(to):outsideTo.size>0;
      return to?destinations.get(id).has(to):destinations.get(id).size>0;
    },from);
    fill($('t-to'),'选择终点',sortedDoors,id=>{
      if(from==='outdoor')return outsideTo.has(id);
      return from?destinations.get(from).has(id):hasIncoming(id)||outsideTo.has(id);
    },to);
  }
  setRouteOptions('','');
  $('t-from').onchange=()=>{
    chosenStart=$('t-from').value;
    chooseRoute(chosenStart,$('t-to').value);
  };
  $('t-to').onchange=()=>{
    chosenEnd=$('t-to').value;
    chooseRoute($('t-from').value,chosenEnd);
  };
  $('t-room-search').onsubmit=event=>{
    event.preventDefault();
    const matches=searchRooms($('t-room-query').value);
    const results=$('t-room-results'),choices=$('t-room-matches');
    choices.replaceChildren();
    results.hidden=matches.length===1;
    if(matches.length===1){showRoom(matches[0],$('t-room-query'));return;}
    $('t-room-status').textContent=matches.length?'找到多个房号，请选楼栋。':'暂未收录这个房号。试试 C503 或 D205。';
    for(const point of matches)choices.append(control(point.name+' · '+point.owner+' 栋 '+point.floor+'F',
      ()=>showRoom(point,$('t-room-query'))));
  };
  $('t-room-from').onclick=()=>useRoom('from');
  $('t-room-to').onclick=()=>useRoom('to');
  $('t-room-video').onclick=()=>{
    const point=state.room;
    roomBeforeVideo={point,wing:state.wing,level:state.level,mode:state.mode};
    openPoint(point);
  };
  $('t-return-room').onclick=returnToRoom;
  $('t-return-route').onclick=returnToRoute;
  for(const [a,b] of presets){
    $('t-presets').append(control(doorName(a)+' → '+doorName(b),()=>chooseRoute(a,b)));
  }
  for(const b of $('teach-strip').querySelectorAll('[data-pane]')){
    b.onclick=()=>{
      const pane=b.dataset.pane;
      if(pane==='route'&&state.pane==='video'&&routeBeforeVideo){returnToRoute();return;}
      if(state.pane===pane){closeContent();return;}
      if(pane==='route'){chooseRoute($('t-from').value,$('t-to').value);return;}
      if(pane==='photo'){showPhoto();return;}
      openPane(pane);
    };
  }
  $('t-back').onclick=()=>state.pane==='splat'?closePane():leave();
  $('t-dismiss').onclick=closeContent;
  $('t-reset').onclick=()=>{if(state.pane==='splat')closePane(false);layout.focus();render();};
  site.onchange=()=>setPlace(site.value[0],site.value[1]||null,state.level);
  floor.onchange=()=>selectFloor(Number(floor.value)||null);
  $('t-explode').onclick=()=>setMode('explode');
  $('t-compact').onclick=()=>setMode('compact');
  $('t-top').onclick=()=>{if(!state.level)state.level=2;setMode(state.mode==='top'?'floor':'top');};
  $('t-plan').onclick=()=>chooseRoute($('t-from').value,$('t-to').value);
  $('t-clear').onclick=()=>{
    chosenStart='';chosenEnd='';
    chooseRoute('','');
    $('t-from').focus({preventScroll:true});
  };
  $('t-cross-outside').onclick=()=>{state.routePart='outside';update();};
  $('t-cross-inside').onclick=()=>{state.routePart='inside';update();};
  $('t-other-clips').onclick=()=>openPane('clips');
  $('t-close-photo').onclick=()=>$('t-lightbox').close();
  $('t-enlarge').onclick=()=>{
    $('t-photo-full').classList.remove('zoomed');
    $('t-photo-full').src=$('t-photo').src;$('t-photo-full').alt=$('t-photo').alt;
    $('t-photo-title').textContent=$('t-photo').alt;
    $('t-lightbox').showModal();$('t-close-photo').focus();
  };
  $('t-photo-full').onclick=()=>$('t-photo-full').classList.toggle('zoomed');
  $('t-photo-select').onchange=()=>{
    const choice=$('t-photo-select').value;
    if(choice!=='参考' && Number(choice[1])!==state.level){state.level=Number(choice[1]);state.mode='floor';update();}
    displayPhoto(choice);
  };
  $('t-open-splat').onclick=()=>{
    if(state.pane==='splat'){closePane();return;}
    openCorridor(state.level===2?'floor2':'floor5');
  };
  for(const [key,info] of Object.entries(scenes))$('t-splat-choice').add(new Option(info.option,key));
  $('t-splat-choice').onchange=()=>startSplat($('t-splat-choice').value);
  $('t-track').onchange=()=>loadTrack(Number($('t-track').value));
  $('t-scrub').oninput=()=>{stopPlay();setFrame(Number($('t-scrub').value));};
  $('t-splat-video').onclick=()=>{
    if(!splat?.data)return;
    const track=splat.data.routes[trackIndex];
    const sample=track.frames[scrubIndex];
    const mark=track.marks.find(m=>m.frame===sample.frame);
    const source=dataFor(track.clip||scenes[splat.key].clip);
    if(source)openVideo(source,mark?.source_time_s??sample.time,mark?.name);
  };
  const play=control('沿途播放',()=>{
    if(playFrame){stopPlay();return;}
    if(!splat?.data)return;
    const frames=splat.data.routes[trackIndex].frames;
    if(scrubIndex>=frames.length-1)setFrame(0);
    const start=performance.now()-frames[scrubIndex].time*1000;
    play.textContent='暂停';
    function tick(now){
      if(!splat)return;
      let i=scrubIndex;
      while(i+1<frames.length && frames[i+1].time<=(now-start)/1000)i++;
      if(i!==scrubIndex)setFrame(i);
      if(i===frames.length-1){stopPlay();return;}
      playFrame=requestAnimationFrame(tick);
    }
    playFrame=requestAnimationFrame(tick);
  });
  $('t-splat-video').before(play);
  function stopPlay(){cancelAnimationFrame(playFrame);playFrame=0;play.textContent='沿途播放';}
  function openCorridor(key){openPane('splat');startSplat(key);}

  function open(caller,building,options={}){
    if(!state.active){
      saved={position:camera.position.clone(),target:controls.target.clone(),zoom:camera.zoom,
        rotate:controls.enableRotate,info:$('info').textContent,decor:host.decor.map(o=>o.visible)};
      activeOpener=caller;
      for(const mesh of buildings)rememberedMesh.set(mesh,{material:mesh.material,visible:mesh.visible,sy:mesh.scale.y});
      const neutral=new T.Color(0xe4ebe2);
      for(const child of host.scene.children.filter(o=>o!==layout.root)){
        child.traverse(o=>{
          const material=o.material;
          if(!material?.color||outdoorColors.has(material))return;
          outdoorColors.set(material,material.color.clone());
          material.color.lerp(neutral,.89);
        });
      }
      host.decor.forEach(o=>o.visible=false);
    }
    state.active=true;state.pane=null;state.route=null;routeMessage='';
    document.body.classList.add('teaching-active');
    $('teach-bar').hidden=false;$('teach-strip').hidden=false;
    setPlace(groupOf(building)||options.section||'B',options.only?building:null,options.floor||null);
  }
  function leave(){
    if(!state.active)return;
    if($('t-lightbox').open)$('t-lightbox').close();
    closePane(false);state.active=false;state.route=null;state.room=null;roomBeforeVideo=null;layout.hide();
    for(const [mesh,original] of rememberedMesh){
      mesh.visible=original.visible;mesh.material=original.material;mesh.scale.y=original.sy;
    }
    rememberedMesh.clear();
    for(const [material,color] of outdoorColors)material.color.copy(color);
    outdoorColors.clear();
    host.decor.forEach((o,i)=>o.visible=saved.decor[i]);
    document.body.classList.remove('teaching-active','teach-panel-open');
    $('teach-bar').hidden=true;$('teach-strip').hidden=true;$('t-stage-notice').hidden=true;
    camera.position.copy(saved.position);camera.zoom=saved.zoom;controls.target.copy(saved.target);
    controls.enabled=true;controls.enableRotate=saved.rotate;controls.update();
    $('info').textContent=saved.info;resizeCampus();
    (activeOpener?.matches('button,a,input')?activeOpener:$('indoor-trigger')).focus({preventScroll:true});
    syncUrl();
  }
  function setPlace(section,wing,selectedFloor){
    if(!Object.hasOwn(groups,section))section='B';
    if(section!==state.section){state.route=null;routeMessage='';}
    state.section=section;state.wing=wing;state.level=selectedFloor;state.room=null;state.routePart='inside';
    roomBeforeVideo=null;
    state.mode=selectedFloor?'floor':'explode';fieldMessage='';closePane(false);
    const active=groups[section].buildings;
    for(const [mesh,original] of rememberedMesh){
      const name=buildingNames[mesh.userData.feature.id];
      mesh.visible=original.visible&&!active.includes(name);
      mesh.scale.y=.075;mesh.material=ghost;
    }
    update();
  }
  function selectFloor(value){
    state.routePart='inside';
    fieldMessage='';state.level=value;state.mode=value?(state.mode==='top'?'top':'floor'):'explode';
    if(state.room?.floor!==value)state.room=null;
    if(state.pane==='video'||state.pane==='splat'||state.pane==='room'){
      roomBeforeVideo=null;state.room=null;closePane(false);
    }
    update();
  }
  function setMode(mode){
    state.routePart='inside';
    state.mode=mode;
    if(mode==='compact'||mode==='explode')state.level=null;
    if(state.room?.floor!==state.level)state.room=null;
    if(state.pane==='splat'||state.pane==='video'||state.pane==='room'){
      roomBeforeVideo=null;state.room=null;closePane(false);
    }
    if(state.pane==='photo'&&!state.level)closePane(false);
    fieldMessage='';update();
  }
  function syncUrl(){
    const u=new URL(location.href);
    for(const k of ['section','building','wing','route'])u.searchParams.delete(k);
    u.hash='';
    if(state.active){
      u.searchParams.set('section',state.section);
      if(state.wing)u.searchParams.set('building',state.wing);
      if(state.level)u.hash='F'+state.level;
      if(state.route&&!state.route.entrance)u.searchParams.set('route',state.route.from+'-'+state.route.to);
    }
    try{history.replaceState(null,'',u);}catch{ /* 当前查看状态仍可继续使用。 */ }
  }
  function chooseRoute(from,to){
    setRouteOptions(from,to);
    state.routePart='inside';
    if(!from||!to){
      state.route=null;
      if(from&&from!=='outdoor'&&!destinations.get(from).size){
        routeMessage=doorName(from)+' 的出发方向待核，可以先查看到这里的路线。';
      }else if(to&&!hasIncoming(to)){
        routeMessage=doorName(to)+' 的室内到达方向待核，可选室外起点查询入口。';
      }else{
        routeMessage=from?'请选择终点。':to?'请选择起点。':'请选择起点和终点。';
      }
    }else if(from==='outdoor'){
      const start=host.outdoorStart();
      const {route,reason}=findCrossRoute(start.id,to,host.outdoorApproach);
      state.route=route??null;
      const messages={
        destination:'请选择楼内终点。',
        unverified:'门外步道到一楼入口待核对，暂不能接到这个房间。',
        unavailable:'已登记入口目前无法用于进楼。',
        disconnected:'选定步道、入口和房间暂未连通。'
      };
      routeMessage=route?start.label+' → '+doorName(to):messages[reason];
    }else{
      state.route=findRoute(from,to);
      routeMessage=state.route ? doorName(from)+' → '+doorName(to)
        : from===to?'请选择不同的起终点。':'现有视频尚未覆盖这个方向。';
    }
    if(state.room && state.room.name!==from && state.room.name!==to)state.room=null;
    if(state.route){
      state.room=null;
      state.wing=null;const floors=new Set(state.route.nodes.map(n=>n.floor));
      state.level=floors.size===1?[...floors][0]:null;state.mode=state.level?'floor':'explode';
    }
    fieldMessage='';openPane('route',false);update();
  }
  function showRoom(point,opener){
    $('t-room-query').value=point.name;
    $('t-room-results').hidden=true;
    state.route=null;routeMessage='';
    if(!state.active)open(opener,point.owner,{only:true,floor:point.floor});
    else setPlace(groupOf(point.owner),point.owner,point.floor);
    state.room=point;
    openPane('room',false);
    $('t-panel-title').textContent=point.name;
    $('t-room-floor').textContent=point.owner+' 栋 · '+point.floor+'F';
    const outgoing=destinations.get(point.name).size>0,incoming=hasIncoming(point.name);
    let coverage='该房间的室内路线方向待核。';
    if(incoming&&outgoing)coverage='已收录从这里出发和到这里的室内路线。';
    else if(incoming)coverage='已收录到这里的室内路线。从这里出发的方向待核。';
    else if(outgoing)coverage='已收录从这里出发的室内路线。到这里的方向待核。';
    $('t-room-coverage').textContent=coverage;
    $('t-room-from').classList.toggle('t-primary',outgoing&&!incoming);
    $('t-room-to').classList.toggle('t-primary',incoming);
    update();
    $(outgoing&&!incoming?'t-room-from':'t-room-to').focus({preventScroll:true});
  }
  function useRoom(side){
    const id=state.room.name;
    if(side==='from'){
      chosenStart=id;
      if(chosenEnd===id)chosenEnd='';
    }else{
      chosenEnd=id;
      if(chosenStart===id)chosenStart='';
    }
    chooseRoute(chosenStart,chosenEnd);
    $('t-'+(side==='from'?'to':'from')).focus({preventScroll:true});
  }
  function returnToRoom(){
    const previous=roomBeforeVideo;
    roomBeforeVideo=null;
    if(!previous)return;
    const {point,wing,level,mode}=previous;
    Object.assign(state,{room:point,wing,level,mode});
    openPane('room',false);
    $('t-panel-title').textContent=point.name;
    update();
    $('t-room-video').focus({preventScroll:true});
  }
  function closeContent(){
    if(state.pane==='video'&&routeBeforeVideo){returnToRoute();return;}
    if(state.pane==='video'&&roomBeforeVideo){returnToRoom();return;}
    closePane();
  }
  function selectSpace(entry){
    $('t-stair-floors').hidden=true;
    fieldMessage=(entry.owner==='shared'?state.section+' 部':entry.owner+' 栋')+' · '+state.level+'F · '+entry.label;
    $('t-status').textContent=fieldMessage;
  }
  function selectConnector(entry,floor,upper){
    if(state.pane==='video')closePane(false);
    if(!upper && !state.level)selectFloor(floor);
    const links=layout.adjacent(entry,floor).filter(c=>!upper||c.upper===upper);
    const targets=upper?[floor,upper]:links.map(c=>c.lower===floor?c.upper:c.lower);
    const evidence=links.filter(c=>c.evidence).map(c=>c.evidence);
    const detail=evidence.length?'实拍 '+evidence.join('、')+(evidence.length<links.length?'，其余层间段待核':''):
      entry.kind==='lift'?'按图示意，停靠待核':'按图示意，通行待核';
    fieldMessage=entry.owner+' 栋 · '+shaftName(entry)+' · '+floor+'F'+(upper?'–'+upper+'F':'')+' · '+detail;
    $('t-status').textContent=fieldMessage;
    const choices=$('t-stair-floors');
    choices.replaceChildren(...targets.map(n=>{
      const button=control('查看 '+n+'F',()=>{selectFloor(n);selectConnector(entry,n);});
      const segment=links.find(c=>c.lower===n||c.upper===n);
      button.title=segment?.evidence?'实拍 '+segment.evidence:'图纸对应，日常通行待核';
      return button;
    }));
    choices.hidden=!targets.length;
  }
  function update(reframe=true){
    if(!state.active)return;
    $('t-stair-floors').hidden=true;
    site.value=state.section+(state.wing||'');floorOptions();
    for(const m of ['explode','compact','top'])$('t-'+m).setAttribute('aria-pressed',String(state.mode===m));
    const noLayout=state.level&&state.wing&&!covers(state.wing,state.level);
    $('t-stage-notice').hidden=!noLayout;
    if(noLayout)$('t-stage-notice').textContent='F 栋 '+state.level+'F · 平面图待补';
    $('t-status').textContent=fieldMessage||(state.route||state.pane==='route'?routeMessage:
      state.level?'点梯口可查看相邻楼层':'点层间楼梯查看连接 · 梯形与层高按图示意');
    document.querySelector('[data-pane="route"]').hidden=state.section!=='B';
    $('t-open-splat').hidden=state.section!=='B'||state.wing==='D';
    if(state.pane==='clips')listClips();
    if(state.pane==='route')showStops();
    if(state.pane==='photo')fillPhotos();
    layout.update(state,reframe);syncUrl();
  }
  function openPane(name,draw=true){
    $('t-stair-floors').hidden=true;
    if(state.pane==='video' && name!=='video')closeVideo();
    if(state.pane==='splat' && name!=='splat')closeSplat();
    if(name!=='video')roomBeforeVideo=null;
    state.pane=name;
    $('teach-panel').hidden=false;document.body.classList.add('teach-panel-open');
    const titles={room:'房间',route:'走哪条路线',clips:'楼层实拍',video:'实拍',photo:'平面原图',splat:'走廊实景'};
    $('t-panel-title').textContent=titles[name];
    for(const key of Object.keys(titles))$('t-'+key+'-pane').hidden=key!==name;
    for(const b of $('teach-strip').querySelectorAll('[data-pane]'))b.setAttribute('aria-pressed',String(b.dataset.pane===name));
    $('t-open-splat').setAttribute('aria-pressed',String(name==='splat'));
    if(name==='route')showStops();
    if(name==='clips')listClips();
    if(draw)requestAnimationFrame(()=>{if(state.active){layout.resize();render();}});
  }
  function closePane(draw=true){
    closeVideo();closeSplat();state.pane=null;
    $('teach-panel').hidden=true;document.body.classList.remove('teach-panel-open');
    for(const b of $('teach-strip').querySelectorAll('button'))b.setAttribute('aria-pressed','false');
    if(draw&&state.active)requestAnimationFrame(()=>{layout.resize();render();});
  }
  function listClips(){
    const list=$('t-clips');list.replaceChildren();
    for(const c of recordings){
      const pos=c.positions.find(([b,l])=>groups[state.section].buildings.includes(b)&&
        (!state.wing||state.wing===b)&&(!state.level||state.level===l));
      if(pos)list.append(control(c.title+(pos[1]?'':' · 楼层待核'),()=>openVideo(c,pos[2])));
    }
    if(!list.childElementCount)list.textContent='这个范围暂时没有已归层的实拍。';
  }
  function showStops(){
    const route=state.route;
    let note=routeMessage||'选择起终点，或打开已有路线。';
    if(route){
      note+=' · '+(route.distanceM===null?'步行距离待核':'本路线约 '+Math.round(route.distanceM*10)/10+' 米');
      if(route.distanceComparison==='incomplete')note+=' · 备选路线待量';
      if(route.distanceComparison==='shorter')note+=' · 已收录走法中较短';
      if(route.distancesClose)note+=' · 备选路线距离接近';
    }
    $('t-route-note').textContent=note;
    $('t-clear').hidden=!$('t-from').value && !$('t-to').value;
    $('t-plan').disabled=!$('t-from').value || !$('t-to').value;
    $('t-cross-stages').hidden=!route?.entrance;
    $('t-cross-outside').setAttribute('aria-pressed',String(state.routePart==='outside'));
    $('t-cross-inside').setAttribute('aria-pressed',String(state.routePart==='inside'));
    const steps=$('t-route-steps');steps.replaceChildren();
    $('t-route-evidence').hidden=!route;
    if(route)for(const [index,step] of routeDirections(route).entries()){
      const item=document.createElement('li');
      const key='step-'+index;
      const button=control(step.text,()=>openRouteVideo(step.observation,key,step.point.name));
      button.dataset.routeFocus=key;
      const action=document.createElement('span');
      action.textContent='看实拍';button.append(action);
      item.append(button);steps.append(item);
    }
    const stops=$('t-stops');stops.replaceChildren();
    if(route)for(const [index,n] of route.nodes.entries()){
      if(!n.file||state.level&&n.floor!==state.level)continue;
      const key='stop-'+index;
      const button=control(n.name,()=>openRouteVideo({clip:n.file,time_s:n.time},key,n.name));
      button.dataset.routeFocus=key;stops.append(button);
    }
  }
  function openRouteVideo(observation,key,name){
    const source=dataFor(observation.clip);
    if(!source)return;
    routeBeforeVideo={
      route:state.route,wing:state.wing,level:state.level,mode:state.mode,part:state.routePart,key,
      position:camera.position.clone(),target:controls.target.clone(),zoom:camera.zoom,rotate:controls.enableRotate,
      panelScroll:$('teach-panel').scrollTop,pageScroll:window.scrollY
    };
    if(state.routePart==='outside'){state.routePart='inside';update();}
    openVideo(source,observation.time_s,name);
    $('t-return-route').focus({preventScroll:true});
    video.scrollIntoView({block:'nearest'});
  }
  function returnToRoute(){
    const previous=routeBeforeVideo;
    if(!previous||previous.route!==state.route){closePane();return;}
    Object.assign(state,{wing:previous.wing,level:previous.level,mode:previous.mode,routePart:previous.part});
    openPane('route',false);update(false);
    camera.position.copy(previous.position);camera.zoom=previous.zoom;
    controls.target.copy(previous.target);controls.enableRotate=previous.rotate;
    controls.update();camera.updateMatrixWorld();layout.resize();render();
    const button=document.querySelector('#t-route-pane [data-route-focus="'+previous.key+'"]');
    button?.focus({preventScroll:true});
    $('teach-panel').scrollTop=previous.panelScroll;window.scrollTo(0,previous.pageScroll);
  }
  function openPoint(point){
    if(state.routePart==='outside'){
      state.routePart='inside';update();
    }
    if(!state.level){state.level=point.floor;state.mode='floor';update();}
    openVideo(dataFor(point.file),point.time,point.name);
  }
  function seek(time){
    pendingSeek=time;
    if(video.readyState>=1 && Number.isFinite(video.duration))video.currentTime=Math.min(time,Math.max(0,video.duration-.06));
    followClip(time);
  }
  function followClip(time){
    if(!clip || state.pane!=='video')return;
    // 在已有楼层依据的时间点切换楼板。机位的精确平面坐标仍按图示意。
    const pos=clip.positions.filter(p=>p[2]<=time+.06).at(-1);
    const mark=clip.marks.filter(m=>m[0]<=time+.06).at(-1);
    state.focusMark=mark?.[1]||null;
    if(pos && pos[1] && (state.level!==pos[1] || state.wing && state.wing!==pos[0])){
      state.level=pos[1];if(state.wing)state.wing=pos[0];
      state.mode=state.mode==='top'?'top':'floor';
      update();
    }else{layout.projectLabels();}
    for(const b of $('t-chapters').children)b.setAttribute('aria-current',String(!!mark && Number(b.dataset.time)===mark[0]));
    $('t-status').textContent=pos?.[1] ? '最近实拍标记 · '+pos[0]+' 栋 '+pos[1]+'F'+(mark?' · '+mark[1]:'') : '实拍楼层待核';
  }
  function openVideo(item,time,markName){
    if(!item)return;
    openPane('video');$('t-panel-title').textContent=item.title;
    $('t-return-room').hidden=!roomBeforeVideo;
    $('t-return-route').hidden=!routeBeforeVideo;
    $('t-video-note').textContent=item.summary;
    if(clip!==item){
      video.pause();clip=item;pendingSeek=time;
      video.onloadedmetadata=()=>{if(clip===item && pendingSeek!==null)seek(pendingSeek);};
      video.src=assets+'实拍视频/'+item.asset;
    }else{
      seek(time);
    }
    $('t-chapters').replaceChildren(...item.marks.map(([t,label])=>{
      const b=control(clock(t)+' '+label,()=>seek(t));b.dataset.time=String(t);return b;
    }));
    followClip(time);
    const related=$('t-other-views');
    related.replaceChildren();
    if(markName)for(const other of recordings.filter(other=>other!==item)){
      const mark=other.marks.find(([,label])=>label===markName);
      if(mark)related.append(control('同一地点 · '+other.title,()=>openVideo(other,mark[0],markName)));
    }
    related.hidden=!related.childElementCount;
  }
  function closeVideo(){
    routeBeforeVideo=null;
    if(!clip)return;
    video.pause();video.onloadedmetadata=null;clip=null;pendingSeek=null;state.focusMark=null;
    video.removeAttribute('src');video.load();
    $('t-status').textContent=fieldMessage||(state.route?routeMessage:'门位与层高按图示意');
    layout.projectLabels();
  }
  video.addEventListener('timeupdate',()=>{
    if(!clip || video.seeking || video.readyState<1)return;
    if(pendingSeek!==null && Math.abs(video.currentTime-pendingSeek)>.5)return;
    pendingSeek=null;followClip(video.currentTime);
  });
  video.onerror=()=>{if(clip)$('t-video-note').textContent='视频文件未能打开，请检查项目中的教学楼素材目录。';};
  function showPhoto(){
    if(!state.level){state.level=1;state.mode='floor';update();}
    openPane('photo');fillPhotos();
  }
  function fillPhotos(){
    const picker=$('t-photo-select');picker.replaceChildren();
    for(let n=1;n<=5;n++)picker.add(new Option(state.section+' 部 '+n+'F'+(state.section==='C'&&n>=4?' · 仅 E 栋有图':''),state.section+n));
    if(state.section==='B')picker.add(new Option('B 部 1F · 另拍','B1_另拍'));
    picker.add(new Option('分层呈现参考','参考'));
    displayPhoto(state.section+(state.level||1));
  }
  function displayPhoto(key){
    const picker=$('t-photo-select');picker.value=key;
    const img=$('t-photo');img.alt=picker.selectedOptions[0].text;
    img.src=key==='参考'?assets+'呈现参考/教学楼分层展开.png':assets+'平面图/'+key+'.jpg';
  }
  async function startSplat(key){
    const info=scenes[key];
    closeSplat();
    const mine=++epoch;
    mediaAbort=new AbortController();
    const signal=mediaAbort.signal;
    splat={key,data:null,viewer:null};
    document.body.classList.add('teach-real');
    $('t-back').textContent='← 返回楼层';$('t-scene-name').hidden=false;
    $('t-scene-name').textContent='C 栋 · '+info.name;
    $('t-status').textContent='拖动转头，滚轮缩放';
    $('t-splat-choice').value=key;
    $('t-panel-title').textContent=info.name+'实景';
    $('t-splat-note').textContent='正在载入本地高斯实景…';$('t-scrub').disabled=true;play.disabled=true;
    $('t-splat-video').disabled=true;$('t-track-row').hidden=true;$('t-splat-marks').replaceChildren();$('t-splat-time').textContent='';
    $('t-corridor-location').hidden=true;
    controls.enabled=false;$('t-annotations').hidden=true;$('t-stage-notice').hidden=true;
    try{
      await loadCode(info.file);
      if(epoch!==mine)return;
      const data=window.CampusSceneData[key];
      splat.data=data;
      const axis=key==='floor2'?corridorAxis(data.routes):null;
      const onLook=axis?forward=>updateCorridorLook(axis,forward):null;
      const task=switchQueue.then(()=>{if(signal.aborted)return null;return window.openCampusSplat(host,data,signal,onLook);});
      switchQueue=task.catch(()=>{});
      const viewer=await task;
      if(epoch!==mine){if(viewer)await viewer.dispose();return;}
      splat.viewer=viewer;
      const select=$('t-track');select.replaceChildren(...data.routes.map((track,i)=>new Option(track.name,String(i))));
      $('t-track-row').hidden=data.routes.length<2;
      $('t-scrub').disabled=false;play.disabled=false;$('t-splat-video').disabled=false;
      loadTrack(0);
    }catch(e){
      if(mine!==epoch)return;
      $('t-splat-note').textContent='实景载入失败，可切换到实拍视频。';
      controls.enabled=true;$('t-annotations').hidden=false;render();console.error(e);
    }
  }
  function closeSplat(){
    if(!splat && !mediaAbort)return;
    epoch++;stopPlay();const old=splat;splat=null;
    mediaAbort?.abort();mediaAbort=null;
    if(old?.viewer)switchQueue=Promise.resolve(old.viewer.dispose()).catch(()=>{});
    document.body.classList.remove('teach-real');$('t-back').textContent='← 全校';$('t-scene-name').hidden=true;
    $('t-status').textContent=fieldMessage||(state.route?routeMessage:'门位与层高按图示意');
    controls.enabled=true;$('t-splat-fallback').hidden=true;$('t-annotations').hidden=!state.active;
    render();
  }
  function loadTrack(index){
    stopPlay();trackIndex=index;
    const track=splat.data.routes[index], frames=track.frames;
    $('t-scrub').max=String(frames.length-1);
    $('t-splat-note').textContent=frames.filter(f=>f.position).length+' / '+frames.length+
      ' 个采样时刻有机位。拖动看四周。';
    $('t-splat-marks').replaceChildren(...track.marks.map(mark=>control(mark.name,()=>{
      stopPlay();setFrame(frames.findIndex(f=>f.frame===mark.frame));
    })));
    const first=frames.findIndex(frame=>frame.position);
    const preview=frames.findIndex(frame=>frame.position && frame.time>=track.preview_time_s);
    setFrame(preview>=0?preview:first);
  }
  function showCorridorLocation(frame,mark){
    const figure=$('t-corridor-location');
    figure.hidden=splat.key!=='floor2';
    if(figure.hidden)return;
    const labels=$('t-corridor-doors');
    const points=landmarks.filter(n=>['C204','C203','C202','C 栋二楼梯口'].includes(n.name));
    const selected=mark?.name;
    labels.replaceChildren(...points.map(point=>{
      const stair=point.name==='C 栋二楼梯口';
      const tag=document.createElement('span');
      tag.textContent=stair?'梯口':point.name;
      const current=point.name===selected || stair && ['楼梯区域','壁画旁梯口'].includes(selected);
      if(current)tag.setAttribute('aria-current','location');
      return tag;
    }));
    const alignment=splat.data.corridorAlignment;
    let description=selected?'已选实拍地标':'';
    const location=$('t-corridor-position');
    location.hidden=true;
    if(alignment&&frame.position&&!frame.breakBefore){
      const [x,z]=alignment.axis,[min,max]=alignment.span;
      const t=(frame.position[0]*x+frame.position[2]*z-min)/(max-min);
      if(t>=0&&t<=1){
        const [start,end]=alignment.diagramFractions;
        $('t-corridor-marker').style.left=(100*(start+t*(end-start)))+'%';
        location.hidden=false;
      }
    }
    const positionNote=location.hidden?'镜头位置暂不可标':'沿走廊位置 · 图纸估算';
    $('t-corridor-legend').textContent=[description,positionNote].filter(Boolean).join(' · ');
    $('t-corridor-look').hidden=true;
  }
  function updateCorridorLook([x,z],forward){
    const indicator=$('t-corridor-look');
    indicator.hidden=!forward||Math.hypot(forward.x,forward.z)<.4;
    if(indicator.hidden)return;
    const along=forward.x*x+forward.z*z;
    const across=-forward.x*z+forward.z*x;
    const direction=Math.abs(along)>=Math.abs(across)
      ?(along>0?'壁画梯口':'卫生间方向')
      :(across>0?'教室一侧':'栏杆一侧');
    $('t-corridor-arrow').style.transform='rotate('+Math.atan2(across,along)+'rad)';
    $('t-corridor-look-text').textContent='镜头朝向 · '+direction;
  }
  function setFrame(index){
    const track=splat.data.routes[trackIndex],frames=track.frames;
    scrubIndex=Math.max(0,Math.min(index,frames.length-1));const f=frames[scrubIndex];
    $('t-scrub').value=String(scrubIndex);
    $('t-splat-time').textContent=clock(f.time)+' / '+clock(frames.at(-1).time)+(f.breakBefore?' · 此处轨迹断开':'');
    $('t-splat-fallback').hidden=Boolean(f.position);
    if(!f.position){$('t-fallback-img').src=f.photo;$('t-fallback-label').textContent='此处机位缺失 · 显示实拍帧';}
    showCorridorLocation(f,track.marks.find(mark=>mark.frame===f.frame));
    splat.viewer.show(f);
  }
  function restoreFromAddress(){
    const u=new URL(location.href);const name=u.searchParams.get('building'),section=u.searchParams.get('section');
    if(!groupOf(name)&&!Object.hasOwn(groups,section))return;
    const requested=u.hash.match(/^#F([1-5])$/);
    const wanted=u.searchParams.get('route')?.split('-');
    open($('indoor-trigger'),name,{section,only:Boolean(groupOf(name)),floor:requested?Number(requested[1]):null});
    if(wanted?.length===2 && state.section==='B' && findRoute(...wanted)){
      chooseRoute(...wanted);if(requested)selectFloor(Number(requested[1]));
    }
  }
  document.addEventListener('keydown',e=>{
    if(!state.active||e.key!=='Escape'||$('t-lightbox').open)return;
    if(e.target===$('t-room-query'))return;
    if(state.pane)closeContent();else leave();
  });
  window.addEventListener('pagehide',()=>{closeVideo();closeSplat();});
  return {open,leave,restoreFromAddress,state,
    resize(){if(state.active)layout.resize();},
    afterRender(){if(state.active&&!splat)layout.projectLabels();},
    isInsideSplat(){return Boolean(splat?.viewer);},
    pick(event){if(!splat)layout.pick(event);}};
};
