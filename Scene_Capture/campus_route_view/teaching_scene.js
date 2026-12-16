import { covers, groups, kinds, shaftName } from './teaching_plans.js';
import { landmarks,routeDirections } from './teaching_routes.js';
import { makeFloorConnections,drawFloorConnection,stairWalk } from './teaching_stairs.js';

// 两个楼翼的轮廓中心和一个长边确定图纸在校园中的示意位置。精确门位仍需现场配准。
const references = {
  A: [[518,484],[349,273],686],
  B: [[517,498],[482,294],561],
  C: [[456,502],[728,273],561]
};

export function createTeachingScene(host, actions) {
  const {T,scene,camera,controls,stage,buildings,world,buildingNames} = host;
  const root = new T.Group();
  root.name = '教学楼室内图层';
  scene.add(root);
  const overlay = document.getElementById('t-annotations');
  const surfaces = Object.fromEntries(Object.entries(kinds).map(([k,v]) =>
    [k,new T.MeshLambertMaterial({color:v.color,side:T.DoubleSide})]));
  const quietRoom=surfaces.room.clone();
  quietRoom.color.lerp(new T.Color(0xe9eee5),.75);
  const ink = new T.LineBasicMaterial({color:0x4f655a,transparent:true,opacity:.68});
  const missingInk = new T.LineDashedMaterial({color:0x9c8069,dashSize:1.3,gapSize:1});
  const pathPaint = new T.MeshBasicMaterial({color:0xc75420});
  const stopPaint = new T.MeshBasicMaterial({color:0xae471c});
  const arrowPaint = new T.MeshBasicMaterial({color:0xb64919,side:T.DoubleSide});
  const stairMaterials={
    recorded:new T.MeshLambertMaterial({color:0xd5a567,side:T.DoubleSide}),
    plan:new T.MeshLambertMaterial({color:0xc6c1ad,side:T.DoubleSide}),
    lift:new T.MeshBasicMaterial({color:0x9988ac,transparent:true,opacity:.12,depthWrite:false,side:T.DoubleSide}),
    treads:new T.LineBasicMaterial({color:0x796746,transparent:true,opacity:.56}),
    liftLines:new T.LineBasicMaterial({color:0x8a7998,transparent:true,opacity:.64})
  };
  const ray = new T.Raycaster();
  const bounds = new T.Box3();
  const footprints = new Map();
  for (const mesh of buildings) {
    const feature = mesh.userData.feature;
    const name = buildingNames[feature.id];
    if (!name) continue;
    const ring = feature.geometry.coordinates[0].slice(0,-1).map(p=>world(p));
    const box = new T.Box3().setFromPoints(ring);
    footprints.set(name,{ring,box,center:box.getCenter(new T.Vector3())});
  }
  const decks = new Map();
  const path = new T.Group();
  let shafts=[];
  let state, project, geometryKey='', labels=[], pickables=[];
  let visibleGap=3.3, motion=0;
  const floorY = floor => .85+(floor-1)*(state.mode==='explode' ? 20 : 3.3);
  const outsideCoords=()=>state.route?.entrance&&state.routePart==='outside'
    ?state.route.outside.map(p=>world(p,1.8)):null;

  function registration(section) {
    const [first,second] = groups[section].buildings.map(b=>footprints.get(b));
    const [[x0,y0],[x1,y1],length] = references[section];
    const width = first.box.max.x-first.box.min.x;
    const xScale = width/length;
    const endZ = x => {
      const points = first.ring.filter(p=>Math.abs(p.x-x)<width*.12);
      return points.reduce((sum,p)=>sum+p.z,0)/points.length;
    };
    const slope = (endZ(first.box.max.x)-endZ(first.box.min.x))/length;
    const skew = (second.center.x-first.center.x-(x1-x0)*xScale)/(y1-y0);
    const yScale = (second.center.z-first.center.z-(x1-x0)*slope)/(y1-y0);
    return ([x,y],height=0)=>new T.Vector3(first.center.x+(x-x0)*xScale+(y-y0)*skew,height,
      first.center.z+(x-x0)*slope+(y-y0)*yScale);
  }

  function clearGeometry(group) {
    group.traverse(obj=>obj.geometry?.dispose());
    group.clear();
  }

  function constructDeck(floor) {
    const deck = new T.Group(), edges=[], parts=new Map();
    const entries = groups[state.section].draw(floor).filter(e =>
      (!state.wing || e.owner===state.wing || e.owner==='shared') && (!state.wing || covers(state.wing,floor)));
    const line = (a,b,y) => edges.push(a.x,y,a.z,b.x,y,b.z);
    for (const entry of entries) {
      const corners = entry.outline.map(p=>project(p));
      if (entry.kind === 'void') {
        const outline = new T.LineLoop(new T.BufferGeometry().setFromPoints(corners),missingInk);
        outline.computeLineDistances(); deck.add(outline);
        continue;
      }
      const flat = ['hall','link'].includes(entry.kind);
      const height = flat ? .28 : entry.kind==='stair' ? .64 : .98;
      const shape = new T.Shape(corners.map(p=>new T.Vector2(p.x,-p.z)));
      const geometry = new T.ExtrudeGeometry(shape,{depth:height,bevelEnabled:false});
      geometry.rotateX(-Math.PI/2);
      // 同层同类空间合批，点击时按三角面索引找回房间。
      if (!parts.has(entry.kind)) parts.set(entry.kind,{pos:[],norm:[],ends:[]});
      const batch = parts.get(entry.kind);
      batch.pos.push(...geometry.attributes.position.array);
      batch.norm.push(...geometry.attributes.normal.array);
      batch.ends.push({end:batch.pos.length/9,entry});
      geometry.dispose();
      corners.forEach((p,i)=>line(p,corners[(i+1)%corners.length],height+.025));
      if (entry.kind==='stair' && corners.length===4) {
        for(let i=1;i<8;i++) line(corners[0].clone().lerp(corners[3],i/8),
          corners[1].clone().lerp(corners[2],i/8),height+.04);
      }
    }
    for(const [kind,batch] of parts) {
      const geom = new T.BufferGeometry();
      geom.setAttribute('position',new T.Float32BufferAttribute(batch.pos,3));
      geom.setAttribute('normal',new T.Float32BufferAttribute(batch.norm,3));
      const mesh = new T.Mesh(geom,surfaces[kind]);
      mesh.userData = {floor,kind,faces:batch.ends};
      deck.add(mesh); pickables.push(mesh);
    }
    if(edges.length) {
      const geom = new T.BufferGeometry();
      geom.setAttribute('position',new T.Float32BufferAttribute(edges,3));
      deck.add(new T.LineSegments(geom,ink));
    }
    if(state.section==='C' && floor>3 && state.wing!=='E') {
      const ring = footprints.get('F').ring;
      const outline=new T.Line(new T.BufferGeometry().setFromPoints([...ring,ring[0]]),missingInk);
      outline.computeLineDistances(); deck.add(outline);
    }
    return {deck,box:new T.Box3().setFromObject(deck),entries};
  }

  function tag(label,position,css,priority,action,extent=null) {
    const el=document.createElement(action?'button':'span');
    el.className='t-world-tag '+css; el.textContent=label;
    if(action) {
      el.type='button'; el.onclick=action;
      el.setAttribute('aria-label',css==='floor'?'查看 '+label:label+' · 查看');
    }
    overlay.append(el);
    labels.push({el,position,priority,extent,width:el.offsetWidth||label.length*11+13});
  }

  function makeTags(){
    overlay.replaceChildren(); labels=[];
    const outside=outsideCoords();
    if(outside){
      tag('室外起点',outside[0],'route-start',9,null);
      tag(state.route.entrance.name,outside.at(-1),'route-transfer',8,null);
      return;
    }
    for(const [floor,{deck,box,entries}] of decks) {
      if(!deck.visible) continue;
      const firstTag=labels.length;
      const y=deck.position.y+1.2;
      if(!state.level && (state.mode==='explode'||floor===5)) {
        const corners=[];
        for(const x of [box.min.x,box.max.x])for(const z of [box.min.z,box.max.z])corners.push(new T.Vector3(x,y,z));
        tag(floor+'F',corners[0],'floor',5,()=>actions.selectFloor(floor),corners);
      }
      const visibleMarks=state.section==='B' ? landmarks.filter(n=>n.floor===floor &&
        (!state.wing || n.owner===state.wing || n.owner==='shared')) : [];
      if (state.level) {
        const used=new Set();
        for(const entry of entries) {
          if(!['stair','lift','facility','room'].includes(entry.kind)||entry.label==='教室') continue;
          const id=entry.shaft || entry.owner+entry.label;
          if(used.has(id)) continue;
          used.add(id);
          const middle=new T.Box3().setFromPoints(entry.outline.map(p=>project(p,y))).getCenter(new T.Vector3());
          if(entry.shaft)tag(shaftName(entry),middle,'shaft-tag',1,()=>actions.selectConnector(entry,floor));
          else tag(entry.label,middle,'struct',0,null);
        }
      }
      if (!state.wing && (state.level || floor===5)) {
        for(const name of groups[state.section].buildings.filter(name=>covers(name,floor))) {
          const c=footprints.get(name).center.clone(); c.y=y+1.7;c.z-=6;
          tag(name+' 栋',c,'note',1,null);
        }
      }
      const endpoints=state.route ? [state.route.nodes[0],state.route.nodes.at(-1)] : [];
      const entrance=state.route?.entrance;
      if(entrance?.floor===floor)tag(entrance.name,project(entrance.xy,y+.7),'route-transfer',8,null);
      const pins=state.level ? visibleMarks : state.route ? visibleMarks.filter(n=>endpoints.includes(n))
        : visibleMarks.filter(n=>n.door&&n.owner===(state.wing||'C')).slice(0,1);
      for(const n of pins) {
        const isRoute=state.route?.nodes.includes(n);
        const side=endpoints.indexOf(n);
        const selected=n===state.room;
        const caption=side===0?'起点 '+n.name:side===1?'终点 '+n.name:n.name;
        const style=selected?'selected-room':side===0?'route-start':side===1?'route-end':isRoute?'route':'media';
        tag(caption,project(n.xy,y+.65),style,selected?10:side>=0?9:isRoute?4:3,
          ()=>n.door && /^[A-F]\d{3}$/.test(n.name)?actions.showRoom(n):actions.openPoint(n));
      }
      if(state.route){
        for(const step of routeDirections(state.route)) {
          if(!step.shaft||step.point.floor!==floor||!visibleMarks.includes(step.point))continue;
          tag(step.label,project(step.point.xy,y+2.45),'route-transfer',8,null);
        }
      }
      if(state.section==='B'&&!state.route&&state.wing!=='D'&&(floor===2||floor===5)){
        tag(floor===2?'二楼实景':'五楼实景',project([467,515],y+.65),'scene-pin',2,
          ()=>actions.openCorridor('floor'+floor));
      }
      if(state.section==='C' && floor>3 && state.wing!=='E' && state.level) {
        const c=footprints.get('F').center.clone();c.y=y;
        tag('F 栋 · 平面待补',c,'note',4,null);
      }
      for(let i=firstTag;i<labels.length;i++)labels[i].floor=floor;
    }
    labels.sort((a,b)=>b.priority-a.priority);
  }

  function projectLabels() {
    if(!root.visible) return;
    const w=stage.clientWidth,h=stage.clientHeight,placed=[];
    for(const tag of labels){
      tag.el.classList.toggle('active-point',!!state.focusMark && tag.el.textContent===state.focusMark);
      const lift=tag.floor?decks.get(tag.floor).deck.position.y-floorY(tag.floor):0;
      const screen=v=>{const p=v.clone();p.y+=lift;return p.project(camera);};
      const p=tag.extent ? tag.extent.map(screen).sort((a,b)=>a.x-b.x)[0] : screen(tag.position);
      const positionX=(p.x+1)*w/2-(tag.extent?14:0), baseY=(1-p.y)*h/2;
      const essential=tag.priority>=8;
      const x=essential?Math.max(tag.width/2+4,Math.min(w-tag.width/2-4,positionX)):positionX;
      const offsets=essential?[0,-24,24,-48,48]:state.level&&tag.priority>=2?[0,-21,21]:[0];
      tag.el.hidden=true;
      for(const offset of offsets){
        const y=(essential?Math.max(23,Math.min(h-4,baseY)):baseY)+offset;
        const rect=[x-tag.width/2,y-21,x+tag.width/2,y];
        if(rect[0]<0||rect[2]>w||y<20||y>h||Math.abs(p.z)>1)continue;
        if(placed.some(r=>rect[0]<r[2]+2 && rect[2]>r[0]-2 && rect[1]<r[3]+1 && rect[3]>r[1]-1))continue;
        tag.el.hidden=false;
        tag.el.style.left=x+'px';tag.el.style.top=y+'px';placed.push(rect);break;
      }
    }
  }

  function drawPolyline(coords,r,arrows){
    for(let i=1;i<coords.length;i++){
      const a=coords[i-1],dir=coords[i].clone().sub(a),distance=dir.length();
      if(distance<.01)continue;
      const mesh=new T.Mesh(new T.CylinderGeometry(r,r,distance,8),pathPaint);
      mesh.position.copy(a).addScaledVector(dir,.5);
      mesh.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),dir.normalize());path.add(mesh);
      if(arrows&&distance>=5){
        const mid=mesh.position.clone();mid.y+=r+.31;
        const side=new T.Vector3(-dir.z,0,dir.x);
        const points=[
          mid.clone().addScaledVector(dir,2.1),
          mid.clone().addScaledVector(dir,-1.4).addScaledVector(side,1.35),
          mid.clone().addScaledVector(dir,-1.4).addScaledVector(side,-1.35)
        ];
        path.add(new T.Mesh(new T.BufferGeometry().setFromPoints(points),arrowPaint));
      }
    }
  }

  function drawPath() {
    clearGeometry(path);
    if(state.section!=='B'||!state.route) return;
    const outside=outsideCoords();
    if(outside){drawPolyline(outside,.95,true);return;}
    const visible=n=>(!state.level||n.floor===state.level)&&(!state.wing||n.owner===state.wing||n.owner==='shared');
    for(const {start,end,via,shaft} of state.route.segments){
      const height=f=>floorY(f)+1.4;
      let coords;
      if(shaft){
        if(!visible(start)&&!visible(end))continue;
        const low=Math.min(start.floor,end.floor);
        const mesh=shafts.find(m=>m.userData.connection.lower===low&&m.userData.connection.entry.shaft===shaft);
        if(!mesh)continue;
        const flight=stairWalk(mesh.userData.connection);
        for(const p of flight)p.y=height(low)+p.y*(height(low+1)-height(low));
        if(start.floor!==low)flight.reverse();
        const a=project(start.xy,height(start.floor)),b=project(end.xy,height(end.floor));
        coords=visible(start)&&visible(end)?[a,...flight,b]:visible(start)?[a,flight[0]]:[flight.at(-1),b];
      }else{
        if(!visible(start)||!visible(end))continue;
        coords=[project(start.xy,height(start.floor)),...via.map(p=>project(p,height(start.floor))),project(end.xy,height(end.floor))];
      }
      drawPolyline(coords,start.floor===end.floor?.52:.36,!shaft);
    }
    for(const n of state.route.nodes.filter(visible)){
      const mesh=new T.Mesh(new T.SphereGeometry(.72,9,6),stopPaint);
      mesh.position.copy(project(n.xy,floorY(n.floor)+1.5));path.add(mesh);
    }
  }

  function update(next, reframe=true) {
    cancelAnimationFrame(motion);
    const from=root.visible?visibleGap:3.3;
    state=next; root.visible=true;overlay.hidden=false;
    const key=state.section+(state.wing??'');
    if(key!==geometryKey){
      clearGeometry(root);path.clear();decks.clear();pickables=[];geometryKey=key;
      project=registration(state.section);
      for(let i=1;i<=5;i++){const d=constructDeck(i);decks.set(i,d);root.add(d.deck);}
      shafts=makeFloorConnections(T,decks,project).map(link=>drawFloorConnection(T,link,stairMaterials));
      for(const mesh of shafts)root.add(mesh);
      root.add(path);
    }
    bounds.makeEmpty();
    const outside=outsideCoords();
    for(const [floor,{deck,box}] of decks){
      deck.visible=!outside&&(!state.level||state.level===floor);
      deck.position.y=floorY(floor);
      if(deck.visible)bounds.union(box.clone().translate(deck.position));
    }
    if(outside)bounds.setFromPoints(outside);
    path.scale.y=1;path.position.y=0;
    for(const mesh of pickables)if(mesh.userData.kind==='room'){
      mesh.material=state.route?quietRoom:surfaces.room;
    }
    drawPath();makeTags();
    if(reframe) focus();
    const target=state.mode==='explode'?20:3.3;
    const tween=!outside&&!state.level&&Math.abs(from-target)>.05&&!matchMedia('(prefers-reduced-motion: reduce)').matches;
    const started=performance.now();
    function spread(now){
      const t=tween?Math.min(1,(now-started)/280):1;
      visibleGap=target+(from-target)*Math.pow(1-t,3);
      for(const [floor,{deck}] of decks)deck.position.y=.85+(floor-1)*visibleGap;
      for(const mesh of shafts){
        const {lower,entry}=mesh.userData.connection;
        mesh.visible=!outside&&!state.level;
        mesh.position.y=decks.get(lower).deck.position.y+(entry.kind==='lift'?.98:.64);
        mesh.scale.y=visibleGap;
      }
      // 连线和楼层、门口标注共用同一层间距，展开时不穿离楼板。
      path.scale.y=visibleGap/target;path.position.y=(.85+1.4)*(1-path.scale.y);
      host.render();
      if(t<1)motion=requestAnimationFrame(spread);
    }
    spread(started);
  }
  function focus() {
    if(!state||bounds.isEmpty())return;
    const center=bounds.getCenter(new T.Vector3());
    const offset=state.mode==='top'?new T.Vector3(0,240,.01):
      state.level?new T.Vector3(-48,145,143):new T.Vector3(-76,97,158);
    controls.target.copy(center);camera.position.copy(center).add(offset);camera.zoom=1;
    camera.lookAt(center);controls.enableRotate=state.mode!=='top';
    camera.updateMatrixWorld();resize();controls.update();
  }
  function resize() {
    if(!state||bounds.isEmpty()||!stage.clientHeight)return;
    const ratio=stage.clientWidth/stage.clientHeight;
    const center=bounds.getCenter(new T.Vector3());
    const right=new T.Vector3().setFromMatrixColumn(camera.matrixWorld,0);
    const up=new T.Vector3().setFromMatrixColumn(camera.matrixWorld,1);
    let half=14;
    for(const x of [bounds.min.x-4,bounds.max.x])for(const y of [bounds.min.y,bounds.max.y])
      for(const z of [bounds.min.z,bounds.max.z]){
        const d=new T.Vector3(x,y,z).sub(center);
        half=Math.max(half,Math.abs(d.dot(up))*1.13,Math.abs(d.dot(right))*1.18/ratio);
      }
    camera.left=-half*ratio;camera.right=half*ratio;camera.top=half;camera.bottom=-half;camera.updateProjectionMatrix();
  }
  function pick(event) {
    const rect=stage.getBoundingClientRect();
    ray.setFromCamera(new T.Vector2((event.clientX-rect.left)/rect.width*2-1,1-(event.clientY-rect.top)/rect.height*2),camera);
    const hit=ray.intersectObjects([...pickables.filter(m=>m.parent.visible),...shafts.filter(m=>m.visible)],false)[0];
    if(!hit)return;
    const link=hit.object.userData.connection;
    if(link){actions.selectConnector(link.entry,link.lower,link.upper);return;}
    const {floor,faces}=hit.object.userData;
    const entry=faces.find(f=>hit.faceIndex<f.end)?.entry;
    if(entry?.shaft){actions.selectConnector(entry,floor);return;}
    if(!state.level){actions.selectFloor(floor);return;}
    if(entry)actions.selectSpace(entry);
  }
  root.visible=false;
  return {update,resize,focus,projectLabels,pick,root,
    adjacent(entry,floor){return shafts.map(m=>m.userData.connection).filter(c=>c.entry.shaft===entry.shaft&&(c.lower===floor||c.upper===floor));},
    hide(){cancelAnimationFrame(motion);root.visible=false;overlay.hidden=true;overlay.replaceChildren();labels=[];state=null;}};
}
