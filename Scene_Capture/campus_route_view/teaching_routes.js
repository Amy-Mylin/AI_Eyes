// 节点位置按 B 部平面图摆放。视频和用户确认决定连通关系。
const corridor = '707ac0870083e9a60b2f6796af8a9163.mp4';
const bridge = 'f9c8dd1eb966f8eca701c250cbaa9809.mp4';
const stair = '663ea08f4a91616b88d36649355b563b.mp4';
const floor5 = 'b1e10ba2ecefb27ecff51ebd738f2278.mp4';
const fromGround = 'd6c91e8f6c4116f13507d7cbb709e31c.mp4';
const toGround = 'f6f34d942970586aea54d6f35d5f2e1d.mp4';

const point = (name, owner, floor, xy, file, time, door = false) =>
  ({name, owner, floor, xy, file, time, door});

const points = {
  C102: point('C102','C',1,[569,486],fromGround,36.5,true),
  C103: point('C103','C',1,[521,486],fromGround,61.5,true),
  C104: point('C104','C',1,[472,486],fromGround,85,true),
  C105: point('C105','C',1,[423,486],fromGround,107.5,true),
  C106: point('C106','C',1,[371,486],fromGround,129,true),
  C107: point('C107','C',1,[321,486],fromGround,151,true),
  C1west: point('一楼走廊梯口','C',1,[278,486],fromGround,156),
  C2westLanding: point('二楼连廊梯口','C',2,[278,486],fromGround,187),
  D206: point('D206','D',2,[272,354],toGround,25,true),
  D207: point('D207','D',2,[272,331],toGround,14,true),
  C1east: point('一楼开放区','C',1,[609,489],toGround,215,true),
  D205: point('D205', 'D', 2, [272,387], bridge, 70, true),
  bridge: point('二楼连廊', 'shared', 2, [282,435], bridge, 85),
  C2west: point('C 栋二楼卫生间外', 'C', 2, [291,486], corridor, 2),
  C204: point('C204', 'C', 2, [369,486], corridor, 39.5, true),
  C203: point('C203', 'C', 2, [461,486], corridor, 89.8, true),
  C202: point('C202', 'C', 2, [570,486], corridor, 167.6, true),
  C2stairs: point('C 栋二楼梯口', 'C', 2, [610,489], stair, 1),
  C3stairs: point('C 栋三楼梯口', 'C', 3, [610,489], stair, 37),
  C302: point('C302', 'C', 3, [570,486], stair, 55.6, true),
  C4stairs: point('C 栋四楼梯口', 'C', 4, [610,489], stair, 104),
  C402: point('C402', 'C', 4, [570,486], stair, 125.3, true),
  C5stairs: point('C 栋五楼梯口', 'C', 5, [610,489], stair, 178),
  C501: point('C501', 'C', 5, [575,486], stair, 201, true),
  C502: point('C502', 'C', 5, [483,486], floor5, 105.5, true),
  C503: point('C503', 'C', 5, [388,486], floor5, 150, true),
};

// 楼梯上行和连廊的拍摄方向用于当前预览，C302、C402 的来回均见于同一原片。
const edges = [
  ['C102','C103'],['C103','C104'],['C104','C105'],['C105','C106'],['C106','C107'],
  ['C107','C1west'],['C1west','C2westLanding',[],'C-west'],['C2westLanding','bridge',[[290,475]]],
  ['bridge','D205',[[276,414]]],['D205','D206'],['D206','D207'],
  ['D207','D206'],['D206','D205'],['C2stairs','C1east',[],'C-east'],
  ['D205','bridge',[[276,414]]], ['bridge','C2west',[[286,457],[291,477]]],
  ['C2west','C204'], ['C204','C203'], ['C203','C202'], ['C202','C2stairs'],
  ['C2stairs','C3stairs',[],'C-east'], ['C3stairs','C4stairs',[],'C-east'], ['C4stairs','C5stairs',[],'C-east'],
  ['C3stairs','C302'], ['C302','C3stairs'],
  ['C4stairs','C402'], ['C402','C4stairs'],
  ['C5stairs','C501'], ['C501','C502'], ['C502','C503'],
].map(([from,to,via = [],shaft,measurement]) => ({from,to,via,shaft,...measurement}));

export const doors = Object.keys(points).filter(key => points[key].door);
export const landmarks = Object.values(points);
export const doorName = id => points[id].name;
export const presets = [['D205','C503'], ['C402','C503'], ['D205','C202'], ['C102','D207'], ['D207','C1east']];

// 入口必须有同一处门槛的室外坐标、一楼图纸位置，以及从步道路点走到室内节点的依据。
export const campusEntrances = [];

// 房间卡片和下拉列表只需知道哪些地点相通，沿已收录的开放方向遍历一次即可。
export function reachableDestinations(from, links=edges) {
  const queue=[from], seen=new Set(queue);
  for(const here of queue){
    for(const edge of links){
      if(edge.available===false || edge.from!==here || seen.has(edge.to))continue;
      seen.add(edge.to);
      queue.push(edge.to);
    }
  }
  return doors.filter(id=>id!==from && seen.has(id));
}

export function searchRooms(query) {
  const code = query.normalize('NFKC').toUpperCase().replace(/\s+/g,'');
  if (!/^(?:[A-F])?\d{3}$/.test(code)) return [];
  return doors.map(id=>points[id]).filter(n=>n.name===code || n.name.slice(1)===code);
}

export function stairEvidence(shaft, lowerFloor) {
  const records = edges.filter(({from,to,shaft:id}) => id===shaft &&
    Math.min(points[from].floor,points[to].floor)===lowerFloor);
  return records.map(({from,to}) => points[from].floor+'F → '+points[to].floor+'F').join('、');
}

function cheapestPath(from,to,links,weight,skip=null){
  const pending=new Set([from]), costs=new Map([[from,0]]), previous=new Map();
  while (pending.size) {
    const here=[...pending].reduce((a,b)=>costs.get(a)<=costs.get(b)?a:b);
    if (here===to) break;
    pending.delete(here);
    for (const edge of links) {
      if (edge===skip || edge.from!==here) continue;
      const cost=costs.get(here)+weight(edge);
      if (cost>=(costs.get(edge.to)??Infinity)) continue;
      costs.set(edge.to,cost);
      previous.set(edge.to,edge);
      pending.add(edge.to);
    }
  }
  if(!previous.has(to))return null;
  const path=[];
  for (let next=to;next!==from;) {
    const edge=previous.get(next);
    path.unshift(edge);next=edge.from;
  }
  return {path,cost:costs.get(to)};
}

const hasLength = edge => Number.isFinite(edge.lengthM) && edge.lengthM > 0;

function predecessors(target, links, excluded) {
  const reached = new Set();
  if (excluded.has(target)) return reached;
  reached.add(target);
  for (const node of reached) {
    for (const edge of links) {
      if (edge.to === node && !excluded.has(edge.from)) reached.add(edge.from);
    }
  }
  return reached;
}

function routeCanUseGap(from, to, links, gap) {
  // 缺测边之前、之后必须能分别走到起终点，且不重复经过同一节点。
  // 例如从楼梯口拐到教室后必须原路折返的支路，不是去另一层的备选路线。
  const prefixNodes = predecessors(gap.from, links, new Set([gap.to, to]));
  if (!prefixNodes.has(from)) return false;
  const visited = new Set();
  function visit(node) {
    if (!prefixNodes.has(node) || visited.has(node)) return false;
    visited.add(node);
    const suffixExists = predecessors(to, links, visited).has(gap.to);
    const connected = suffixExists && (node === gap.from ||
      links.some(edge => edge.from === node && visit(edge.to)));
    visited.delete(node);
    return connected;
  }
  return visit(from);
}

function compareMeasuredRoutes(from, to, links, best) {
  const selected = new Set(best.path);
  const error = edge => Number.isFinite(edge.errorM) && edge.errorM > 0 ? edge.errorM : 0;
  // 共享段的误差抵消。把备选的独有段按下界、自身独有段按上界比较，防止误报更短。
  const costBound = edge => selected.has(edge)
    ? edge.lengthM + error(edge) : Math.max(0, edge.lengthM - error(edge));
  const upper = best.path.reduce((sum, edge) => sum + costBound(edge), 0);
  let comparison = 'single';
  for (const skip of best.path) {
    const alternate = cheapestPath(from, to, links, costBound, skip);
    if (!alternate) continue;
    if (alternate.cost <= upper + Number.EPSILON * Math.max(1, upper) * best.path.length) return 'close';
    comparison = 'shorter';
  }
  return comparison;
}

export function findRoute(from, to, links = edges) {
  if (!doors.includes(from) || !doors.includes(to) || from === to) return null;
  const open = links.filter(link=>link.available!==false && link.to!==from && link.from!==to);
  const measured = open.filter(hasLength);
  const byLength = cheapestPath(from, to, measured, edge => edge.lengthM);
  const best = byLength ?? cheapestPath(from, to, open, () => 1);
  if (!best) return null;
  const segments=best.path.map(({from:start,to:end,via = [],shaft})=>({start:points[start],end:points[end],via,shaft}));
  let distanceComparison = 'unmeasured';
  if (byLength) {
    const missingAlternative = open.some(edge => !hasLength(edge) && routeCanUseGap(from, to, open, edge));
    distanceComparison = missingAlternative ? 'incomplete' : compareMeasuredRoutes(from, to, measured, byLength);
  }
  return {from,to,nodes:[points[from],...segments.map(({end})=>end)],segments,
    distanceM:byLength?.cost ?? null,distanceComparison,distancesClose:distanceComparison==='close'};
}

export function findCrossRoute(start, to, findOutdoorPath, entrances = campusEntrances) {
  if (!doors.includes(to)) return {reason:'destination'};
  const building=points[to].owner;
  const entries=entrances.filter(entry=>entry.building===building);
  if (!entries.length) return {reason:'unverified'};
  let verifiedEntrance=false;
  let openEntrance=false;
  const pair=p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite);
  for(const entry of entries){
    const {id,name,open,direction,evidence,outdoorNode,approach,inside,join}=entry;
    const destination=points[join];
    if (!id||!name||!outdoorNode||!evidence?.file||!Number.isFinite(evidence.time)||evidence.time<0||!doors.includes(join)||
        destination.floor!==1||destination.owner!==building||
        !Array.isArray(approach)||!approach.length||!approach.every(pair)||
        !Array.isArray(inside)||!inside.length||!inside.every(pair)) continue;
    verifiedEntrance=true;
    if (open!==true || !['in','both'].includes(direction)) continue;
    openEntrance=true;
    const outdoor=findOutdoorPath(start,outdoorNode);
    const indoor=join===to?null:findRoute(join,to);
    if (!outdoor?.length || (join!==to&&!indoor)) continue;
    const gate={name,owner:building,floor:1,xy:inside[0],file:evidence.file,time:evidence.time};
    const segments=[{start:gate,end:destination,via:inside.slice(1)},...(indoor?.segments??[])];
    return {route:{from:'outdoor',to,entrance:gate,entranceId:id,
      outside:[...outdoor,...approach],nodes:[gate,destination,...(indoor?.nodes.slice(1)??[])],
      segments,distanceM:null,distancesClose:false}};
  }
  return {reason:openEntrance?'disconnected':verifiedEntrance?'unavailable':'unverified'};
}

export function routeDirections(route) {
  const steps=route.entrance?[
    {text:'沿室外步道到 '+route.entrance.name,point:route.entrance},
    {text:'从这里进入 '+route.entrance.owner+' 栋一楼',point:route.entrance}
  ]:[];
  let bridgeFrom=null;
  for (const {start,end,shaft} of route.segments) {
    if (end===points.bridge) bridgeFrom=start.owner;
    if (start===points.bridge && bridgeFrom && bridgeFrom!==end.owner) {
      const observation=bridgeFrom==='C'?{clip:fromGround,time_s:191}:{clip:bridge,time_s:85};
      steps.push({text:start.floor+' 楼从 '+bridgeFrom+' 栋过连廊到 '+end.owner+' 栋',point:start,observation});
    }
    if (!shaft) continue;
    const last=steps.at(-1);
    if (last?.shaft===shaft && last.end===start) last.end=end;
    else steps.push({shaft,point:start,end});
  }
  for (const s of steps.filter(s=>s.shaft)) {
    const up=s.end.floor>s.point.floor;
    s.label=s.point.floor+' 楼'+(up?'上到':'下到')+' '+s.end.floor+' 楼';
    const location=s.point===points.C2stairs?'C202 旁楼梯':s.point.name;
    s.text='走 '+location+'，从 '+s.label;
    // 先展示能认出梯口的画面，区分上楼来向、下楼来向，以及去 C302/C402 后折返的站位。
    if(s.point===points.C2stairs)s.observation={clip:up?corridor:toGround,time_s:179};
    if(s.point===points.C3stairs&&up)s.observation={clip:stair,time_s:59};
    if(s.point===points.C4stairs&&up)s.observation={clip:stair,time_s:135};
  }
  const end=route.nodes.at(-1);
  const arrival={text:(steps.length?'沿本层走廊到 ':'走到 ')+end.name,point:end};
  // D 栋两个相反的拍摄方向均有门牌时，选抵达该门的方向。
  const dOrder=[points.bridge,points.D205,points.D206,points.D207];
  const doorIndex=dOrder.indexOf(end);
  if(doorIndex>0){
    const outward=dOrder.indexOf(route.nodes.at(-2))<doorIndex;
    const times=outward?[211.75,231.3,239.75]:[36,25,14];
    arrival.observation={clip:outward?fromGround:toGround,time_s:times[doorIndex-1]};
  }
  steps.push(arrival);
  for(const step of steps){
    step.observation??={clip:step.point.file,time_s:step.point.time};
  }
  return steps;
}

// 计算盒查路线时使用有向路网和地标。图纸坐标仅供对照，实景资源可留在电脑上。
export function routePreviewData() {
  const entries = Object.entries(points);
  const idOf = new Map(entries.map(([id, node]) => [node, id]));
  const routes=[];
  for(const from of doors)for(const to of doors){
    const route=findRoute(from,to);
    if(!route)continue;
    const steps=routeDirections(route).map(step=>({
      text:step.text,node:idOf.get(step.point),floor:step.point.floor,
      ...(step.shaft?{shaft:step.shaft,to_floor:step.end.floor}:{}),
      observation:step.observation
    }));
    routes.push({from,to,stops:route.nodes.map(n=>idOf.get(n)),steps,
      distance_m:route.distanceM,distance_comparison:route.distanceComparison});
  }
  return {
    format: 'xmist.indoor-route-preview.v1',
    area: '教学楼 B 部（C、D 栋）',
    coordinates: {frame: 'B 部楼层示意图', units: 'plan_units', meters_per_unit: null},
    directed: true,
    live_guidance_ready: false,
    verified_navigation_routes: 0,
    entrances:campusEntrances,
    nodes: Object.fromEntries(entries.map(([id, n]) => [id, {
      name: n.name, building: n.owner, floor: n.floor, xy_plan: n.xy, selectable: n.door,
      observation: {clip: n.file, time_s: n.time}
    }])),
    edges: edges.map(({from,to,via,shaft,lengthM,errorM,available,evidence}) => ({
      from, to, kind: shaft ? 'stairs' : 'walk', via_plan: via, ...(shaft ? {shaft} : {}),
      length_m:lengthM??null, ...(available===false?{available:false}:{}),
      ...(Number.isFinite(errorM)?{length_error_m:errorM}:{}),
      ...(evidence?{measure_evidence:evidence}:{})
    })),
    routes,
    presets: presets.map(([from,to]) => {
      const route=routes.find(r=>r.from===from&&r.to===to);
      if (!route) throw new Error('预设路线缺少相连路段：' + from + ' → ' + to);
      return route;
    })
  };
}
