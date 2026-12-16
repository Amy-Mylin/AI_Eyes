import { stairEvidence } from './teaching_routes.js';

// 每段在两层图牌的同一梯井内绘制。水平轮廓来自图纸，折返形式、踏步数和高度是示意。
export function makeFloorConnections(T,decks,project) {
  const links=[];
  for (const [lower,{entries}] of decks) {
    const upperEntries=decks.get(lower+1)?.entries;
    if (!upperEntries) continue;
    for (const entry of entries.filter(e=>e.shaft)) {
      const upper=upperEntries.find(e=>e.shaft===entry.shaft && e.kind===entry.kind);
      if (!upper) continue;
      const corners=e=>[0,1,2,3].map(i=>project(e.outline[(i+e.entrySide)%4]));
      const bottom=corners(entry), top=corners(upper);
      function sample(u,v,t) {
        const plane=c=>c[0].clone().lerp(c[1],u).lerp(c[3].clone().lerp(c[2],u),v);
        const p=plane(bottom).lerp(plane(top),t);
        p.y=t;
        return p;
      }
      const link={entry,lower,upper:lower+1,sample,evidence:stairEvidence(entry.shaft,lower)};
      links.push(link);
    }
  }
  return links;
}

const firstLane=[.04,.47], returnLane=[.53,.96];
const near=.09, far=.81, stepsPerFlight=8;

// 用同一个梯口和平台布置生成路线的折点，保证路线落在对应梯段上。
export function stairWalk(link) {
  const mid = ([a,b])=>(a+b)/2;
  const a=mid(firstLane), b=mid(returnLane);
  const run=(far-near)/stepsPerFlight, rise=.5/stepsPerFlight;
  // 线经过每级踏步的前缘，即使楼层拉开也始终在梯面上方。
  return [[a,near,0],[a,near,rise],[a,far-run,.5],[a,.90,.5],[b,.90,.5],
    [b,far,.5],[b,far,.5+rise],[b,near+run,1],[b,near,1]]
    .map(([u,v,t])=>link.sample(u,v,t));
}

export function drawFloorConnection(T,link,materials) {
  const {entry,sample}=link;
  const elevator=entry.kind==='lift';
  const surface=[],edges=[];
  function quad(a,b,c,d) {
    for(const p of [a,b,c,a,c,d]) surface.push(p.x,p.y,p.z);
  }
  function edge(a,b){edges.push(a.x,a.y,a.z,b.x,b.y,b.z);}
  if(elevator) {
    for(const [u,v,nu,nv] of [[.12,.12,.88,.12],[.88,.12,.88,.88],[.88,.88,.12,.88],[.12,.88,.12,.12]]){
      const a=sample(u,v,0),b=sample(nu,nv,0),c=sample(nu,nv,1),d=sample(u,v,1);
      quad(a,b,c,d);edge(a,d);
    }
  } else {
    function flight([left,right],v0,v1,start) {
      const count=stepsPerFlight;
      for(let i=0;i<count;i++){
        const front=v0+(v1-v0)*i/count,back=v0+(v1-v0)*(i+1)/count;
        const low=start+i/(2*count),high=start+(i+1)/(2*count);
        const a=sample(left,front,high),b=sample(right,front,high);
        const c=sample(right,back,high),d=sample(left,back,high);
        const a0=sample(left,front,low),b0=sample(right,front,low);
        quad(a,b,c,d);quad(a0,b0,b,a);
        // 两侧接斜向梯板，远看仍能辨认整段楼梯的折向。
        quad(a0,a,d,sample(left,back,high-.032));
        quad(b0,b,c,sample(right,back,high-.032));
        edge(a,b);
      }
    }
    flight(firstLane,near,far,0);
    flight(returnLane,far,near,.5);
    const a=sample(.04,far,.5),b=sample(.96,far,.5),c=sample(.96,.99,.5),d=sample(.04,.99,.5);
    quad(a,b,c,d);edge(a,b);edge(b,c);edge(c,d);edge(d,a);
  }
  function geometry(array){
    const g=new T.BufferGeometry();
    g.setAttribute('position',new T.Float32BufferAttribute(array,3));
    return g;
  }
  const g=geometry(surface);g.computeVertexNormals();
  const mesh=new T.Mesh(g,elevator?materials.lift:link.evidence?materials.recorded:materials.plan);
  mesh.name=entry.shaft+' · '+link.lower+'F–'+link.upper+'F';
  mesh.userData.connection=link;
  mesh.add(new T.LineSegments(geometry(edges),elevator?materials.liftLines:materials.treads));
  return mesh;
}
