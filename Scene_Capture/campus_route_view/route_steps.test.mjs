import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { doors, findRoute, presets, routeDirections, routePreviewData } from './teaching_routes.js';

const recordings=JSON.parse(readFileSync(new URL('./teaching_recordings.json',import.meta.url),'utf8'));
const recordingByFile=new Map(recordings.map(recording=>[recording.file,recording]));

function stepSources(from,to){
  return routeDirections(findRoute(from,to)).map(({observation})=>[
    recordingByFile.get(observation.clip).asset,observation.time_s
  ]);
}

test('连廊方向、梯口和终点各有对应的原片时刻',()=>{
  assert.deepEqual(stepSources('D205','C503'),[
    ['D栋二楼经连廊至C栋卫生间.mp4',85],
    ['C栋二楼卫生间至C202走廊.mp4',179],
    ['C栋五楼C501至C503走廊.mp4',150]
  ]);
  assert.deepEqual(stepSources('C102','D207'),[
    ['C栋一楼经楼梯至D栋二楼.mp4',156],
    ['C栋一楼经楼梯至D栋二楼.mp4',191],
    ['C栋一楼经楼梯至D栋二楼.mp4',239.75]
  ]);
  assert.deepEqual(stepSources('D207','C1east').slice(1),[
    ['D栋二楼经C202下至一楼.mp4',179],
    ['D栋二楼经C202下至一楼.mp4',215]
  ]);
  assert.equal(stepSources('C402','C503')[0][1],135);
  assert.equal(stepSources('C302','C503')[0][1],59);
});

test('盒端导出全部可达有向配对，步骤与网页一致，保留五个原预设',()=>{
  const data=JSON.parse(JSON.stringify(routePreviewData()));
  const byPair=new Map(data.routes.map(r=>[r.from+'-'+r.to,r]));
  assert.equal(byPair.size,data.routes.length);
  assert.deepEqual(data.presets,presets.map(([from,to])=>byPair.get(from+'-'+to)));
  assert.ok(byPair.has('C103-C503'));
  assert.ok(!byPair.has('C503-C103'));
  let count=0;
  for(const from of doors)for(const to of doors){
    const route=findRoute(from,to);
    const row=byPair.get(from+'-'+to);
    assert.equal(Boolean(row),Boolean(route));
    if(!route)continue;
    count++;
    assert.deepEqual(row.stops.map(id=>data.nodes[id].name),route.nodes.map(n=>n.name));
    assert.equal(row.distance_m,route.distanceM);
    assert.equal(row.distance_comparison,route.distanceComparison);
    const steps=routeDirections(route);
    assert.equal(row.steps.length,steps.length);
    steps.forEach((step,i)=>{
      const exported=row.steps[i];
      const observation=step.observation;
      assert.equal(exported.text,step.text);
      assert.deepEqual(exported.observation,observation);
      assert.ok(row.stops.includes(exported.node));
      assert.equal(data.nodes[exported.node].name,step.point.name);
      assert.equal(exported.floor,step.point.floor);
      assert.equal(exported.to_floor,step.end?.floor);
      assert.ok(recordingByFile.has(observation.clip));
      assert.ok(Number.isFinite(observation.time_s)&&observation.time_s>=0);
    });
  }
  assert.equal(count,data.routes.length);
});
