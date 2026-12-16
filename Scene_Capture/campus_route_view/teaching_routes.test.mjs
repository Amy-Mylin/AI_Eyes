import assert from 'node:assert/strict';
import test from 'node:test';
import { doors, findCrossRoute, findRoute, reachableDestinations, routeDirections, routePreviewData, searchRooms } from './teaching_routes.js';

test('房号搜索兼容全角和大小写，未知房号无结果', () => {
  for (const query of ['C503','ｃ５０３','c 503','503']) {
    assert.deepEqual(searchRooms(query).map(room=>room.name),['C503']);
  }
  assert.deepEqual(searchRooms('F505'),[]);
});

test('列表可选方向与全部室内起终点对一致，关闭的通路不算入覆盖', () => {
  for(const start of doors){
    assert.deepEqual(reachableDestinations(start),doors.filter(to=>findRoute(start,to)));
  }
  assert.deepEqual(reachableDestinations('C503'),[]);
  assert.ok(doors.every(start=>!reachableDestinations(start).includes('C102')));
  assert.deepEqual(reachableDestinations('C102',[
    {from:'C102',to:'C103'},{from:'C103',to:'C104',available:false}
  ]),['C103']);
});

test('沿原视频方向给出连廊、连续楼梯和终点，缺测时保留示意走法', () => {
  const route=findRoute('D205','C503');
  const steps=routeDirections(route);
  assert.equal(steps.length,3);
  assert.match(steps[0].text,/从 D 栋过连廊到 C 栋/);
  assert.equal(steps[1].label,'2 楼上到 5 楼');
  assert.equal(steps[2].point.name,'C503');
  assert.equal(route.distanceM,null);
  assert.equal(routeDirections(findRoute('D207','C1east'))[1].label,'2 楼下到 1 楼');
  assert.equal(findRoute('C503','D205'),null);
  const data=routePreviewData();
  assert.equal(data.live_guidance_ready,false);
  assert.equal(data.presets.length,5);
  assert.ok(data.edges.every(edge=>edge.length_m===null));
});

// 这些长度仅用于验证算法，真实地图继续使用已有视频通路。
test('实测齐备时按总长度选路，关闭、漏量或误差接近时给出对应结果', () => {
  const links=[
    {from:'D205',to:'C503',lengthM:20,errorM:0.3},
    {from:'D205',to:'C202',lengthM:9,errorM:0.1},
    {from:'C202',to:'C503',lengthM:10.6,errorM:0.2},
    {from:'C503',to:'D205'}
  ];
  const route=findRoute('D205','C503',links);
  assert.deepEqual(route.nodes.map(node=>node.name),['D205','C202','C503']);
  assert.equal(route.distanceM,19.6);
  assert.equal(route.distancesClose,true);
  const closed=links.map((edge,i)=>i===1?{...edge,available:false}:edge);
  assert.equal(findRoute('D205','C503',closed).distanceM,20);
  assert.equal(findRoute('D205','C503',closed).distancesClose,false);
  const unmeasured=links.map((edge,i)=>i===2?{...edge,lengthM:null}:edge);
  const partial=findRoute('D205','C503',unmeasured);
  assert.equal(partial.distanceM,20);
  assert.equal(partial.distanceComparison,'incomplete');
});

test('室外到 C102 只能经有依据且允许进楼的入口接续', () => {
  // 入口和坐标是测试用例。离线地图包没有发布这些数据。
  const entry={
    id:'test-entry',name:'测试入口',building:'C',open:true,direction:'in',
    evidence:{file:'test.mp4',time:10},
    outdoorNode:'step',approach:[[3,4]],inside:[[608,488],[590,488]],join:'C102'
  };
  const approach=(from,to)=>from==='start'&&to==='step'?[[1,2],[2,3]]:null;
  assert.equal(findCrossRoute('start','C102',approach).reason,'unverified');
  assert.equal(findCrossRoute('start','C102',approach,[{...entry,evidence:null}]).reason,'unverified');
  assert.equal(findCrossRoute('start','C102',approach,[{...entry,open:false}]).reason,'unavailable');
  assert.equal(findCrossRoute('start','C102',approach,[{...entry,direction:'out'}]).reason,'unavailable');
  assert.equal(findCrossRoute('wrong','C102',approach,[entry]).reason,'disconnected');
  assert.equal(findCrossRoute('start','D205',approach,[entry]).reason,'unverified');
  const {route}=findCrossRoute('start','C102',approach,[entry]);
  assert.equal(route.entranceId,'test-entry');
  assert.equal(route.entrance.file,'test.mp4');
  assert.deepEqual(route.outside,[[1,2],[2,3],[3,4]]);
  assert.deepEqual(route.segments[0].via,[[590,488]]);
  assert.equal(route.nodes.at(-1).name,'C102');
  assert.equal(route.distanceM,null);
  const onward=findCrossRoute('start','C103',approach,[entry]).route;
  assert.deepEqual(onward.nodes.map(node=>node.name),['测试入口','C102','C103']);
});
