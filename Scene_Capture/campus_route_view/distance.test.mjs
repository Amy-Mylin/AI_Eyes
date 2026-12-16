import assert from 'node:assert/strict';
import test from 'node:test';
import { findRoute, routePreviewData } from './teaching_routes.js';

// 测试专用长度，均不写入发布路网。
test('实拍路网上 C302 和 C402 门口的往返支路缺测，主路仍可给出全长', () => {
  const routeData = routePreviewData();
  const main = routeData.presets.find(route => route.from === 'D205' && route.to === 'C503');
  const links = routeData.edges.map(edge => ({
    ...edge, lengthM: ['C302', 'C402'].some(room => room === edge.from || room === edge.to) ? null : 1
  }));
  const route = findRoute(main.from, main.to, links);
  assert.equal(route.distanceM, main.stops.length - 1);
  assert.equal(route.distanceComparison, 'single');
});

test('折返到此前经过的另一节点也不构成备选走法', () => {
  const links = [
    {from:'D205', to:'C202', lengthM:5},
    {from:'C202', to:'C203', lengthM:5},
    {from:'C203', to:'C503', lengthM:5},
    {from:'C203', to:'C204', lengthM:null},
    {from:'C204', to:'C202', lengthM:1}
  ];
  const route = findRoute('D205','C503',links);
  assert.equal(route.distanceM, 15);
  assert.equal(route.distanceComparison, 'single');
});

test('存在未量捷径时优先显示完整实测路线，并明确比较未完成', () => {
  const links = [
    {from:'D205', to:'C503'},
    {from:'D205', to:'C202', lengthM:12},
    {from:'C202', to:'C503', lengthM:7}
  ];
  const route = findRoute('D205','C503',links);
  assert.deepEqual(route.nodes.map(node => node.name), ['D205','C202','C503']);
  assert.equal(route.distanceM, 19);
  assert.equal(route.distanceComparison, 'incomplete');
  const onlyUnknown = findRoute('D205','C503',[links[0]]);
  assert.equal(onlyUnknown.distanceM, null);
  assert.equal(onlyUnknown.distanceComparison, 'unmeasured');
  const closedShortcut = findRoute('D205','C503',[{...links[0],available:false}, ...links.slice(1)]);
  assert.equal(closedShortcut.distanceM, 19);
  assert.equal(closedShortcut.distanceComparison, 'single');
});

test('比较会抵消共同段误差，也会检查数值较长但误差与本路线重叠的备选', () => {
  const links = [
    {from:'D205', to:'C202', lengthM:100, errorM:50},
    {from:'C202', to:'C503', lengthM:10},
    {from:'C202', to:'C203', lengthM:6},
    {from:'C203', to:'C503', lengthM:6}
  ];
  assert.equal(findRoute('D205','C503',links).distanceComparison, 'shorter');
  links.push({from:'C202',to:'C204',lengthM:10,errorM:7},
             {from:'C204',to:'C503',lengthM:6});
  const route = findRoute('D205','C503',links);
  assert.equal(route.distanceM, 110);
  assert.equal(route.distanceComparison, 'close');
  assert.equal(route.distancesClose, true);
});
