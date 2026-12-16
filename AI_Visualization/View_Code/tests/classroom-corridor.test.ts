import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { orientedCorridorGrid, validCorridorEvidence } from '../shared/classroomCorridor.ts';

const sourceRef = 'box-session:epoch1:7';
const evidence = {
  sourceRef, profileId: 'profile-candidate-1',
  scope: [-0.5, 0.5, 0.6, 2.0], analysisHeightM: 1.8,
  observedCells: 8, totalCells: 12, completeHeightCells: 10,
  floorCells: 9, missingFloorCells: 3, missingHeightCells: 2,
  blockedCells: 2, measuredEdgeSeparationM: null,
  status: 'unknown', movementPermission: false,
};

test('教室空间摘要只接纳完整、同帧、自洽且非行动许可的计数', () => {
  assert.equal(validCorridorEvidence(evidence, sourceRef), true);
  assert.equal(validCorridorEvidence(evidence, 'box-session:epoch1:8'), false);
  assert.equal(validCorridorEvidence({ ...evidence, profileId: '' }, sourceRef), false);
  assert.equal(validCorridorEvidence({ ...evidence, floorCells: undefined }, sourceRef), false);
  assert.equal(validCorridorEvidence({ ...evidence, analysisHeightM: Infinity }, sourceRef), false);
  assert.equal(validCorridorEvidence({ ...evidence, scope: [-0.5, 0.5, 2, 0.6] }, sourceRef), false);
  assert.equal(validCorridorEvidence({ ...evidence, observedCells: 13 }, sourceRef), false);
  assert.equal(validCorridorEvidence({ ...evidence, floorCells: 7 }, sourceRef), false);
  assert.equal(validCorridorEvidence({ ...evidence, missingHeightCells: 3 }, sourceRef), false);
  assert.equal(validCorridorEvidence({ ...evidence, blockedCells: 5 }, sourceRef), false);
  assert.equal(validCorridorEvidence({ ...evidence, measuredEdgeSeparationM: NaN }, sourceRef), false);
  assert.equal(validCorridorEvidence({ ...evidence, status: 'clear' }, sourceRef), false);
  assert.equal(validCorridorEvidence({ ...evidence, movementPermission: true }, sourceRef), false);
});

test('真实 SDK70 空间结果构造摘要，独立覆盖计数与俯视朝向相符', () => {
  const result = JSON.parse(readFileSync(new URL(
    '../../../Main_Control/spatial_check/results/depth_quality_20261113T040510256095Z/review/corridor_result.json',
    import.meta.url), 'utf8'));
  const grid = result.grid as ('已观测' | '受阻' | '未知')[][];
  const total = grid.length * grid[0].length;
  const observed = grid.flat().filter((cell) => cell === '已观测').length;
  const blocked = grid.flat().filter((cell) => cell === '受阻').length;
  const floor = result.floor_returns_per_third.flat()
    .filter((thirds: number[]) => thirds.every((count) => count >= 1)).length;
  const height = grid.flatMap((row, r) => row.map((_, c) =>
    result.ray_counts.every((layer: number[][][]) =>
      layer[r][c].every((count) => count >= 1)))).filter(Boolean).length;
  const centerLine = {
    observedSegments: result.segments.filter((segment: { body_corridor: string }) =>
      segment.body_corridor === '已观测').length,
    blockedSegments: result.segments.filter((segment: { body_corridor: string }) =>
      segment.body_corridor === '受阻').length,
    unknownSegments: result.segments.filter((segment: { body_corridor: string }) =>
      segment.body_corridor === '未知').length,
    totalSegments: result.segments.length,
    issues: [],
  };
  const summary = {
    sourceRef, profileId: '彩绘墙姿态候选',
    scope: [result.scope.left_m, result.scope.right_m,
      result.scope.near_m, result.scope.far_m],
    analysisHeightM: result.analysis_height_m,
    observedCells: observed, totalCells: total,
    completeHeightCells: height, floorCells: floor,
    missingFloorCells: total - floor, missingHeightCells: total - height,
    blockedCells: blocked, measuredEdgeSeparationM: result.measured_edge_clearance_m,
    centerLine, grid, bodyParametersStatus: 'pending',
    status: 'unknown', movementPermission: false,
  };
  assert.deepEqual([total, observed, floor, height, blocked], [180, 101, 148, 131, 78]);
  assert.equal(centerLine.observedSegments, 10);
  assert.equal(validCorridorEvidence(summary, sourceRef), true);
  const oriented = orientedCorridorGrid(grid);
  assert.equal(oriented[0][0], grid.at(-1)?.at(-1));
  assert.equal(oriented.at(-1)?.at(-1), grid[0][0]);
});

test('中心列位置、原因和三态网格必须与同一范围计数一致', () => {
  const base = {
    ...evidence,
    centerLine: {
      observedSegments: 1, blockedSegments: 1, unknownSegments: 1,
      totalSegments: 3,
      issues: [
        { zNearM: 0.6, zFarM: 1.0666666666666667,
          status: 'blocked', reasons: ['本段有障碍'] },
        { zNearM: 1.5333333333333332, zFarM: 2,
          status: 'unknown', reasons: ['出口地面不足'] },
      ],
    },
  };
  const grid = [
    ['已观测', '已观测', '受阻', '已观测'],
    ['已观测', '已观测', '已观测', '受阻'],
    ['未知', '已观测', '未知', '已观测'],
  ];
  assert.equal(validCorridorEvidence(base, sourceRef), true);
  assert.equal(validCorridorEvidence({ ...base, centerLine: {
    ...base.centerLine, observedSegments: 2,
  } }, sourceRef), false);
  assert.equal(validCorridorEvidence({ ...base, centerLine: {
    ...base.centerLine, issues: [base.centerLine.issues[0]],
  } }, sourceRef), false);
  assert.equal(validCorridorEvidence({ ...base, centerLine: {
    ...base.centerLine, issues: [base.centerLine.issues[0], {
      ...base.centerLine.issues[1], zNearM: 1.4,
    }],
  } }, sourceRef), false);
  assert.equal(validCorridorEvidence({ ...base, grid: [
    ['已观测', '受阻'], ['未知', '已观测'],
  ] }, sourceRef), false);
  const withGrid = { ...base, scope: [-0.5, 0.5, 0.6, 2], grid };
  assert.equal(validCorridorEvidence(withGrid, sourceRef), true);
  assert.equal(validCorridorEvidence({ ...withGrid, centerLine: {
    ...base.centerLine,
    issues: [{ ...base.centerLine.issues[0], status: 'unknown' },
      base.centerLine.issues[1]],
  } }, sourceRef), false);
});
