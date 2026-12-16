// @ts-nocheck
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { createHash, webcrypto } from 'node:crypto';
import { gunzipSync } from 'node:zlib';
import { test } from 'node:test';
import assert from 'node:assert/strict';

const script = readFileSync(new URL('../src/spatial-check.js', import.meta.url), 'utf8');
const png = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/pXcAAAAASUVORK5CYII=';

function result(verdict = '通过候选') {
  const unknown = verdict === '未知';
  return {
    schema: 'spatial-check-result.v1', evidence: 'depth-derived',
    verdict, reason: unknown ? '深度帧过期或时间无效' : '有限范围有深度依据',
    depth_preview: png, frame_age_s: unknown ? 1 : 0.1,
    required_width_m: 0.5,
    narrowest_observed_width_m: unknown ? null : 0.6,
    width_kind: '已观测连续空隙下界，不等于精确净宽',
    grid: unknown ? [['未知', '未知', '未知'], ['未知', '未知', '未知']]
      : [['未知', '已观测', '已观测'], ['受阻', '已观测', '已观测']],
    row_widths_m: unknown ? [null, null] : [0.6, 0.6],
    row_borders_x_m: unknown ? [null, null] : [[-0.15, 0.45], [-0.15, 0.45]],
    floor_returns_per_third: [
      [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
      [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
    ],
    obstacle_returns: [[0, 0, 0], [3, 0, 0]],
    ray_counts: [[
      [[2, 2, 2], [2, 2, 2], [2, 2, 2]],
      [[2, 2, 2], [2, 2, 2], [2, 2, 2]],
    ]],
    scope: { near_m: 1, far_m: 1.6, left_m: -0.45, right_m: 0.45,
      cell_m: 0.3, source: '测试范围' },
    body: { width_m: 0.4, height_m: 1.6, clearance_m: 0.05, source: '测试尺寸' },
    sources: { depth: '测试深度', intrinsics: '测试内参', camera_to_world: '测试姿态' },
  };
}

function resultV2(verdict = '通过候选') {
  const d = result(verdict);
  d.schema = 'spatial-check-result.v2';
  d.coordinate_frame = 'x镜头左，y上，z镜头前向地面投影；米';
  d.frame_monotonic_s = 10;
  d.evaluation_monotonic_s = verdict === '未知' ? 11 : 10.1;
  d.max_age_s = 0.5;
  d.valid_until_monotonic_s = verdict === '未知' ? null : 10.5;
  d.movement_permission = false;
  d.measured_edge_clearance_m = null;
  d.blocked_z_m = [];
  d.unknown_z_m = [];
  d.segments = [0, 1].map((r) => ({
    z_near_m: 1 + 0.3 * r,
    z_far_m: 1.3 + 0.3 * r,
    observed_gap_lower_bound_m: d.row_widths_m[r],
    observed_gap_borders_x_m: d.row_borders_x_m[r],
    body_corridor: '已观测',
  }));
  d.resolution = {
    horizontal_cell_m: 0.3, vertical_cell_m: 0.3, horizontal_subcell_m: 0.1,
    assumption: '射线之间未直接测量',
  };
  if (verdict === '未知') d.frame_age_s = 1;
  return d;
}

function page(sample = 'null') {
  const nodes = new Map();
  const element = () => ({
    hidden: false, textContent: '', src: '', style: {}, dataset: {}, children: [],
    classList: { add() {}, remove() {} },
    addEventListener(name, action) { this[name] = action; },
    replaceChildren(...children) { this.children = children; },
    removeAttribute(name) { delete this[name]; },
    setAttribute(name, value) { this[name] = value; }, querySelector() { return null; },
  });
  const document = {
    getElementById(id) {
      if (!nodes.has(id)) nodes.set(id, element());
      return nodes.get(id);
    },
    createElement: element,
    createElementNS: (_, name) => Object.assign(element(), { tagName: name }),
  };
  document.getElementById('sample').textContent = sample;
  class Image {
    set src(value) { this.value = value; }
    async decode() {
      if (this.value === 'data:image/png;base64,YmFk') throw Error('bad image');
    }
  }
  runInNewContext(script, {
    document, Image,
    Option: class { constructor(label, value) { this.label = label; this.value = value; } },
    crypto: webcrypto, TextEncoder, Uint8Array, Blob, Response,
    DecompressionStream, atob,
    fetch: async () => new Response(readFileSync(new URL(
      '../../素材/records/spatial-seven.jsonl.gz', import.meta.url,
    )), { status: 200 }),
  });
  const file = document.getElementById('file');
  return {
    get: (id) => document.getElementById(id),
    async load(data) {
      await file.change({ target: { files: [{ size: 1000, text: async () => JSON.stringify(data) }] } });
    },
    async loadRaw(value, name = 'history.jsonl') {
      await file.change({ target: { files: [{
        size: Buffer.byteLength(value), name, text: async () => value,
      }] } });
    },
  };
}

test('正常结果、未知撤销与恢复保持记录回看，网格远处在上', async () => {
  const ui = page();
  await ui.load(result());
  assert.equal(ui.get('result').hidden, false, ui.get('message').textContent);
  assert.match(ui.get('verdict').textContent, /通过候选/);
  assert.match(ui.get('age').textContent, /计算当时帧龄/);
  assert.match(ui.get('identity').textContent, /帧 ID：未提供/);
  assert.match(ui.get('grid').children[0].title, /原始行 1/);
  assert.equal(ui.get('grid').style.aspectRatio, '3 / 2');
  await ui.load(result('未知'));
  assert.match(ui.get('verdict').textContent, /未知/);
  assert.match(ui.get('width').textContent, /下界：未知/);
  await ui.load(result());
  assert.match(ui.get('verdict').textContent, /通过候选/);
});

test('损坏嵌套数组和图像撤下旧结论', async () => {
  const ui = page();
  await ui.load(result());
  const broken = result();
  delete broken.floor_returns_per_third;
  await ui.load(broken);
  assert.equal(ui.get('result').hidden, true);
  assert.match(ui.get('message').textContent, /数组不完整/);
  const image = result();
  image.depth_preview = 'data:image/png;base64,YmFk';
  await ui.load(image);
  assert.equal(ui.get('result').hidden, true);
  assert.match(ui.get('message').textContent, /预览无法显示/);
  const impossible = result();
  impossible.row_widths_m[0] = 1.2;
  await ui.load(impossible);
  assert.equal(ui.get('result').hidden, true);
  assert.match(ui.get('message').textContent, /宽度语义/);
});

test('v2 坐标左右反转，过期分段仅作原始诊断', async () => {
  const ui = page();
  await ui.load(resultV2());
  assert.equal(ui.get('result').hidden, false, ui.get('message').textContent);
  assert.match(ui.get('grid').children[0].title, /原始列 2/);
  assert.match(ui.get('axis').textContent, /x 正向为镜头左/);
  assert.match(ui.get('edge').textContent, /表面点间距：未测/);
  await ui.load(resultV2('未知'));
  assert.equal(ui.get('result').hidden, false, ui.get('message').textContent);
  assert.match(ui.get('segments').textContent, /不作有效身体通道判断/);
  const stalePass = resultV2();
  stalePass.evaluation_monotonic_s = 11;
  stalePass.frame_age_s = 1;
  stalePass.valid_until_monotonic_s = null;
  await ui.load(stalePass);
  assert.equal(ui.get('result').hidden, true);
  assert.match(ui.get('message').textContent, /v2 坐标、时钟/);
});

test('同帧阶段、量具0米和纵深位置随切帧更新；缺项与非法导入撤旧值', async () => {
  const first = resultV2();
  first.source_frame_id = 's1';
  first.session_id = 'same-session';
  first.stage_label = '两椅宽';
  first.reference_ruler = { clearance_m: 0, source: '合成量具夹具' };
  first.blocked_z_m = [1.3];
  first.unknown_z_m = [1.5];
  const second = resultV2();
  second.source_frame_id = 's2';
  second.session_id = 'same-session';
  second.frame_monotonic_s = 10.1;
  second.evaluation_monotonic_s = 10.2;
  second.valid_until_monotonic_s = 10.6;
  second.stage_label = null;
  second.reference_ruler = { clearance_m: 0.72, source: '合成卷尺夹具' };
  second.blocked_z_m = [];
  second.unknown_z_m = [1.6];
  const ui = page();
  await ui.load([first, second]);
  assert.equal(ui.get('result').hidden, false, ui.get('message').textContent);
  assert.match(ui.get('stage').textContent, /两椅宽/);
  assert.match(ui.get('ruler').textContent, /0 米/);
  assert.match(ui.get('edge').textContent, /表面点间距/);
  assert.match(ui.get('width').textContent, /连续空隙下界/);
  assert.match(ui.get('segment-summary').textContent, /1.3/);
  ui.get('next').click();
  assert.match(ui.get('stage').textContent, /未提供/);
  assert.match(ui.get('ruler').textContent, /0.72 米/);
  assert.match(ui.get('ruler').textContent, /卷尺实测净宽/);
  assert.doesNotMatch(ui.get('ruler').textContent, /0 米/);
  assert.match(ui.get('identity').textContent, /s2/);
  assert.match(ui.get('segment-summary').textContent, /1.6/);
  assert.doesNotMatch(ui.get('segment-summary').textContent, /1.3/);
  ui.get('previous').click();
  assert.match(ui.get('stage').textContent, /两椅宽/);
  const invalid = structuredClone(first);
  invalid.reference_ruler.clearance_m = '0.8';
  await ui.load(invalid);
  assert.equal(ui.get('result').hidden, true);
  assert.equal(ui.get('stage').textContent, '');
  assert.equal(ui.get('ruler').textContent, '');
  await ui.load(resultV2());
  assert.match(ui.get('stage').textContent, /未提供/);
  assert.match(ui.get('ruler').textContent, /未测/);
  await ui.load(result());
  assert.match(ui.get('ruler').textContent, /未测/);
});

test('当前主控 v2 合成结果可由页面解析', async () => {
  const sample = JSON.parse(readFileSync(new URL(
    '../../../Main_Control/spatial_check/example_synthetic/result.json',
    import.meta.url,
  ), 'utf8'));
  const ui = page();
  await ui.load(sample);
  assert.equal(ui.get('result').hidden, false, ui.get('message').textContent);
  assert.match(ui.get('verdict').textContent, /测试计算结论/);
  assert.equal(ui.get('grid').children.length, 256);
});

test('最终七帧原JSONL与数组逐帧切换，未知撤下路径，边界不越界', async () => {
  const raw = readFileSync(new URL(
    '../../../Main_Control/integration/results/spatial_closed_boundary_final_20261110/history_v2.jsonl',
    import.meta.url,
  ), 'utf8');
  assert.equal(createHash('sha256').update(raw).digest('hex'),
    '07a6b82d63503ea86002cb3d0877a7107496b888ef4f8994316079a540aaea39');
  const ui = page();
  await ui.loadRaw(raw);
  assert.equal(ui.get('result').hidden, false, ui.get('message').textContent);
  assert.equal(ui.get('scene').children.length, 7);
  assert.match(ui.get('verdict').textContent, /通过候选/);
  assert.match(ui.get('identity').textContent, /f1/);
  assert.match(ui.get('position').textContent, /翻页不续期/);
  assert.equal(ui.get('previous').disabled, true);
  ui.get('next').click();
  assert.match(ui.get('identity').textContent, /f2/);
  assert.equal(ui.get('path-view').hidden, true);
  ui.get('next').click();
  assert.match(ui.get('identity').textContent, /f3/);
  assert.match(ui.get('development').textContent, /镜头左侧绕行候选/);
  assert.equal(ui.get('path-view').hidden, false);
  assert.equal(ui.get('path-map').children[0].tagName, 'polyline');
  assert.match(ui.get('path-facts').textContent, /格尺度来源/);
  ui.get('next').click();
  assert.match(ui.get('identity').textContent, /f4/);
  assert.equal(ui.get('path-view').hidden, true);
  ui.get('scene').change({ target: { value: '5' } });
  assert.match(ui.get('identity').textContent, /f6/);
  assert.equal(ui.get('path-view').hidden, false);
  ui.get('next').click();
  assert.match(ui.get('identity').textContent, /f7/);
  assert.equal(ui.get('next').disabled, true);
  ui.get('next').click();
  assert.match(ui.get('identity').textContent, /f7/);
  ui.get('previous').click();
  assert.match(ui.get('identity').textContent, /f6/);
  const array = readFileSync(new URL(
    '../../../Main_Control/integration/results/spatial_closed_boundary_final_20261110/history_v2.json',
    import.meta.url,
  ), 'utf8');
  await ui.loadRaw(array, 'history_v2.json');
  assert.equal(ui.get('scene').children.length, 7);
});

test('内置七帧gzip按解压原字节核哈希，坏输入和异步旧导入不保留旧结果', async () => {
  const compressed = readFileSync(new URL(
    '../../素材/records/spatial-seven.jsonl.gz', import.meta.url,
  ));
  assert.equal(createHash('sha256').update(gunzipSync(compressed)).digest('hex'),
    '07a6b82d63503ea86002cb3d0877a7107496b888ef4f8994316079a540aaea39');
  const ui = page();
  await ui.get('recorded').click();
  assert.equal(ui.get('scene').children.length, 7, ui.get('message').textContent);
  assert.match(ui.get('provenance').textContent, /07a6b82d/);
  const raw = gunzipSync(compressed).toString('utf8');
  const rows = raw.trim().split(/\r?\n/);
  await ui.loadRaw([rows[1], rows[0]].join('\n'));
  assert.equal(ui.get('result').hidden, true);
  assert.match(ui.get('message').textContent, /时序倒退/);
  await ui.loadRaw(raw);
  assert.equal(ui.get('result').hidden, false);
  const invalid = JSON.parse(rows[2]);
  invalid.development_decision.spatial_source_frame_id = 'wrong';
  await ui.loadRaw(JSON.stringify(invalid));
  assert.equal(ui.get('result').hidden, true);
  assert.match(ui.get('message').textContent, /开发决策与原空间帧/);
  const expiredPath = JSON.parse(rows[2]);
  expiredPath.path_evidence_valid_until_monotonic_s =
    expiredPath.evaluation_monotonic_s - 0.001;
  expiredPath.development_decision.valid_until_monotonic_s =
    expiredPath.path_evidence_valid_until_monotonic_s;
  await ui.load(expiredPath);
  assert.equal(ui.get('path-view').hidden, true);
  assert.match(ui.get('development').textContent, /原评估时路径依据已到期/);
  let release;
  const pending = new Promise((resolve) => { release = resolve; });
  const stale = ui.get('file').change({ target: { files: [{
    size: 100, name: 'old.json', text: async () => pending,
  }] } });
  await ui.loadRaw(raw);
  release('{broken');
  await stale;
  assert.equal(ui.get('result').hidden, false);
  assert.match(ui.get('identity').textContent, /f1/);
});

test('自包含离线HTML内嵌压缩七帧，服务侧链接仅下载', async () => {
  const html = readFileSync(new URL(
    '../../素材/records/spatial-seven-review.html', import.meta.url,
  ), 'utf8');
  const sample = html.match(/<script id="sample" type="application\/json">([^<]+)<\/script>/)?.[1];
  assert.ok(sample);
  assert.doesNotMatch(html, /src="\.\/src\/spatial-check\.js"/);
  assert.doesNotMatch(html, /href="\.\/records\/spatial-seven-review\.html"/);
  const service = readFileSync(new URL('../spatial-check.html', import.meta.url), 'utf8');
  assert.match(service, /download="七帧空间离线回看.html"/);
  const ui = page(sample);
  await ui.get('recorded').click();
  assert.equal(ui.get('scene').children.length, 7, ui.get('message').textContent);
  assert.match(ui.get('badge').textContent, /合成历史记录/);
});

test('离线真实记录按钮只读取内嵌样本', async () => {
  const depthScript = readFileSync(new URL('../src/depth-observation.js', import.meta.url), 'utf8');
  const real = readFileSync(new URL(
    '../../../Big_idea/验证记录/20261109-深度区域观察/深度观察.json',
    import.meta.url,
  ), 'utf8');
  const nodes = new Map();
  const element = () => ({
    hidden: false, textContent: '', style: {}, children: [],
    addEventListener(name, action) { this[name] = action; },
    replaceChildren(...children) { this.children = children; },
    removeAttribute(name) { delete this[name]; },
  });
  const document = { getElementById(id) {
    if (!nodes.has(id)) nodes.set(id, element());
    return nodes.get(id);
  } };
  document.getElementById('sample').textContent = real;
  let fetches = 0;
  runInNewContext(depthScript, {
    document,
    Option: class { constructor(label, value) { this.label = label; this.value = value; } },
    fetch() { fetches++; throw Error('离线页不应请求网络'); },
  });
  assert.equal(document.getElementById('content').hidden, false);
  assert.equal(document.getElementById('scene').children.length, 2);
  await document.getElementById('recorded').click();
  assert.equal(fetches, 0);
  assert.equal(document.getElementById('content').hidden, false);
  assert.match(document.getElementById('provenance').textContent, /SHA-256/);
});
