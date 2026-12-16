(() => {
  const el = (id) => document.getElementById(id);
  let generation = 0;
  let records = [];
  let selected = 0;
  const num = (x) => typeof x === 'number' && Number.isFinite(x);
  const source = (x) => typeof x === 'string' && x.trim();
  const opt = (x) => source(x) ? x : '未提供';
  const matrix = (x, rows, cols, check) => Array.isArray(x) && x.length === rows
    && x.every((row) => Array.isArray(row) && row.length === cols && row.every(check));
  const triplet = (x) => Array.isArray(x) && x.length === 3
    && x.every((v) => Number.isInteger(v) && v >= 0);
  const width = (x) => x === null || num(x) && x >= 0;
  const border = (x) => x === null || Array.isArray(x) && x.length === 2
    && x.every(num) && x[0] < x[1];

  function clear(message) {
    records = [];
    el('result').hidden = true;
    el('sequence-tools').hidden = true;
    el('preview').removeAttribute('src');
    el('grid').replaceChildren();
    el('path-map').replaceChildren();
    el('path-view').hidden = true;
    el('development').textContent = '';
    for (const id of ['stage', 'verdict', 'reason', 'width', 'edge',
      'ruler', 'segment-summary']) el(id).textContent = '';
    el('provenance').textContent = '';
    el('cell-info').textContent = '';
    el('message').textContent = message;
  }

  function validate(d) {
    if (!['spatial-check-result.v1', 'spatial-check-result.v2'].includes(d?.schema)
      || !['depth-derived', 'synthetic-depth-derived'].includes(d.evidence)
      || !['未知', '暂停', '受阻', '空间不足', '通过候选', '绕行候选'].includes(d.verdict)
      || d.verdict === '绕行候选' && !d.development_decision
      || !source(d.reason) || !/^data:image\/png;base64,[\w+/=]+$/.test(d.depth_preview)
      || !Array.isArray(d.grid) || d.grid.length < 1 || d.grid.length > 100
      || !Array.isArray(d.grid[0]) || d.grid[0].length < 1 || d.grid[0].length > 100) {
      throw Error('空间结果缺少有效版本、判断或深度图');
    }
    const rows = d.grid.length, cols = d.grid[0].length, s = d.scope, b = d.body;
    if (!matrix(d.grid, rows, cols, (x) => ['未知', '受阻', '已观测'].includes(x))
      || !Array.isArray(d.row_widths_m) || d.row_widths_m.length !== rows || !d.row_widths_m.every(width)
      || !Array.isArray(d.row_borders_x_m) || d.row_borders_x_m.length !== rows || !d.row_borders_x_m.every(border)
      || !matrix(d.floor_returns_per_third, rows, cols, triplet)
      || !matrix(d.obstacle_returns, rows, cols, (x) => Number.isInteger(x) && x >= 0)
      || !Array.isArray(d.ray_counts) || d.ray_counts.length < 1
      || !d.ray_counts.every((band) => matrix(band, rows, cols, triplet))) {
      throw Error('空间结果的网格、宽度或计数数组不完整');
    }
    if (!s || !num(s.near_m) || !num(s.far_m) || s.near_m < 0 || s.far_m <= s.near_m
      || !num(s.left_m) || !num(s.right_m) || s.right_m <= s.left_m
      || !num(s.cell_m) || s.cell_m <= 0 || !source(s.source)
      || !b || !(b.width_m === null && d.schema.endsWith('.v2') || num(b.width_m) && b.width_m > 0)
      || !(b.height_m === null && d.schema.endsWith('.v2') || num(b.height_m) && b.height_m > 0)
      || !(b.clearance_m === null && d.schema.endsWith('.v2') || num(b.clearance_m) && b.clearance_m >= 0)
      || !source(b.source)
      || !(d.required_width_m === null && d.schema.endsWith('.v2')
        || num(d.required_width_m) && d.required_width_m > 0)
      || !width(d.narrowest_observed_width_m) || !source(d.width_kind)
      || !d.width_kind.includes('下界') || !d.sources
      || !['depth', 'intrinsics', 'camera_to_world'].every((key) => source(d.sources[key]))
      || d.required_width_m !== null && b.width_m !== null && b.clearance_m !== null
        && Math.abs(d.required_width_m - b.width_m - 2 * b.clearance_m) > 0.002
      || Math.abs((s.far_m - s.near_m) / s.cell_m - rows) > 0.02
      || Math.abs((s.right_m - s.left_m) / s.cell_m - cols) > 0.02
      || d.row_widths_m.some((w, i) => {
        const edge = d.row_borders_x_m[i];
        return (w === null) !== (edge === null)
          || w !== null && (w > s.right_m - s.left_m + 0.002
            || edge[0] < s.left_m - 0.002 || edge[1] > s.right_m + 0.002
            || Math.abs(w - (edge[1] - edge[0])) > 0.002);
      })
      || d.narrowest_observed_width_m !== null
        && d.narrowest_observed_width_m > s.right_m - s.left_m + 0.002
      || d.verdict === '通过候选' && d.narrowest_observed_width_m === null) {
      throw Error('检查范围、人体参数、宽度语义或标定来源不完整');
    }
    if (d.schema === 'spatial-check-result.v2') {
      if (!['x镜头左，y上，z镜头前向地面投影；米',
        'x正向镜头左、负向镜头右；y正向上；z正向镜头前向地面投影；米'].includes(d.coordinate_frame)
        || d.stage_label != null && typeof d.stage_label !== 'string'
        || d.reference_ruler != null && (
          typeof d.reference_ruler !== 'object'
          || Array.isArray(d.reference_ruler)
          || d.reference_ruler.clearance_m != null
            && (!num(d.reference_ruler.clearance_m)
              || d.reference_ruler.clearance_m < 0))
        || !num(d.frame_monotonic_s) || !num(d.evaluation_monotonic_s)
        || !num(d.max_age_s) || d.max_age_s <= 0
        || !(d.valid_until_monotonic_s === null || num(d.valid_until_monotonic_s))
        || !num(d.frame_age_s) || d.movement_permission !== false
        || !(d.measured_edge_clearance_m === null
          || num(d.measured_edge_clearance_m) && d.measured_edge_clearance_m > 0)
        || !Array.isArray(d.blocked_z_m) || !d.blocked_z_m.every(num)
        || !Array.isArray(d.unknown_z_m) || !d.unknown_z_m.every(num)
        || !Array.isArray(d.segments) || d.segments.length !== rows
        || !d.segments.every((segment, r) => num(segment.z_near_m)
          && num(segment.z_far_m)
          && Math.abs(segment.z_near_m - (s.near_m + r * s.cell_m)) < 0.002
          && Math.abs(segment.z_far_m - (s.near_m + (r + 1) * s.cell_m)) < 0.002
          && width(segment.observed_gap_lower_bound_m)
          && border(segment.observed_gap_borders_x_m)
          && ['未知', '受阻', '已观测'].includes(segment.body_corridor))
        || !d.resolution || !num(d.resolution.horizontal_cell_m)
        || !num(d.resolution.vertical_cell_m)
        || !num(d.resolution.horizontal_subcell_m)
        || !source(d.resolution.assumption)
        || Math.abs(d.frame_age_s - (d.evaluation_monotonic_s - d.frame_monotonic_s)) > 0.002
        || (d.frame_age_s < 0 || d.frame_age_s > d.max_age_s)
          && (d.verdict !== '未知' || d.narrowest_observed_width_m !== null
            || d.valid_until_monotonic_s !== null)
        || d.valid_until_monotonic_s !== null
          && Math.abs(d.valid_until_monotonic_s - d.frame_monotonic_s - d.max_age_s) > 0.002) {
        throw Error('v2 坐标、时钟、身体通道分段或分辨率不完整');
      }
      validateDevelopment(d);
    }
  }

  function validateDevelopment(d) {
    const decision = d.development_decision;
    if (!decision) return;
    const actionNames = {
      advance: 'STRAIGHT', detour_left: 'DETOUR_LEFT',
      detour_right: 'DETOUR_RIGHT', wait: 'WAIT', observe: 'OBSERVE',
    };
    const action = decision.action;
    const candidate = ['advance', 'detour_left', 'detour_right'].includes(action);
    const expectedVerdict = action === 'advance' ? '通过候选'
      : action === 'detour_left' || action === 'detour_right' ? '绕行候选'
        : action === 'wait' ? '暂停' : '未知';
    const frame = decision.spatial_source_frame_id;
    const path = decision.candidate_path_xz_m;
    if (decision.schema !== 'spatial-development-decision.v1'
      || !Object.hasOwn(actionNames, action)
      || !source(frame) || !source(decision.session_id)
      || frame !== (d.source_frame_id || frame)
      || decision.session_id !== d.session_id
      || decision.reason !== d.reason
      || d.action_candidate !== actionNames[action]
      || d.verdict !== expectedVerdict
      || JSON.stringify(d.candidate_path_xz_m) !== JSON.stringify(path)
      || d.movement_permission !== false
      || candidate && (
        !Array.isArray(path) || path.length < 2
        || !source(decision.pose_source_frame_id)
        || decision.pose_source_frame_id !== frame
        || d.pose_source_frame_id !== frame
        || decision.reference_epoch !== d.map_reference_epoch
        || !Number.isInteger(decision.reference_epoch)
        || decision.coordinate_frame !== 'task_ground_x_left_z_forward'
        || decision.age_origin !== d.age_origin
        || !['offline_injected', 'host_monotonic'].includes(decision.age_origin)
        || decision.synthetic !== (d.synthetic === true)
        || !d.map_scope || !source(d.map_scope.source)
        || !source(d.map_scope.cell_source)
        || ![d.map_scope.x_min_m, d.map_scope.x_max_m,
          d.map_scope.z_min_m, d.map_scope.z_max_m, d.map_scope.cell_m].every(num)
        || d.map_scope.x_min_m >= d.map_scope.x_max_m
        || d.map_scope.z_min_m >= d.map_scope.z_max_m
        || d.map_scope.cell_m <= 0
        || !path.every((point) => Array.isArray(point) && point.length === 2
          && point.every(num)
          && point[0] >= d.map_scope.x_min_m && point[0] <= d.map_scope.x_max_m
          && point[1] >= d.map_scope.z_min_m && point[1] <= d.map_scope.z_max_m)
        || !num(d.path_evidence_valid_until_monotonic_s)
        || decision.valid_until_monotonic_s !== null
          && !num(decision.valid_until_monotonic_s)
        || decision.synthetic === true && !num(decision.valid_until_monotonic_s)
        || decision.valid_until_monotonic_s !== null
          && decision.valid_until_monotonic_s > d.path_evidence_valid_until_monotonic_s + 0.000001
      )
      || !candidate && path !== null) {
      throw Error('开发决策与原空间帧、坐标、路径或期限不一致');
    }
  }

  function render(d) {
    validate(d);
    const s = d.scope, b = d.body, cols = d.grid[0].length;
    const v2 = d.schema === 'spatial-check-result.v2';
    const synthetic = d.synthetic === true || d.evidence === 'synthetic-depth-derived';
    const expired = v2 && (d.frame_age_s < 0 || d.frame_age_s > d.max_age_s);
    const originalPathDeadline = num(d.development_decision?.valid_until_monotonic_s)
      ? Math.min(d.development_decision.valid_until_monotonic_s,
        d.path_evidence_valid_until_monotonic_s)
      : d.path_evidence_valid_until_monotonic_s;
    const originalPathExpired = Array.isArray(d.development_decision?.candidate_path_xz_m)
      && num(originalPathDeadline)
      && d.evaluation_monotonic_s >= originalPathDeadline;
    el('message').textContent = '';
    el('result').hidden = false;
    el('preview').src = d.depth_preview;
    el('badge').textContent = synthetic
      ? '合成历史记录 · 非当前判断'
      : '记录回看 · 非当前通行判断';
    el('stage').textContent = '本帧阶段：' + (v2 && source(d.stage_label)
      ? d.stage_label : '未提供');
    el('verdict').textContent = (synthetic ? '原测试计算结论：' : '原记录计算结论：')
      + d.verdict + (originalPathExpired ? '（原评估时路径已失效）' : '');
    el('reason').textContent = (originalPathExpired ? '原始理由，已失效：' : '') + d.reason;
    el('age').textContent = '计算当时帧龄：' + (num(d.frame_age_s) ? d.frame_age_s + ' 秒' : '未提供')
      + '；当前帧龄无法由此文件判断';
    el('clock').textContent = v2
      ? '采集单调时钟 ' + d.frame_monotonic_s + ' 秒；计算单调时钟 '
        + d.evaluation_monotonic_s + ' 秒；计算时最大帧龄 ' + d.max_age_s
        + ' 秒；有效至单调时钟 ' + (d.valid_until_monotonic_s ?? '未给出')
        + ' 秒。这些不是日历时间，也不证明当前仍有效。'
      : 'v1 未提供可核对的时钟域、最大帧龄和截止时间。';
    el('identity').textContent = '帧 ID：' + opt(d.source_frame_id || d.frame_id)
      + '；采集时间：' + opt(d.captured_at)
      + '；计算时间：' + opt(d.evaluated_at) + '；时钟域：' + opt(d.clock_domain)
      + '。缺少可信实时更新及撤销事件。';
    if (d.development_decision) {
      el('identity').textContent = '原帧：'
        + opt(d.development_decision.spatial_source_frame_id)
        + '；原评估单调时钟：' + d.evaluation_monotonic_s
        + ' 秒；原 session：' + opt(d.development_decision.session_id)
        + '；epoch：' + (d.development_decision.reference_epoch ?? '未提供')
        + '。只作保存记录检查，不用当前时间续期。';
    }
    el('width').textContent = '已观测连续空隙下界：' + (d.narrowest_observed_width_m ?? '未知')
      + ' 米；人体要求宽度：' + (d.required_width_m ?? '未提供')
      + (d.required_width_m === null ? '' : ' 米') + '。' + d.width_kind;
    el('edge').textContent = v2
      ? '双侧可见表面点间距：' + (d.measured_edge_clearance_m ?? '未测')
        + (d.measured_edge_clearance_m === null ? '' : ' 米')
        + '；' + (d.measured_edge_clearance_kind || '非完整边缘净宽')
        + '；本结果不授予行走许可。'
      : '两侧物体精确边缘净宽：未提供；行走许可：未提供。';
    const ruler = v2 && d.reference_ruler && d.reference_ruler.clearance_m;
    el('ruler').textContent = '本帧卷尺实测净宽：'
      + (num(ruler) ? ruler + ' 米' : '未测')
      + (v2 && source(d.reference_ruler?.source)
        ? '；来源：' + d.reference_ruler.source : '');
    el('segment-summary').textContent = v2
      ? '原始纵深诊断：受阻起点 '
        + (d.blocked_z_m.length ? d.blocked_z_m.join('、') + ' 米' : '无记录')
        + '；未知起点 '
        + (d.unknown_z_m.length ? d.unknown_z_m.join('、') + ' 米' : '无记录')
        + '。仅限本帧有限范围。'
      : '受阻/未知纵深位置：未提供。';
    el('range').textContent = '有限范围：前方 ' + s.near_m + '–' + s.far_m
      + ' 米，横向 ' + s.left_m + '–' + s.right_m + ' 米；每格 ' + s.cell_m
      + ' 米。来源：' + s.source + '。范围外及未测连接段未知。';
    el('body').textContent = '人体占用宽 ' + (b.width_m ?? '未提供')
      + ' 米，高 ' + (b.height_m ?? '未提供') + ' 米；单侧余量 '
      + (b.clearance_m ?? '未提供') + ' 米。来源：' + b.source + '。';
    el('segments').textContent = v2
      ? (expired ? '原始分段诊断（计算时帧龄无效，不作有效身体通道判断）：'
        : '计算当时身体通道分段：')
        + d.segments.map((segment, r) => '原始行 ' + r + '，前方 '
          + segment.z_near_m + '–' + segment.z_far_m + ' 米：'
          + segment.body_corridor).join('；')
        + '。受阻起点 ' + (d.blocked_z_m.join('、') || '无')
        + ' 米；未知起点 ' + (d.unknown_z_m.join('、') || '无') + ' 米。'
      : 'v1 未提供身体通道各段状态和受阻/未知纵深位置。';
    el('resolution').textContent = v2
      ? '网格分辨率：横向 ' + d.resolution.horizontal_cell_m + ' 米，高度分层 '
        + d.resolution.vertical_cell_m + ' 米，横向子格 '
        + d.resolution.horizontal_subcell_m + ' 米。'
        + d.resolution.assumption
      : 'v1 未提供分层分辨率和射线间未测空间说明。';
    el('sources').replaceChildren(...Object.entries(d.sources).map(([key, value]) => {
      const p = document.createElement('p');
      p.textContent = key + '：' + value;
      return p;
    }));
    el('axis').textContent = '上方远处 ' + s.far_m + ' 米；下方近处 ' + s.near_m
      + ' 米。' + (v2
        ? '镜头左 x=' + s.right_m + ' 米，镜头右 x=' + s.left_m
          + ' 米；x 正向为镜头左。'
        : '横向数值范围 x=' + s.left_m + ' 至 ' + s.right_m
          + ' 米；v1 未提供物理左右方向。')
      + '原始行 0 为近处。';
    el('grid').style.gridTemplateColumns = 'repeat(' + cols + ',1fr)';
    el('grid').style.aspectRatio = cols + ' / ' + d.grid.length;
    // 结果按近到远存储；反转绘制行序，保留原始行号供追溯。
    el('grid').replaceChildren(...d.grid.flatMap((_, i) => {
      const r = d.grid.length - 1 - i;
      return d.grid[r].map((_, i) => {
        const c = v2 ? cols - 1 - i : i;
        const state = d.grid[r][c];
        const button = document.createElement('button');
        button.className = 'cell';
        button.dataset.state = state;
        button.type = 'button';
        button.title = '原始行 ' + r + '、原始列 ' + c + '，前方 '
          + (s.near_m + r * s.cell_m).toFixed(2) + '–'
          + (s.near_m + (r + 1) * s.cell_m).toFixed(2) + ' 米，横向 '
          + (s.left_m + c * s.cell_m).toFixed(2) + '–'
          + (s.left_m + (c + 1) * s.cell_m).toFixed(2) + ' 米：' + state;
        button.setAttribute('aria-label', button.title);
        button.addEventListener('click', () => {
          el('grid').querySelector('.selected')?.classList.remove('selected');
          button.classList.add('selected');
          const floor = d.floor_returns_per_third[r][c].join('/');
          const rays = d.ray_counts.map((band) => band[r][c].join('/')).join('；');
          el('cell-info').textContent = button.title + '。地面每三分格返回 ' + floor
            + '；分高度射线每三分格 ' + rays + '；障碍返回 '
            + d.obstacle_returns[r][c] + '。本段连续空隙下界 '
            + (d.row_widths_m[r] ?? '未知') + ' 米，横向边界 '
            + (d.row_borders_x_m[r]?.join(' 至 ') ?? '未知') + ' 米。';
        });
        return button;
      });
    }));
    el('cell-info').textContent = '点击网格查看坐标、原始行及测量计数。';
    renderDevelopment(d);
  }

  function renderDevelopment(d) {
    const decision = d.development_decision;
    const path = decision?.candidate_path_xz_m;
    const scope = d.map_scope;
    const deadline = num(decision?.valid_until_monotonic_s)
      ? Math.min(decision.valid_until_monotonic_s,
        d.path_evidence_valid_until_monotonic_s)
      : d.path_evidence_valid_until_monotonic_s;
    const withinOriginalEvaluation = num(deadline) && num(d.evaluation_monotonic_s)
      && d.evaluation_monotonic_s < deadline;
    const candidate = ['advance', 'detour_left', 'detour_right'].includes(decision?.action)
      && ['通过候选', '绕行候选'].includes(d.verdict)
      && Array.isArray(path) && path.length >= 2
      && withinOriginalEvaluation && d.movement_permission === false
      && scope && num(scope.x_min_m) && num(scope.x_max_m)
      && num(scope.z_min_m) && num(scope.z_max_m)
      && scope.x_min_m < scope.x_max_m && scope.z_min_m < scope.z_max_m
      && path.every((point) => Array.isArray(point) && point.length === 2
        && point.every(num) && point[0] >= scope.x_min_m
        && point[0] <= scope.x_max_m && point[1] >= scope.z_min_m
        && point[1] <= scope.z_max_m);
    const side = decision?.action === 'detour_left' ? '镜头左侧绕行候选'
      : decision?.action === 'detour_right' ? '镜头右侧绕行候选'
        : decision?.action === 'advance' ? '直行候选' : '';
    const historical = '原路径依据截止：' + (num(deadline) ? deadline + ' 秒' : '未提供')
      + '；均为保存的原单调时钟，不是现在的通行许可。';
    el('development').textContent = candidate
      ? side + '。' + decision.reason + '。' + historical
      : (Array.isArray(path) && !withinOriginalEvaluation
        ? '原评估时路径依据已到期，方向和路径已撤下。'
        : '本帧无可展示候选方向或路径。')
        + (decision?.reason ? '原因：' + decision.reason + '。' : '')
        + historical + '旧路径已撤下。';
    el('path-map').replaceChildren();
    el('path-view').hidden = !candidate;
    if (!candidate) return;
    const length = path.slice(1).reduce((total, point, index) => {
      const last = path[index];
      return total + Math.hypot(point[0] - last[0], point[1] - last[1]);
    }, 0);
    el('path-facts').textContent = side + ' · ' + path.length + ' 点，长 '
      + length.toFixed(3) + ' 米；地图范围 x '
      + scope.x_min_m + '～' + scope.x_max_m + ' 米，z '
      + scope.z_min_m + '～' + scope.z_max_m + ' 米；网格 '
      + scope.cell_m + ' 米。地图来源：' + scope.source
      + '；格尺度来源：' + (scope.cell_source || '未提供')
      + '。' + (d.synthetic === true ? '合成历史记录' : '录制历史记录')
      + '；movement_permission=false。';
    const svg = el('path-map');
    svg.setAttribute('viewBox', '0 0 ' + (scope.x_max_m - scope.x_min_m + 0.2)
      + ' ' + (scope.z_max_m - scope.z_min_m + 0.2));
    svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
    const coords = ([x, z]) => [
      scope.x_max_m - x + 0.1, scope.z_max_m - z + 0.1,
    ];
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
    line.setAttribute('points', path.map((point) => coords(point).join(',')).join(' '));
    line.setAttribute('fill', 'none');
    line.setAttribute('stroke', '#f6cf86');
    line.setAttribute('stroke-width', '0.025');
    const [sx, sy] = coords(path[0]);
    const [ex, ey] = coords(path[path.length - 1]);
    const start = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    for (const [key, value] of Object.entries({ cx: sx, cy: sy, r: 0.045, fill: '#6bd4b4' }))
      start.setAttribute(key, String(value));
    const end = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    for (const [key, value] of Object.entries({
      x: ex - 0.045, y: ey - 0.045, width: 0.09, height: 0.09, fill: '#f6cf86',
    })) end.setAttribute(key, String(value));
    svg.replaceChildren(line, start, end);
  }

  function parse(text) {
    const trimmed = text.trim();
    if (!trimmed) throw Error('结果文件为空');
    if (trimmed.startsWith('[')) return JSON.parse(trimmed);
    try {
      return JSON.parse(trimmed);
    } catch {
      return trimmed.split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));
    }
  }

  async function load(text, provenance, current) {
    const parsed = parse(text);
    const items = Array.isArray(parsed) ? parsed : [parsed];
    if (!items.length || items.length > 100) throw Error('记录帧数无效');
    let lastTime = -Infinity;
    let lastFrameTime = -Infinity;
    let session = null;
    let evidence = null;
    const ids = new Set();
    for (const item of items) {
      validate(item);
      if (items.length > 1) {
        const id = item.development_decision?.spatial_source_frame_id
          || item.source_frame_id || item.frame_id;
        if (!source(id) || ids.has(id)
          || !num(item.evaluation_monotonic_s)
          || item.evaluation_monotonic_s <= lastTime
          || !num(item.frame_monotonic_s)
          || item.frame_monotonic_s <= lastFrameTime
          || !source(item.session_id)
          || session !== null && session !== item.session_id
          || evidence !== null && evidence !== item.evidence) {
          throw Error('序列存在混合来源、重复帧或时序倒退');
        }
        ids.add(id);
        lastTime = item.evaluation_monotonic_s;
        lastFrameTime = item.frame_monotonic_s;
        session = item.session_id;
        evidence = item.evidence;
      }
    }
    // 全部预览解码后一次提交；旧异步读取不能覆盖新选择。
    await Promise.all(items.map(async (item) => {
      const preview = new Image();
      preview.src = item.depth_preview;
      try { await preview.decode(); }
      catch { throw Error('原深度预览无法显示，输入图像未核对'); }
    }));
    if (current !== generation) return;
    records = items;
    selected = 0;
    el('scene').replaceChildren(...items.map((item, index) => {
      const id = item.development_decision?.spatial_source_frame_id
        || item.source_frame_id || item.frame_id || '单帧';
      return new Option((index + 1) + ' / ' + items.length + ' · ' + id
        + ' · ' + item.verdict, String(index));
    }));
    el('sequence-tools').hidden = items.length <= 1;
    el('provenance').textContent = provenance + '；逐帧只读历史记录。';
    show(0);
  }

  function show(index) {
    if (index < 0 || index >= records.length) return;
    selected = index;
    render(records[index]);
    el('scene').value = String(index);
    el('previous').disabled = index === 0;
    el('next').disabled = index === records.length - 1;
    el('position').textContent = '第 ' + (index + 1) + ' / '
      + records.length + ' 帧；翻页不续期';
  }

  async function unpackGzip(bytes) {
    if (typeof DecompressionStream !== 'function')
      throw Error('此浏览器不支持 gzip 解压，请直接导入原 JSONL');
    return new Response(new Blob([bytes]).stream()
      .pipeThrough(new DecompressionStream('gzip'))).text();
  }

  async function savedText() {
    const embedded = el('sample').textContent.trim();
    if (embedded && embedded !== 'null') {
      const binary = atob(embedded);
      const bytes = Uint8Array.from(binary, (char) => char.charCodeAt(0));
      return verifySaved(await unpackGzip(bytes));
    }
    const response = await fetch('./records/spatial-seven.jsonl.gz');
    if (!response.ok) throw Error('保存的七帧记录未找到');
    return verifySaved(await unpackGzip(await response.arrayBuffer()));
  }

  async function verifySaved(text) {
    if (!globalThis.crypto?.subtle)
      throw Error('此环境不能核对保存记录 SHA-256，请导入原 JSONL');
    const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
    const hash = Array.from(new Uint8Array(digest), (byte) =>
      byte.toString(16).padStart(2, '0')).join('');
    if (hash !== '07a6b82d63503ea86002cb3d0877a7107496b888ef4f8994316079a540aaea39')
      throw Error('保存七帧的 SHA-256 不匹配，已撤下旧结果');
    return text;
  }

  el('file').addEventListener('change', async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    const current = ++generation;
    clear('正在读取本地结果…');
    try {
      if (file.size > 24 * 1024 * 1024) throw Error('结果文件超过 24 MiB');
      await load(await file.text(), '本地文件 ' + file.name, current);
    } catch (error) {
      if (current === generation) clear('读取失败：' + error.message);
    }
  });
  el('recorded').addEventListener('click', async () => {
    const current = ++generation;
    clear('正在读取保存的七帧…');
    try {
      await load(await savedText(),
        '冻结源 SHA-256 07a6b82d63503ea86002cb3d0877a7107496b888ef4f8994316079a540aaea39',
        current);
    } catch (error) {
      if (current === generation) clear('读取失败：' + error.message);
    }
  });
  el('previous').addEventListener('click', () => show(selected - 1));
  el('next').addEventListener('click', () => show(selected + 1));
  el('scene').addEventListener('change', (event) => show(Number(event.target.value)));
  if (el('sample').textContent.trim() !== 'null')
    el('recorded').click();
})();
