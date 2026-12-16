(() => {
  const get = (id) => document.getElementById(id);
  let pack,
    cell = null,
    scene = 0;
  function validStats(s) {
    return (
      s &&
      [s.total, s.valid, s.near].every(Number.isInteger) &&
      s.total > 0 &&
      s.near >= 0 &&
      s.near <= s.valid &&
      s.valid <= s.total &&
      [s.p10_m, s.median_m, s.p90_m].every((v) =>
        s.valid ? Number.isFinite(v) && v > 0 : v === null,
      )
    );
  }
  function clear(message) {
    pack = null;
    get('content').hidden = true;
    get('scenes').hidden = true;
    get('scene').replaceChildren();
    get('message').textContent = message;
    get('rgb').removeAttribute('src');
    get('mask').removeAttribute('src');
  }
  function load(data) {
    if (
      data?.schema !== 'depth-observation.v1' ||
      data.evidence !== 'recorded' ||
      data.passability !== null ||
      data.width !== 640 ||
      data.height !== 480 ||
      data.tile_px !== 40 ||
      !Number.isFinite(data.plane_m) ||
      data.plane_m <= 0 ||
      !Array.isArray(data.records) ||
      data.records.length < 1 ||
      data.records.length > 100
    )
      throw Error('记录格式或尺度无效');
    for (const r of data.records) {
      if (
        typeof r.label !== 'string' ||
        typeof r.run !== 'string' ||
        !Number.isInteger(r.index) ||
        !/^data:image\/jpeg;base64,[\w+/=]+$/.test(r.rgb) ||
        !/^data:image\/png;base64,[\w+/=]+$/.test(r.mask) ||
        !validStats(r.center) ||
        !validStats(r.whole) ||
        r.whole.total !== 640 * 480 ||
        r.center.total !== 41 * 41 ||
        !Array.isArray(r.cells) ||
        r.cells.length !== 192 ||
        !r.cells.every((s) => validStats(s) && s.total === 1600)
      )
        throw Error('采样帧内容不完整');
    }
    pack = data;
    cell = null;
    scene = 0;
    get('scene').replaceChildren(
      ...data.records.map((r, i) => new Option(r.label + ' · 帧 ' + r.index, String(i))),
    );
    get('content').hidden = false;
    get('scenes').hidden = false;
    get('message').textContent = '';
    renderScene();
  }
  function renderScene() {
    const r = pack.records[scene];
    get('rgb').src = r.rgb;
    get('mask').src = r.mask;
    get('facts').textContent =
      `记录 ${r.run} · 采样帧 ${r.index} · 观察面 ${pack.plane_m.toFixed(2)} 米（显示参数） · 全帧有效返回 ${((100 * r.whole.valid) / r.whole.total).toFixed(1)}%`;
    const hashes = r.source_sha256 && Object.entries(r.source_sha256)
      .map(([name, hash]) => `${name} SHA-256 ${hash}`).join('；');
    get('provenance').textContent =
      `深度单位 ${Number.isFinite(r.scale_m) ? r.scale_m + ' 米/单位' : '未提供'} · 配对到达间隔 ${Number.isFinite(r.arrival_gap_ms) ? r.arrival_gap_ms.toFixed(2) + ' 毫秒' : '未提供'}。原文件：${hashes || '未提供'}。原采集记录时间为单调时钟，不作日历时间解释。`;
    renderRegion();
  }
  function renderRegion() {
    const r = pack.records[scene],
      s = cell === null ? r.center : r.cells[cell];
    const x = cell === null ? 300 : (cell % 16) * 40,
      y = cell === null ? 220 : Math.floor(cell / 16) * 40,
      size = cell === null ? 41 : 40;
    Object.assign(get('selection').style, {
      left: (100 * x) / 640 + '%',
      top: (100 * y) / 480 + '%',
      width: (100 * size) / 640 + '%',
      height: (100 * size) / 480 + '%',
    });
    get('region').textContent =
      `${cell === null ? '中心' : '选中'}区域 · 像素 (${x}, ${y}) 起 ${size} × ${size}`;
    get('median').textContent = s.valid ? s.median_m.toFixed(3) + ' 米' : '未知';
    get('valid').textContent = `有效返回 ${s.valid} / ${s.total}`;
    get('near').textContent = `观察面以内 ${s.near} 像素`;
    get('band').textContent = s.valid
      ? `有效像素深度的中位数与上方读数对应，第10至90百分位为 ${s.p10_m.toFixed(3)}–${s.p90_m.toFixed(3)} 米。`
      : '此区域没有有效深度。';
  }
  let generation = 0;
  get('file').addEventListener('change', async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    const token = ++generation;
    clear('正在读取本地记录…');
    try {
      if (file.size > 32 * 1024 * 1024) throw Error('请选择小于32 MiB的观察记录');
      const data = JSON.parse(await file.text());
      if (token === generation) load(data);
    } catch (error) {
      if (token === generation) clear('读取失败，' + error.message);
    }
  });
  get('recorded').addEventListener('click', async () => {
    const token = ++generation;
    clear('正在读取已有真实记录…');
    try {
      const embedded = JSON.parse(get('sample').textContent);
      let data = embedded;
      if (!data) {
        const response = await fetch('./records/depth-observation.json');
        if (!response.ok) throw Error('内置真实记录不存在');
        data = await response.json();
      }
      if (token === generation) load(data);
    } catch (error) {
      if (token === generation) clear('读取失败，' + error.message);
    }
  });
  get('scene').addEventListener('change', (event) => {
    scene = Number(event.target.value);
    renderScene();
  });
  get('center').addEventListener('click', () => {
    cell = null;
    renderRegion();
  });
  get('depth').addEventListener('click', (event) => {
    const b = event.currentTarget.getBoundingClientRect();
    const col = Math.max(
      0,
      Math.min(15, Math.floor(((event.clientX - b.left) / b.width) * 16)),
    );
    const row = Math.max(
      0,
      Math.min(11, Math.floor(((event.clientY - b.top) / b.height) * 12)),
    );
    cell = row * 16 + col;
    renderRegion();
  });
  get('depth').addEventListener('keydown', (event) => {
    const moves = {
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
      ArrowUp: [0, -1],
      ArrowDown: [0, 1],
    };
    if (!moves[event.key]) return;
    event.preventDefault();
    const [dx, dy] = moves[event.key],
      i = cell ?? 6 * 16 + 8;
    cell =
      Math.max(0, Math.min(11, Math.floor(i / 16) + dy)) * 16 +
      Math.max(0, Math.min(15, (i % 16) + dx));
    renderRegion();
  });
  try {
    const data = JSON.parse(get('sample').textContent);
    if (data) load(data);
  } catch (error) {
    clear('读取失败，' + error.message);
  }
})();
