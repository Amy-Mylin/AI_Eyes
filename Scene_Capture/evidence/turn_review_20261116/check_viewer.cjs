const { chromium } = require('C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const fs = require('fs');
const path = require('path');

(async () => {
  const root = __dirname;
  const browser = await chromium.launch({
    executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true,
    args: ['--use-angle=d3d11'],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1500, height: 960 } });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    if (!process.argv.includes('--deployed')) await page.route('http://127.0.0.1:34742/', route => route.fulfill({
      contentType: 'text/html',
      body: fs.readFileSync(path.join(root, '../../online_connected/web/index.html'), 'utf8'),
    }));
    const bundle = fs.readFileSync(path.join(root, '../../online_connected/web/viewer.bundle.js'), 'utf8');
    await page.route('**/viewer.bundle.js*', route => route.fulfill({
      contentType: 'text/javascript',
      body: bundle + '\nwindow.viewerProbe=()=>({position:camera.position.toArray(),up:camera.up.toArray(),quaternion:camera.quaternion.toArray(),target:controls.target.toArray(),type:controls.constructor.name});',
    }));
    await page.goto('http://127.0.0.1:34742/');
    try {
      await page.waitForFunction(() => /机位|三角面|照片贴图/.test(document.querySelector('#map').textContent), null, { timeout: 40000 });
    } catch (error) {
      console.log(JSON.stringify({ errors, map: await page.locator('#map').textContent(), status: await page.locator('#status').textContent() }));
      await page.screenshot({ path: path.join(root, 'viewer-failed.jpg') });
      throw error;
    }
    await page.click('#full');
    const probe = () => page.evaluate(() => window.viewerProbe());
    const box = await page.locator('canvas').boundingBox();
    const start = await probe();
    const samples = [start];
    async function drag(vertical = false, button = 'left') {
      const x = box.x + box.width * .3;
      const y = box.y + box.height * .35;
      await page.mouse.move(x, y);
      await page.mouse.down({ button });
      await page.mouse.move(x + (vertical ? 0 : box.width * .4), y + (vertical ? box.height * .4 : 0), { steps: 18 });
      await page.mouse.up({ button });
      await page.waitForTimeout(50);
      samples.push(await probe());
    }
    for (let i = 0; i < 12; i++) await drag();
    await page.screenshot({ path: path.join(root, '自由旋转查看.jpg') });
    for (let i = 0; i < 16; i++) await drag(true);
    const released = await probe();
    await page.waitForTimeout(600);
    const stopped = await probe();
    const delta = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));
    const angles = samples.slice(1).map((sample, i) => {
      const dot = Math.abs(sample.quaternion.reduce((sum, v, k) => sum + v * samples[i].quaternion[k], 0));
      return 2 * Math.acos(Math.min(1, dot)) * 180 / Math.PI;
    });
    const orbitDistance = state => delta(state.position, state.target);
    const beforePan = await probe();
    await drag(false, 'right');
    const afterPan = await probe();
    await page.mouse.wheel(0, 180);
    await page.waitForTimeout(150);
    const afterZoom = await probe();
    await page.click('#front');
    const front = await probe();
    await page.click('#full');
    await page.screenshot({ path: path.join(root, '原采集完整模型.jpg') });
    const result = {
      controller: start.type, errors,
      horizontal_degrees: angles.slice(0, 12).reduce((a, b) => a + b, 0),
      vertical_degrees: angles.slice(12).reduce((a, b) => a + b, 0),
      minimum_up_dot: Math.min(...samples.map(s => s.up.reduce((sum, v, i) => sum + v * start.up[i], 0))),
      movement_after_release_m: delta(released.position, stopped.position),
      pan_m: delta(beforePan.target, afterPan.target),
      zoom_distance_changed: Math.abs(orbitDistance(afterPan) - orbitDistance(afterZoom)) > .01,
      front_target_distance_m: orbitDistance(front),
      finite: samples.every(s => [...s.position, ...s.up, ...s.target].every(Number.isFinite)),
    };
    fs.writeFileSync(path.join(root, 'viewer-check.json'), JSON.stringify(result, null, 2));
    console.log(JSON.stringify(result));
    if (errors.length || result.horizontal_degrees < 360 || result.vertical_degrees < 360 ||
        result.minimum_up_dot > -.8 || result.movement_after_release_m > 1e-6 || result.pan_m < .01 ||
        !result.zoom_distance_changed || !result.finite) throw new Error('查看器交互核验未通过');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
