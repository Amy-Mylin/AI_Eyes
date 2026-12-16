const { chromium } = require('C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

(async () => {
  const browser = await chromium.launch({ executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true });
  const results = [];
  try {
    for (const [label, id] of [
      ['原采集', '20261116_101600_live_11277763'],
      ['原参数回放', '20261116_103852_paced_replay_38c1d0d4'],
      ['优化640回放', '20261116_102741_paced_replay_31c27f21'],
      ['兼容480回放', '20261116_104204_paced_replay_1e8a6749'],
    ]) {
      const page = await browser.newPage({ viewport: { width: 1500, height: 960 } });
      const errors = [];
      page.on('pageerror', error => errors.push(error.message));
      const bundlePath = path.join(__dirname, '../../online_connected/web/routes.bundle.js');
      const deployed = await (await page.request.get('http://127.0.0.1:34748/routes.bundle.js')).body();
      if (!deployed.equals(fs.readFileSync(bundlePath))) throw new Error('复查页脚本与已测版本不符');
      await page.route('**/routes.bundle.js*', route => route.fulfill({ contentType: 'text/javascript',
        body: deployed.toString() + '\nwindow.savedProbe=()=>({children:model.children.length,session,type:controls.constructor.name,quaternion:camera.quaternion.toArray()});' }));
      await page.goto('http://127.0.0.1:34748/routes.html?id=' + id);
      await page.waitForFunction(record => window.savedProbe?.().children > 0 && window.savedProbe().session === record,
        id, { timeout: 45000 });
      await page.selectOption('#asset', 'final.ply');
      await page.waitForFunction(() => window.savedProbe().children > 0);
      await page.click('#overview');
      await page.waitForTimeout(150);
      await page.screenshot({ path: path.join(__dirname, label + '已存模型.jpg') });
      const before = await page.evaluate(() => window.savedProbe());
      const box = await page.locator('.view3d').boundingBox();
      await page.mouse.move(box.x + box.width * .3, box.y + box.height * .4);
      await page.mouse.down();
      await page.mouse.move(box.x + box.width * .7, box.y + box.height * .4, { steps: 12 });
      await page.mouse.up();
      await page.waitForTimeout(80);
      const after = await page.evaluate(() => window.savedProbe());
      if (errors.length || before.type !== 'TrackballControls' || before.quaternion.every((v, i) => v === after.quaternion[i]))
        throw new Error(JSON.stringify({ label, errors, before, after }));
      results.push({ label, id, errors, controller: before.type, model_loaded: true, rotated: true,
        bundle_sha256: crypto.createHash('sha256').update(deployed).digest('hex') });
      await page.close();
    }
    fs.writeFileSync(path.join(__dirname, 'saved-model-check.json'), JSON.stringify(results, null, 2));
    console.log(JSON.stringify(results));
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
