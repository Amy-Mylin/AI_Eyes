import assert from 'node:assert/strict';
import test from 'node:test';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import type { AddressInfo } from 'node:net';
import { fileURLToPath } from 'node:url';
import { createDashboardServer } from '../server/http.ts';

test('隔离端口可打开校园页、同源索引与真实高斯预览', async () => {
  const { server, shutdown } = createDashboardServer({
    token: 'isolated-campus-read-only-check',
    distPath: fileURLToPath(new URL('../dist/', import.meta.url)),
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  try {
    const page = await fetch(base + '/campus.html');
    assert.equal(page.status, 200);
    assert.match(await page.text(), /路线与场景/);
    const catalog = await (await fetch(base + '/campus/catalog.json')).json();
    assert.equal(catalog.schema, 'campus-display-index.v1');
    assert.equal(catalog.locations[0].id, 'indoor-20261109-165408');
    const route = catalog.assets.find((item: { kind: string }) => item.kind === 'route');
    const scene = catalog.assets.find((item: { kind: string }) => item.kind === 'scene');
    assert.equal(route.pointsXZ.length, 4);
    assert.equal(route.cameraPathLengthM, 0.0938);
    assert.equal(scene.files.gaussian.count, 2);
    assert.equal(scene.files.color.count, 112);
    const preview = await fetch(base + scene.previewUrl);
    assert.equal(preview.status, 200);
    assert.equal(preview.headers.get('content-type'), 'image/jpeg');
    const sha = createHash('sha256').update(Buffer.from(await preview.arrayBuffer())).digest('hex');
    assert.equal(sha, scene.previewSha256);
    const detail = await (await fetch(base + scene.detailsUrl)).json();
    assert.equal(detail.schema, 'campus-frame-index.v1');
    assert.equal(detail.frames.length, 112);
    assert.equal(detail.models.length, 2);
    assert.equal(detail.models[0].vertices, 198170);
    assert.equal(detail.models[1].vertices, 195233);
    const frame = detail.frames[0];
    assert.equal(frame.id, 'f00000');
    const rgb = await fetch(base + `/api/campus/${scene.id}/rgb/${frame.id}`);
    assert.equal(rgb.status, 200);
    assert.equal(rgb.headers.get('content-type'), 'image/png');
    assert.equal(createHash('sha256').update(Buffer.from(await rgb.arrayBuffer())).digest('hex'),
      frame.rgbSha256);
    const depthPreview = await fetch(base +
      `/campus/depth-previews/${scene.id}/${frame.id}.png`);
    assert.equal(depthPreview.status, 200);
    assert.equal(depthPreview.headers.get('content-type'), 'image/png');
    const z16 = await fetch(base + `/api/campus/${scene.id}/depth/${frame.id}`);
    assert.equal(z16.status, 200);
    assert.match(z16.headers.get('content-disposition') || '', /f00000-Z16.png/);
    assert.equal(createHash('sha256').update(Buffer.from(await z16.arrayBuffer())).digest('hex'),
      frame.depthSha256);
    const model = await fetch(base + detail.models[0].url);
    assert.equal(model.status, 200);
    assert.match(model.headers.get('content-disposition') || '', /epoch-1.ply/);
    assert.equal(createHash('sha256').update(Buffer.from(await model.arrayBuffer())).digest('hex'),
      detail.models[0].sha256);
    assert.equal((await fetch(base + `/api/campus/${scene.id}/rgb/f99999`)).status, 404);
    assert.equal((await fetch(base + '/api/campus/unknown/rgb/f00000')).status, 404);
  } finally {
    const closed = once(server, 'close');
    shutdown();
    server.closeAllConnections();
    await closed;
  }
});
