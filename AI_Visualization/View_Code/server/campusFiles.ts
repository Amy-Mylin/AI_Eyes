import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { readFile, stat } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { ServerResponse } from 'node:http';
import { InputError } from './store.ts';

const projectRoot = fileURLToPath(new URL('../../../', import.meta.url));
const idPattern = /^[a-z0-9][a-z0-9-]{0,79}$/;
const batchPattern = /^[A-Za-z0-9_-]+$/;

type CatalogScene = {
  id: string; kind: string; captureBatch: string; sceneBatch: string;
  sourcePath: string; detailsUrl: string | null;
};
type Frame = { id: string; rgbSha256: string; depthSha256: string };
type Model = { name: string; sha256: string };

// 只通过已生成索引中的资产ID、原帧ID和epoch名读模块文件，不接受路径参数。
export async function serveCampusSource(
  pathname: string, distPath: string, response: ServerResponse,
): Promise<boolean> {
  if (!pathname.startsWith('/api/campus/')) return false;
  const parts = pathname.split('/').filter(Boolean);
  if (parts.length !== 5 || parts[0] !== 'api' || parts[1] !== 'campus') {
    throw new InputError(404, '校园资料入口不存在');
  }
  const [, , assetId, kind, itemId] = parts;
  if (!idPattern.test(assetId)
    || !['rgb', 'depth', 'model'].includes(kind)
    || !batchPattern.test(itemId)) {
    throw new InputError(404, '资料编号无效');
  }
  const catalog = JSON.parse(await readFile(resolve(distPath, 'campus/catalog.json'), 'utf8'));
  const scene = catalog.assets?.find((item: CatalogScene) => item.id === assetId);
  if (!scene || scene.kind !== 'scene'
    || !batchPattern.test(scene.captureBatch)
    || !batchPattern.test(scene.sceneBatch)
    || scene.detailsUrl !== `/campus/frame-index-${assetId}.json`
    || scene.sourcePath !==
      `Scene_Capture/captures/${scene.sceneBatch}/summary.json`) {
    throw new InputError(404, '资料未登记或详情不可用');
  }
  const index = JSON.parse(await readFile(
    resolve(distPath, `campus/frame-index-${assetId}.json`), 'utf8',
  ));
  if (index.schema !== 'campus-frame-index.v1' || index.assetId !== assetId
    || index.captureBatch !== scene.captureBatch) {
    throw new InputError(409, '详情索引与资料来源不匹配');
  }
  let file: string;
  let expectedHash: string;
  let mime: string;
  let downloadName: string | null = null;
  if (kind === 'model') {
    const model = (index.models as Model[]).find((item) => item.name === itemId + '.ply');
    if (!model || !/^epoch-\d+$/.test(itemId)) throw new InputError(404, '高斯模型未登记');
    file = resolve(projectRoot, 'Scene_Capture/captures', scene.sceneBatch, model.name);
    expectedHash = model.sha256;
    mime = 'application/octet-stream';
    downloadName = model.name;
  } else {
    const frame = (index.frames as Frame[]).find((item) => item.id === itemId);
    if (!frame || !/^f\d{5}$/.test(itemId)) throw new InputError(404, '原始帧未登记');
    file = resolve(projectRoot, 'Scene_Capture/captures', scene.captureBatch,
      kind, itemId + '.png');
    expectedHash = kind === 'rgb' ? frame.rgbSha256 : frame.depthSha256;
    mime = 'image/png';
    if (kind === 'depth') downloadName = itemId + '-Z16.png';
  }
  const info = await stat(file).catch(() => null);
  if (!info?.isFile() || !/^[0-9a-f]{64}$/.test(expectedHash)) {
    throw new InputError(404, '已登记原件不存在');
  }
  const hasher = createHash('sha256');
  for await (const chunk of createReadStream(file)) hasher.update(chunk);
  if (hasher.digest('hex') !== expectedHash) {
    throw new InputError(409, '原件哈希与索引不符，请重新核对资料');
  }
  response.writeHead(200, {
    'Content-Type': mime,
    'Content-Length': info.size,
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
    ...(downloadName
      ? { 'Content-Disposition': `attachment; filename="${downloadName}"` } : {}),
  });
  createReadStream(file).pipe(response);
  return true;
}
