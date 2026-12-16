import { readFile, writeFile } from 'node:fs/promises';
import { PlyLoader } from '../gpu_view/node_modules/@mkkellogg/gaussian-splats-3d/build/gaussian-splats-3d.module.js';

// 此库的离线格式转换只使用 window 的计时器。
globalThis.window = { setTimeout };
const [input, output, expectedCount, minimumAlpha = '1'] = process.argv.slice(2);
const ply = await readFile(input);
const buffer = ply.buffer.slice(ply.byteOffset, ply.byteOffset + ply.byteLength);
const packed = await PlyLoader.loadFromFileData(buffer, Number(minimumAlpha), 2, true, 1);
if (packed.getSplatCount() !== Number(expectedCount)) {
  throw new Error('高斯数量不符，打包 ' + packed.getSplatCount() + '，原记录 ' + expectedCount);
}
await writeFile(output, Buffer.from(packed.bufferData));
