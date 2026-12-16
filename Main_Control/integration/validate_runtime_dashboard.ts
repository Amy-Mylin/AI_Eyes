// 只核公共入口生成的数据符合现有大屏协议；不启动服务或上传画面。
import { readFile } from 'node:fs/promises';
import { eventSchema, frameSchema } from '../../AI_Visualization/View_Code/shared/protocol.ts';

const folder = process.argv[2];
if (!folder) throw new Error('需要结果目录');
const lines = async (name: string) => (await readFile(`${folder}/${name}`, 'utf8'))
  .split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));
async function main() {
  const real = await lines('dashboard_real.jsonl');
  const fixture = await lines('dashboard_fixture.jsonl');
  let frames = 0;
  let events = 0;
  for (const [sessionId, sourceId, rows] of [
    ['runtime-real-review', 'runtime-real', real],
    ['runtime-fixture-review', 'runtime-fixture', fixture],
  ] as const) {
    let seq = 0;
    for (const row of rows) {
      const envelope = { version: 1, sessionId, sourceId, seq: ++seq, at: new Date().toISOString() };
      if (row.kind === 'frame') {
        const { imagePath, ...data } = row.data;
        const picture = await readFile(imagePath);
        frameSchema.parse({ ...envelope, ...data, width: 640, height: 480,
          mimeType: 'image/png', displayAllowed: true, dataBase64: picture.toString('base64') });
        frames++;
      } else {
        eventSchema.parse({ ...envelope, type: row.type, data: row.data });
        events++;
      }
    }
  }
  console.log(JSON.stringify({ frames, events, realRows: real.length, fixtureRows: fixture.length }));
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
