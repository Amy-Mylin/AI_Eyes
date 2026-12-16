// 只核公开空间和引导投影与大屏合同；不启动服务。
import { readFile } from 'node:fs/promises';
import { eventSchema, frameSchema } from '../../AI_Visualization/View_Code/shared/protocol.ts';

async function main() {
  const folder = process.argv[2];
  if (!folder) throw new Error('需要空间结果目录');
  const rows = (await readFile(`${folder}/dashboard.jsonl`, 'utf8'))
    .split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));
  let events = 0;
  let frames = 0;
  let detours = 0;
  for (const row of rows) {
    const envelope = { version: 1, sessionId: 'spatial-fixture-schema',
      sourceId: 'integration-spatial-fixture', seq: events + frames + 1,
      at: new Date().toISOString() };
    if (row.kind === 'frame') {
      const { imagePath, ...data } = row.data;
      const picture = await readFile(imagePath);
      frameSchema.parse({ ...envelope, ...data, mimeType: 'image/png',
        displayAllowed: true, dataBase64: picture.toString('base64') });
      frames++;
    } else {
      eventSchema.parse({ ...envelope, type: row.type, data: row.data });
      if (row.type === 'spatial' && row.data.developmentDecision?.action === 'detour_left') detours++;
      events++;
    }
  }
  if (frames !== 7 || detours < 1) throw new Error('七帧或公开绕行投影缺失');
  console.log(JSON.stringify({ frames, events, detours }));
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
