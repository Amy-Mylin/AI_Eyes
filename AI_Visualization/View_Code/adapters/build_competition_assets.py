"""只从已核比赛原型复制阶段一所需小素材和来源索引。"""

import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / '比赛展示原型/assets'
OUTPUT = ROOT / 'AI_Visualization/素材/competition'
WEARABLE = ROOT / (
    'Main_Control/integration/results/wearable_first_20261115/'
    'classroom_live_20261115T064209Z_62d5'
)
EVENTS = WEARABLE / 'events.jsonl'
GAUSSIAN = ROOT / (
    'Scene_Capture/captures/20261109_165408/reconstruction/fit/'
    'eval_2100/f00055.png'
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    content = (SOURCE / 'data.js').read_text(encoding='utf-8').strip()
    if not content.startswith('globalThis.DEMO = ') or not content.endswith(';'):
        raise ValueError('比赛原型数据版本不匹配')
    data = json.loads(content[len('globalThis.DEMO = '):-1])
    if (data.get('schema') != 'ai-eyes-recorded-competition-assets.v1'
            or [item['seq'] for item in data['frames']] != [3435, 3439, 3580]):
        raise ValueError('历史帧来源不匹配')
    rows = [json.loads(line) for line in EVENTS.read_text(
        encoding='utf-8').splitlines() if line]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for frame in data['frames']:
        seq = frame['seq']
        if (digest(WEARABLE / f'{seq:06}.jpg') != frame['sourceSha256']['rgb']
                or digest(WEARABLE / f'{seq:06}.png') != frame['sourceSha256']['z16']):
            raise ValueError(f'历史原帧{seq}哈希不匹配')
        item = dict(frame)
        receipts = [row for row in rows if row.get('kind') == 'audio'
                    and row.get('sourceSeq') == seq]
        if item['spoken']:
            if (len(receipts) != 2 or receipts[0]['state'] != 'started'
                    or receipts[1]['state'] != item['receipt']
                    or any(row['session'] != data['sourceSession']
                           or row['sourceEpoch'] != item['sourceEpoch']
                           or row['sourceSeq'] != seq for row in receipts)):
                raise ValueError(f'第{seq}帧的音频事件归属不可信')
            item['audioEvent'] = {
                'session': receipts[0]['session'],
                'sourceEpoch': receipts[0]['sourceEpoch'],
                'sourceSeq': seq,
                'started': {'seq': receipts[0]['seq'], 'boxNs': receipts[0]['boxNs'],
                            'state': receipts[0]['state'], 'text': receipts[0]['text']},
                'terminal': {'seq': receipts[1]['seq'], 'boxNs': receipts[1]['boxNs'],
                             'state': receipts[1]['state'], 'text': receipts[1]['text']},
            }
        else:
            if receipts: raise ValueError(f'第{seq}帧不应有音频事件')
            item['audioEvent'] = None
        for field in ('rgb', 'depth', 'overlay'):
            if item[field] is None:
                continue
            filename = Path(item[field]).name
            original = SOURCE / filename
            if field == 'rgb' and digest(original) != frame['sourceSha256']['rgb']:
                raise ValueError(f'彩色副本{seq}哈希不匹配')
            shutil.copyfile(original, OUTPUT / filename)
            item[field] = f'/competition/{filename}'
        item.pop('rawDepth', None)
        frames.append(item)
    scene = dict(data['scene'])
    if digest(GAUSSIAN) != scene['sourceSha256']['render']:
        raise ValueError('高斯原渲染哈希不匹配')
    for field in ('image', 'video'):
        filename = Path(scene[field]).name
        original = SOURCE / filename
        expected = scene['sourceSha256']['render' if field == 'image' else 'video']
        if digest(original) != expected:
            raise ValueError(f'独立场景{field}副本哈希不匹配')
        shutil.copyfile(original, OUTPUT / filename)
        scene[field] = f'/competition/{filename}'
    scene.pop('referenceImage', None)
    export = {
        'schema': 'ai-eyes-competition-history.v1',
        'sourceSession': data['sourceSession'],
        'sessionStartSdkLocal': data['sessionStartSdkLocal'],
        'depthScaleMPerUnit': data['depthScaleMPerUnit'],
        'depthLegend': data['depthLegend'],
        'frames': frames,
        'scene': scene,
        'source': '11/15佩戴记录与独立11/9高斯已存渲染',
    }
    (OUTPUT / 'history.json').write_text(
        json.dumps(export, ensure_ascii=False, indent=2, allow_nan=False),
        encoding='utf-8',
    )
    print('已核历史帧', [item['seq'] for item in frames])


if __name__ == '__main__':
    main()
