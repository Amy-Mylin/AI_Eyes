"""从已验结果原样导出七帧 v2，供现有历史页逐帧选择；不重算空间。"""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    source = args.result.read_bytes()
    data = json.loads(source)
    if data.get('schema') != 'integration-spatial-guidance-replay.v1' or len(data.get('sequence', [])) != 7:
        raise ValueError('需要同轮七帧集成结果')
    rows = [item['raw_result'] for item in data['sequence']]
    if any(row.get('schema') != 'spatial-check-result.v2' or row.get('movement_permission') is not False
           for row in rows):
        raise ValueError('历史空间结果格式或生产许可不符')
    folder = args.result.parent
    (folder / 'history_v2.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    (folder / 'history_v2.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'
                                                for row in rows), encoding='utf-8')
    hashes = {'source_result_sha256': hashlib.sha256(source).hexdigest(),
              'array_sha256': hashlib.sha256((folder / 'history_v2.json').read_bytes()).hexdigest(),
              'jsonl_sha256': hashlib.sha256((folder / 'history_v2.jsonl').read_bytes()).hexdigest()}
    (folder / 'history_manifest.json').write_text(json.dumps({
        'schema': 'integration-spatial-history-export.v1', 'evidence': 'synthetic_historical_v2',
        'count': 7, 'frame_ids': [item['development_decision']['spatial_source_frame_id'] for item in rows],
        'production_movement_permission': False,
        'format': 'history_v2.json 是原样 v2 数组；history_v2.jsonl 每行原样一帧',
        'source_sha256': hashes,
        'limits': '历史合成结果，不随打开时间续期，不代表当前可走',
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'count': 7, **hashes}, ensure_ascii=False))


if __name__ == '__main__':
    main()
