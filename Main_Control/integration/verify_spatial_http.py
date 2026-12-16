"""核七帧隔离HTTP接收与原始回放/公开路径合同同版。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    folder = args.folder
    receipt = json.loads((folder / 'http_receipt.json').read_text(encoding='utf-8'))
    core = json.loads((folder / 'validation.json').read_text(encoding='utf-8'))
    if (receipt.get('schema') != 'integration-spatial-http-receipt.v1'
            or receipt['inputSha256'] != {'dashboard': sha(folder / 'dashboard.jsonl'),
                                          'result': sha(folder / 'result.json')}
            or core['status'] != 'synthetic_first_hit_full_software_chain_pass'
            or receipt['acceptedFrames'] != 7 or receipt['acceptedEvents'] != 37
            or receipt['counters']['rejected'] != 0
            or receipt.get('serverClockMode') != 'injected_replay_clock'
            or receipt.get('wallClockEndToEndLatencyMeasured') is not False
            or len(receipt.get('originalAndMappedFrames', [])) != 7
            or len(receipt.get('httpWallTransfers', [])) != 44
            or receipt['firstDetour'] != {
                'frameId': 'f3', 'action': 'detour_left', 'verdict': '绕行候选',
                'movementPermission': False, 'pathPoints': 47,
                'evidenceMode': 'synthetic'}
            or receipt['finalTaskStatus'] != 'completed'
            or receipt['finalSpatial'] is not None or receipt['finalPose'] is not None):
        raise ValueError('七帧HTTP来源、候选或结束撤销不符')
    buffered = [row for row in receipt['httpWallTransfers']
                if row.get('sourceFrameId') == 'f7' and row.get('type') in ('pose', 'spatial')]
    if (len(buffered) != 2 or any(row['publishReplayOffsetMs'] <= row['sourceReplayOffsetMs']
                                  for row in buffered)
            or any(row['wallDurationMs'] < 0 for row in receipt['httpWallTransfers'])):
        raise ValueError('暂停缓存的来源/发布时间或HTTP墙钟记录缺失')
    history = receipt['guidanceHistory']
    states = Counter(item['state'] for item in history)
    if (states != Counter({'generated': 6, 'cancel_requested': 6, 'cancelled': 6})
            or sum(item.get('text') == '已暂停' for item in history) != 1
            or not any('左侧绕行' in item.get('text', '') for item in history)
            or any(item['evidenceMode'] != 'synthetic' or item['producerRole'] != 'test_fixture'
                   for item in history)):
        raise ValueError('夹具取消/恢复/暂停或证据类型不符')
    sources = {'sender': ROOT / 'Main_Control/integration/receive_spatial_fixture.ts',
               'protocol': ROOT / 'AI_Visualization/View_Code/shared/protocol.ts',
               'store': ROOT / 'AI_Visualization/View_Code/server/store.ts',
               'http': ROOT / 'AI_Visualization/View_Code/server/http.ts',
               'projection': ROOT / 'AI_Visualization/View_Code/adapters/integration_projection.py',
               'core_validation': folder / 'validation.json',
               'http_receipt': folder / 'http_receipt.json'}
    outcome = {'schema': 'integration-spatial-http-validation.v1',
               'status': 'synthetic_spatial_http_receive_pass',
               'frames': 7, 'events': 37, 'candidate': receipt['firstDetour'],
               'guidance_states': dict(states), 'pause_confirmation_once': True,
               'end_cleared_spatial_pose': True, 'production_movement_permission': False,
               'source_sha256': {name: sha(path) for name, path in sources.items()},
               'limits': '合成历史回放的隔离HTTP；未做浏览器视觉或实际声振'}
    (folder / 'http_validation.json').write_text(json.dumps(outcome, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(outcome, ensure_ascii=False))


if __name__ == '__main__':
    main()
