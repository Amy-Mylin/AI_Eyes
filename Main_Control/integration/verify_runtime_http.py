"""核公共入口隔离HTTP回执与当前结果、源码及来源哈希。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(folder):
    folder = Path(folder)
    receipt = json.loads((folder / 'http_receipt.json').read_text(encoding='utf-8'))
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    local = json.loads((folder / 'validation.json').read_text(encoding='utf-8'))
    expected = {'real': folder / 'dashboard_real.jsonl',
                'fixtureMain': folder / 'dashboard_fixture_main.jsonl',
                'fixtureRetry': folder / 'dashboard_fixture_retry.jsonl',
                'summary': folder / 'summary.json'}
    if (receipt.get('schema') != 'integration-runtime-http-receipt.v1'
            or any(receipt['inputSha256'][name] != digest(path) for name, path in expected.items())
            or local.get('source_snapshot_current_match') is not True
            or local.get('recorded_source_sha256') != summary.get('source_sha256')):
        raise ValueError('HTTP输入或运行源码已与当前同版结果分离')
    sessions = receipt['receipts']
    if (len(sessions) != 3 or len({row['sessionId'] for row in sessions}) != 3
            or [row['label'] for row in sessions] != ['recorded', 'fixture-main', 'fixture-retry']):
        raise ValueError('真实与两组独立夹具会话未隔离')
    real, main, retry = sessions
    if (real['mode'] != 'replay' or real['acceptedFrames'] != 82
            or real['expectedStaleRejected'] != 0 or real['counters']['rejected'] != 0
            or real['firstFrame']['sourceSessionId'] != summary['real']['source_session']
            or real['firstFrame']['sourceClock'] != 'timestamp_domain.system_time'
            or real['firstRoute']['sourceFrameId'] != real['firstRoute']['poseFrameId']
            or real['firstRoute']['routeStatus'] != 'locating'
            or real['finalTask']['status'] != 'completed'
            or real['finalPose'] is not None or real['finalNavigation'] is not None
            or real['guidanceHistory']):
        raise ValueError('真实HTTP同帧、路线非行动或EOF撤销不符')
    if (main['mode'] != 'test' or retry['mode'] != 'test'
            or main['counters']['rejected'] or retry['counters']['rejected']
            or main['finalTask']['status'] != 'completed'
            or retry['finalTask']['status'] != 'active'):
        raise ValueError('夹具任务暂停恢复或结束状态不符')
    main_states = Counter(item['state'] for item in main['guidanceHistory'])
    retry_states = Counter(item['state'] for item in retry['guidanceHistory'])
    if (main_states['cancel_requested'] < 2 or main_states['cancelled'] < 1
            or sum(item.get('text') == '已暂停' for item in main['guidanceHistory']) != 1
            or retry_states['started'] != 1 or retry_states['cancel_requested'] < 1
            or summary['retry_fixture']['retry_attempts'] != 2):
        raise ValueError('夹具取消ACK、暂停一次或有界补发未进HTTP')
    if any(item.get('evidenceMode') != 'synthetic' or item.get('producerRole') != 'test_fixture'
           for row in (main, retry) for item in row['guidanceHistory']):
        raise ValueError('夹具输出被冒充现场播放')
    files = {
        'sender': Path(__file__).with_name('receive_runtime_dashboard.ts'),
        'dashboard_server': ROOT / 'AI_Visualization/View_Code/server/http.ts',
        'dashboard_store': ROOT / 'AI_Visualization/View_Code/server/store.ts',
        'dashboard_protocol': ROOT / 'AI_Visualization/View_Code/shared/protocol.ts',
        'runtime_validation': folder / 'validation.json',
        'http_receipt': folder / 'http_receipt.json',
    }
    return {'schema': 'integration-runtime-http-validation.v1',
            'status': 'isolated_http_receive_pass',
            'real_frames': real['acceptedFrames'], 'real_events': real['acceptedEvents'],
            'real_rejected': real['counters']['rejected'],
            'first_route_same_pose_frame': True, 'end_cleared_pose_route': True,
            'fixture_sessions': 2, 'fixture_main_completed': True,
            'fixture_pause_confirmation_count': 1, 'fixture_retry_started_count': 1,
            'fixture_audio_evidence': False,
            'source_sha256': {name: digest(path) for name, path in files.items()},
            'limits': '隔离HTTP接收及快照；未做浏览器视觉或设备声振验收'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    result = verify(args.folder)
    (args.folder / 'http_validation.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
