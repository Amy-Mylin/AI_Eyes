"""用已存原始帧离线驱动完整恢复运行器；不访问相机、ROI 或音频设备。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from threading import RLock
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

import recovery_runtime
from near_ground import TRIAL_PROFILE
from recovery_runtime import RecoveryRuntime


ROOT = Path(__file__).resolve().parent
RESULT = ROOT / 'results' / 'recovery_ground_20261114' / 'integration'
SESSION = 'classroom_live_20261114T033403Z_d00d'
WINDOWS = {'ground': (1713, 1787), 'box': (3155, 3229),
           'restored': (4579, 4653)}
CONTINUOUS = (1690, 3850)  # 空地至放箱、移箱连续原帧；未跳帧或拼接不同时间段。


class ForbiddenDevice:
    def __getattr__(self, name):
        raise AssertionError(f'离线回放禁止传感器/SDK访问: {name}')


class UnsupportedRetry:
    """明确不给相机写曝光；把补测请求作为 unsupported 反馈。"""

    def __init__(self, sensor, rs, **kwargs):
        self.state = 'unsupported'
        self.request_id = kwargs['request_id']

    def start(self):
        return {'status': 'unsupported', 'requestId': self.request_id,
                'reason': 'offline_replay: no camera or exposure adjustment'}

    def feed(self, *args, **kwargs):
        return None

    def end(self):
        return {'status': 'unsupported', 'requestId': self.request_id,
                'restoration': {'ok': True, 'not_mutated': True}}


class FakePlayer:
    """按实际播放器的同语句一次尝试语义记请求；回执仍标为模拟。"""

    def __init__(self, error_phrase=None):
        self.lock = RLock()
        self.active_key = self.pending = self.resolving = None
        self.attempted = set()
        self.requests = []
        self.cancels = []
        self.rearms = []
        self.error_phrase = error_phrase

    def request(self, phrase, epoch, seq, deadline):
        key = (phrase, epoch)
        if key in self.attempted:
            return
        self.attempted.add(key)
        self.requests.append({'phrase': phrase, 'epoch': epoch, 'seq': seq,
                              'deadlineNs': deadline})

    def rearm(self, phrase, epoch):
        self.attempted.discard((phrase, epoch))
        self.rearms.append((phrase, epoch))
        return True

    def cancel(self, reason, **kwargs):
        self.cancels.append(reason)


def load_events(path):
    source, frames = None, {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            if row.get('kind') == 'source' and row.get('session') == SESSION:
                source = row
            elif row.get('kind') == 'observation' and row.get('session') == SESSION:
                frames[row['seq']] = row
    if source is None:
        raise ValueError('未找到原会话 source 元数据')
    return source, frames


def _decode(data, kind):
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), kind)
    if image is None:
        raise ValueError('原始图像解码失败')
    return image


def run_segment(name, first, last, source, frames, read_images, *, error_phrase=None):
    sid, epoch = source['session'], source['sourceEpoch']
    player, controls = FakePlayer(error_phrase), []
    runtime = RecoveryRuntime(sensor=ForbiddenDevice(), rs=ForbiddenDevice(),
        intrinsics=source['depthIntrinsics'], scale=source['depthScaleM'],
        session=sid, epoch=epoch, record=controls.append, player=player,
        ground_profile=dict(TRIAL_PROFILE))
    counts = Counter()
    rows = []
    with patch.object(recovery_runtime, 'AutoReobserveSession', UnsupportedRetry):
        for seq in range(first, last + 1):
            old = frames.get(seq)
            if old is None:
                raise ValueError(f'{name}: 缺少原 observation seq={seq}')
            raw, color = read_images(seq)
            observed, now = old['observedNs'], old['emittedNs']
            if not observed <= now < observed + 500_000_000:
                raise ValueError(f'{name}: 原帧过期 seq={seq}')
            # 原始空间判断来自同一会话 observation，恢复语义重新运行。
            prior = {key: old.get(key) for key in ('state', 'candidate',
                                                   'gap_evidence', 'text')}
            request_start = len(player.requests)
            with patch.object(recovery_runtime.time, 'monotonic_ns', return_value=now):
                result = runtime.observe(raw, color, prior, seq=seq,
                    observed_ns=observed, sdk_frame=old['original']['depthFrame'])
            new_requests = player.requests[request_start:]
            for request in new_requests:
                receipt = {'sourceEpoch': epoch, 'sourceSeq': seq,
                           'phrase': request['phrase'],
                           'state': ('error' if request['phrase'] == error_phrase
                                     else 'completed')}
                runtime.audio_event(receipt)
            ground = result['nearGround']
            ref = f'{sid}:epoch{epoch}:{seq}'
            if result['sourceRef'] != ref or result['deadlineNs'] != observed + 500_000_000:
                raise AssertionError(f'{name}: 恢复源不对应 seq={seq}')
            if ground['status'] in ('clear', 'blocked'):
                if (ground['sourceRef'] != ref or ground['observedNs'] != observed
                        or not observed <= now < ground['deadlineNs'] <= observed + 500_000_000):
                    raise AssertionError(f'{name}: 近地事实过期/跨源 seq={seq}')
            for fact in result['localFacts']:
                if (fact['sourceRef'] != ref or fact['observedNs'] != observed
                        or not now < fact['deadlineNs'] <= observed + 500_000_000):
                    raise AssertionError(f'{name}: 局部事实过期/跨源 seq={seq}')
            if (not result['stopRequired'] or result['footSpaceConfirmed']
                    or ground['movementPermission'] or old.get('movementPermission')):
                raise AssertionError(f'{name}: 错误放行 seq={seq}')
            if ground['status'] == 'clear' and result['recoveryState'] != 'partial_observation':
                raise AssertionError(f'{name}: 有限地面被当作完整通路 seq={seq}')
            if ground['status'] == 'blocked' and (
                    result['recoveryState'] != 'blocked' or result['request']):
                raise AssertionError(f'{name}: 近地阻挡未抢占 seq={seq}')
            counts['frames'] += 1
            counts['ground_' + ground['status']] += 1
            counts['state_' + result['recoveryState']] += 1
            counts['moving'] += bool(result['viewStability']['moving'])
            counts['local_fact_frames'] += bool(result['localFacts'])
            counts['retry_requests'] += bool(result['request'])
            if result['cueKind']:
                counts['cue_' + result['cueKind']] += 1
            rows.append({'segment': name, 'seq': seq,
                         'sdkDepthFrame': old['original']['depthFrame'],
                         'observedNs': observed, 'evaluatedNs': now,
                         'sourceRef': ref, 'deadlineNs': result['deadlineNs'],
                         'rawState': old['state'], 'nearGround': ground['status'],
                         'nearGroundSourceRef': ground['sourceRef'],
                         'nearGroundDeadlineNs': ground['deadlineNs'],
                         'nearGroundReason': ground['reason'],
                         'recoveryState': result['recoveryState'],
                         'cueKind': result['cueKind'],
                         'viewStability': result['viewStability'],
                         'stopRequired': result['stopRequired'],
                         'footSpaceConfirmed': result['footSpaceConfirmed'],
                         'movementPermission': False,
                         'localFactCount': len(result['localFacts']),
                         'localFactSources': [
                             {'side': fact['side'], 'sourceRef': fact['sourceRef'],
                              'observedNs': fact['observedNs'],
                              'deadlineNs': fact['deadlineNs']}
                             for fact in result['localFacts']],
                         'audioAttempts': [r['phrase'] for r in new_requests]})
        runtime.close()
    return {'segment': name, 'firstSeq': first, 'lastSeq': last,
            'counts': dict(counts), 'playerAttempts': player.requests,
            'playerCancels': player.cancels, 'playerRearms': player.rearms,
            'retryControls': controls, 'rows': rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('frozen225', 'continuous'), required=True)
    parser.add_argument('--events', type=Path, required=True)
    parser.add_argument('--frames', type=Path,
                        help='continuous 时为保存原图的会话目录')
    parser.add_argument('--output', type=Path, default=RESULT)
    parser.add_argument('--error-phrase', default=None)
    args = parser.parse_args()
    source, observations = load_events(args.events)
    paths = [args.events, ROOT / 'replay_ground_recovery.py',
             ROOT / 'recovery_runtime.py', ROOT / 'near_ground.py',
             ROOT / 'observation_recovery.py', ROOT / 'view_stability.py',
             ROOT / 'local_surface_facts.py']
    windows = dict(WINDOWS) if args.mode == 'frozen225' else {'continuous': CONTINUOUS}
    if args.mode == 'frozen225':
        depth = ROOT / 'results/recovery_ground_20261114/ground/frozen225_z16.zip'
        rgb = ROOT / 'results/recovery_ground_20261114/review/frozen225_rgb.zip'
        paths.extend((depth, rgb))
        hashes_before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in paths}
        with ZipFile(depth) as dz, ZipFile(rgb) as cz:
            def read(seq):
                return (_decode(dz.read(f'{seq:06d}.png'), cv2.IMREAD_UNCHANGED),
                        _decode(cz.read(f'{seq:06d}.jpg'), cv2.IMREAD_COLOR))
            results = [run_segment(name, first, last, source, observations, read,
                                   error_phrase=args.error_phrase)
                       for name, (first, last) in windows.items()]
    else:
        if args.frames is None:
            parser.error('continuous 需要 --frames 会话原图目录')
        hashes_before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in paths}
        base = args.frames
        frame_digest = hashlib.sha256()
        def read(seq):
            depth_bytes = (base / f'{seq:06d}.png').read_bytes()
            color_bytes = (base / f'{seq:06d}.jpg').read_bytes()
            frame_digest.update(seq.to_bytes(8, 'big'))
            frame_digest.update(depth_bytes)
            frame_digest.update(color_bytes)
            return (_decode(depth_bytes, cv2.IMREAD_UNCHANGED),
                    _decode(color_bytes, cv2.IMREAD_COLOR))
        results = [run_segment('continuous', *CONTINUOUS, source, observations,
                               read, error_phrase=args.error_phrase)]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in paths}
    if hashes != hashes_before:
        raise RuntimeError('回放期间源码或输入改变，结果无效，请重跑')
    args.output.mkdir(parents=True, exist_ok=True)
    suffix = args.mode + ('_audio_error' if args.error_phrase else '')
    summary = {'schema': 'ground-recovery-offline-replay.v1', 'mode': 'offline_replay',
               'inputMode': args.mode, 'session': source['session'],
               'sourceEpoch': source['sourceEpoch'], 'hashes': hashes,
               'continuousFramesSha256': (frame_digest.hexdigest()
                                          if args.mode == 'continuous' else None),
               'retryMode': 'unsupported; no sensor, SDK or exposure access',
               'audioMode': 'fake player receipts; no sound output',
               'segments': [{key: value for key, value in result.items() if key != 'rows'}
                            for result in results]}
    with (args.output / f'{suffix}_frames.jsonl').open('w', encoding='utf-8') as handle:
        for result in results:
            for row in result['rows']:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    (args.output / f'{suffix}_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8')
    print(json.dumps({'mode': args.mode, 'segments': [
        {'name': r['segment'], 'counts': r['counts'],
         'audioAttempts': len(r['playerAttempts'])} for r in results]},
        ensure_ascii=False))


if __name__ == '__main__':
    main()
