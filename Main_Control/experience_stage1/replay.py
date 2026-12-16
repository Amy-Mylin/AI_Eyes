"""存档RGB-D到告知与文件PCM出口。不会打开相机、麦克风或声卡。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import wave
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Main_Control/spatial_check/contract_candidate'))
from front_surface import FrontSurface
from policy import NoticePolicy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def consume_audio(text, assets, out, event_id):
    """实际读完整PCM并校验资产，输出回执明确标为文件出口。"""
    manifest = json.loads((assets / 'manifest.json').read_text(encoding='utf8'))
    meta = manifest[text]
    path = assets / meta['file']
    if sha(path) != meta['sha256']:
        raise ValueError('音频摘要不一致')
    with wave.open(str(path)) as source:
        count, rate = source.getnframes(), source.getframerate()
        samples = 0
        digest = hashlib.sha256()
        while data := source.readframes(1024):
            digest.update(data)
            samples += len(data) // (source.getnchannels() * source.getsampwidth())
    if samples != count or count == 0:
        raise ValueError('PCM读取不完整')
    return dict(event_id=event_id, text=text, state='completed',
                start_basis='file_read', output='file_pcm_no_soundcard',
                frames_consumed=samples, seconds=count / rate,
                pcm_sha256=digest.hexdigest(), audio=str(path),
                user_heard=False)


def run(out, assets):
    out.mkdir(parents=True, exist_ok=False)
    spatial = ROOT / 'Main_Control/spatial_check/results'
    metadata = spatial / 'recovery_prepare_20261114/near_ground_batch/events.jsonl'
    depth_path = spatial / 'recovery_ground_20261114/ground/frozen225_z16.zip'
    rgb_path = spatial / 'recovery_ground_20261114/review/frozen225_rgb.zip'
    rows = [json.loads(line) for line in metadata.read_text(encoding='utf8').splitlines()]
    source = next(row for row in rows if row.get('kind') == 'source')
    observations = {row['seq']: row for row in rows if row.get('kind') == 'observation'}
    evidence, receipts, groups = [], [], []
    # 复用真实低机位素材检查算法，不计佩戴视野验收。
    with ZipFile(depth_path) as depths, ZipFile(rgb_path) as colors:
        for label, first, last in [('floor_before', 1713, 1787),
                                   ('stacked_boxes', 3155, 3229),
                                   ('floor_after', 4579, 4653)]:
            monitor, policy, counts = FrontSurface(), NoticePolicy(), Counter()
            for seq in range(first, last + 1):
                row = observations[seq]
                depth_bytes = depths.read(f'{seq:06}.png')
                rgb_bytes = colors.read(f'{seq:06}.jpg')
                raw = cv2.imdecode(np.frombuffer(depth_bytes, np.uint8), -1)
                rgb = cv2.imdecode(np.frombuffer(rgb_bytes, np.uint8), 1)
                stamp = row['observedNs']
                started = time.perf_counter_ns()
                fact = monitor.observe(raw, source['depthScaleM'], session=row['session'],
                    epoch=row['sourceEpoch'], seq=seq, sdk_frame=row['original']['depthFrame'],
                    observed_ns=stamp, now_ns=stamp)
                # 彩深使用原日志对应关系；当前仅保留RGB，不伪造未运行的模型名称。
                if rgb is None or source['depthClock'] != source['colorClock']:
                    fact['status'] = 'unknown'
                object_id = f'{row["session"]}:{label}'
                decision = policy.update(fact, object_id=object_id, now_ns=stamp)
                counts[decision['state']] += 1
                item = dict(seq=seq, group=label, mode='historical_rgbd_replay',
                    source_metadata=row['original'], source_observed_ns=stamp,
                    rgb_sha256=hashlib.sha256(rgb_bytes).hexdigest(),
                    depth_sha256=hashlib.sha256(depth_bytes).hexdigest(), fact=fact,
                    decision=decision, classification='not_available',
                    vlm='unavailable_pending_teammate_version',
                    processing_ms=(time.perf_counter_ns()-started)/1e6)
                if decision['text']:
                    event_id=f'stage1-{label}-{seq}'
                    try:
                        receipt = consume_audio(decision['text'], assets, out, event_id)
                        policy.delivered(decision['delivery_key'])
                    except (OSError, ValueError, KeyError) as exc:
                        receipt = dict(event_id=event_id, state='failed', reason=str(exc),
                                       user_heard=False)
                    item['playback'] = receipt
                    receipts.append(receipt)
                    (out / f'{seq:06}.jpg').write_bytes(rgb_bytes)
                    (out / f'{seq:06}.png').write_bytes(depth_bytes)
                evidence.append(item)
            groups.append(dict(group=label, states=dict(counts)))
    (out/'frames.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in evidence), encoding='utf8')
    summary=dict(mode='historical_rgbd_replay', playback='file_pcm_only', groups=groups,
        receipts=receipts, observations=len(evidence), camera_opened=False,
        user_heard=False, classification_connected=False, vlm_connected=False,
        limits=['低机位存档，仅核相机中央近表面试验门',
                '原始时间驱动的离线计算，处理耗时不等于实时端到端时延',
                '每组为人工划分的单障碍段，自动换物身份尚待实测'],
        sources={str(p.relative_to(ROOT)):sha(p) for p in (metadata,depth_path,rgb_path)})
    (out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--assets', type=Path, default=Path(__file__).parent/'assets')
    args=parser.parse_args()
    run(args.out, args.assets)
