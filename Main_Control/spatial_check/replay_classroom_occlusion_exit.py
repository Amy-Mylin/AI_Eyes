"""只读真实教室原Z16，试验已见遮挡表面退出；不接正式live/GUI/音频。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integration'))
from classroom_occlusion_exit import OcclusionExit
from continuous_box import change_metrics
from continuous_chairs import visible_pair


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(events, images, baseline_file, roi, baseline_gap, epoch, first_seq, out,
        rgb_action_seq=None, rgb_evidence=None):
    rows = [json.loads(line) for line in events.read_text(encoding='utf-8').splitlines() if line]
    observed = [row for row in rows if row.get('kind') == 'observation'
                and row.get('sourceEpoch') == epoch and row['seq'] >= first_seq]
    source = [row for row in rows if row.get('kind') == 'source' and row.get('sourceEpoch') == epoch]
    if not observed or len(source) != 1 or len({row['session'] for row in observed}) != 1:
        raise ValueError('需要同一原session/epoch及唯一原深度流参数')
    baseline = np.load(baseline_file, allow_pickle=False)
    if baseline.shape != (480, 640) or not np.issubdtype(baseline.dtype, np.floating):
        raise ValueError('原参考深度矩阵尺寸或类型错误')
    if not 0 <= roi[0] < roi[2] <= 640 or not 0 <= roi[1] < roi[3] <= 480:
        raise ValueError('原ROI越界')
    session = observed[0]['session']
    by_seq = {row['seq']: row['observedNs'] for row in observed}
    if rgb_action_seq is not None and rgb_action_seq not in by_seq:
        raise ValueError('RGB独立动作序号不在本轮原观察中')
    scale = source[0]['depthScaleM']
    monitor = OcclusionExit(baseline, roi, session, epoch)
    out.mkdir(parents=True, exist_ok=False)
    first_surface = first_a = first_b = first_request = None
    counts = Counter()
    with (out/'frames.jsonl').open('x', encoding='utf-8') as stream:
        for original in observed:
            seq, observed_ns, now_ns = (original[key] for key in ('seq', 'observedNs', 'emittedNs'))
            if original['validUntilNs'] != observed_ns + 500_000_000:
                raise ValueError(f'原帧 {seq} 截止时间不符')
            path = images / f'{seq:06d}.png'
            raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.dtype != np.uint16 or raw.shape != (480, 640):
                raise ValueError(f'原帧 {seq} Z16缺失或尺寸无效')
            mm = raw.astype('float32') * (scale * 1000)
            result = monitor.update(mm, seq=seq, observed_ns=observed_ns, now_ns=now_ns,
                raw_metrics=change_metrics(mm, baseline, roi), pair=visible_pair(mm),
                baseline_gap_px=baseline_gap)
            result['original_state'] = original['state']
            result['source_depth_frame'] = original['original']['depthFrame']
            result['depth_sha256'] = digest(path)
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
            counts[f"A:{result['a_local_behind_surface_visible']}"] += 1
            counts[f"B:{result['b_visible_gap_reappeared']}"] += 1
            if result['footprint_pixels'] and first_surface is None:
                first_surface = seq
            if result['a_local_behind_surface_visible'] and first_a is None:
                first_a = seq
            if result['b_visible_gap_reappeared'] and first_b is None:
                first_b = seq
            if result['restored_semantic_request_only'] and first_request is None:
                first_request = seq
    summary = {'schema': 'classroom-occlusion-exit-file-trial.v1',
               'evidence': 'original_Z16_same_session_epoch_offline_only',
               'session': session, 'epoch': epoch, 'source_frames': len(observed),
               'first_seq_after_frozen_reference': first_seq,
               'events_sha256': digest(events), 'baseline_sha256': digest(baseline_file),
               'roi_px': roi, 'baseline_gap_px': baseline_gap,
               'first_stable_surface_seq': first_surface,
               'first_local_exposure_a_seq': first_a,
               'first_full_image_gap_b_seq': first_b,
               'first_restored_semantic_request_seq': first_request,
               'rgb_action_posthoc': ({'seq': rgb_action_seq,
                   'observed_ns': by_seq[rgb_action_seq],
                   'evidence_sha256': digest(rgb_evidence) if rgb_evidence else None,
                   'first_A_after_action_s': (by_seq[first_a] - by_seq[rgb_action_seq]) / 1e9
                       if first_a is not None else None,
                   'first_B_after_action_s': (by_seq[first_b] - by_seq[rgb_action_seq]) / 1e9
                       if first_b is not None else None,
                   'request_after_action_s': (by_seq[first_request] - by_seq[rgb_action_seq]) / 1e9
                       if first_request is not None else None}
                   if rgb_action_seq is not None else None),
               'counts': dict(counts), 'movement_permission': False,
               'code_sha256': {name: digest(Path(__file__).with_name(name)) for name in
                               ('classroom_occlusion_exit.py', 'replay_classroom_occlusion_exit.py',
                                'continuous_box.py', 'continuous_chairs.py')},
               'limits': '局部A不等于全图B；B仍只是图像空隙，不是身体通路；不启动设备或声音。'}
    (out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--roi', nargs=4, type=int, required=True)
    parser.add_argument('--baseline-gap', type=float, required=True)
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--first-seq', type=int, required=True,
                        help='原参考正式冻结后首帧；只限制分析起点，不指定障碍出现时间')
    parser.add_argument('--rgb-removal-seq', type=int,
                        help='独立RGB核实后仅作事后延迟对照，不参与算法')
    parser.add_argument('--rgb-evidence', type=Path,
                        help='独立RGB时刻的依据文件，仅记录SHA')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.events, args.images, args.baseline, args.roi,
                 args.baseline_gap, args.epoch, args.first_seq, args.out,
                 args.rgb_removal_seq, args.rgb_evidence)
    print(json.dumps({'session': result['session'], 'first_surface': result['first_stable_surface_seq'],
                      'first_A': result['first_local_exposure_a_seq'],
                      'first_B': result['first_full_image_gap_b_seq'],
                      'first_request': result['first_restored_semantic_request_seq']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
