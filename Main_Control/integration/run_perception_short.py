"""同源165408原RGB三帧：现有YOLOE预测器→to_candidates→ObjectFeed→主控入口。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'Moxing/perception_lab'
sys.path.insert(0, str(ROOT / 'Main_Control/sensor_input'))
from runtime import IntegrationRuntime  # noqa: E402
from input import SceneCaptureReplay, ReplayClock  # noqa: E402
from perception_bridge import PerceptionBridge  # noqa: E402
sys.path.insert(0, str(LAB / 'app'))
from object_video_v1 import to_candidates  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(capture, out, count, device):
    if out.exists():
        raise FileExistsError('短回放结果目录已存在')
    if not 3 <= count <= 5:
        raise ValueError('仅接受3至5个已存原RGB帧')
    if device not in ('cpu', '0'):
        raise ValueError('设备只能为cpu或已核本机GPU0')
    contract_path = LAB / 'results/object_feed_video_v1/contract.json'
    contract = json.loads(contract_path.read_text(encoding='utf-8'))
    weight = LAB / contract['weight']
    if sha(weight) != contract['weight_sha256']:
        raise ValueError('现有模型权重与已验来源不一致')
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false',
                      YOLO_CONFIG_DIR=str(Path(__file__).parent / '.cache/ultralytics'))
    (Path(__file__).parent / '.cache/ultralytics').mkdir(parents=True, exist_ok=True)
    import torch
    from ultralytics import YOLOE
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    from ultralytics.nn.tasks import YOLOEModel
    def reject_text(*args, **kwargs):
        raise RuntimeError('免提示词模式不能动态加载文本编码器')
    YOLOEModel.get_text_pe = reject_text
    torch.set_num_threads(4)
    model = YOLOE(str(weight))
    if model.names[821] != 'chair' or model.names[741] != 'cardboard box':
        raise ValueError('模型类别字典与既有候选不符')
    predictor = SegmentationPredictor(overrides=dict(
        imgsz=960, quantize=32, device=device, batch=1, conf=.25, iou=.7,
        max_det=50, retina_masks=True, classes=[821, 741], rect=True,
        nms=True, agnostic_nms=True, augment=False, compile=False,
        save=False, verbose=False, task='segment', mode='predict'))
    predictor.setup_model(model=model.model, verbose=False)
    predictor.done_warmup = True
    source = SceneCaptureReplay(capture)
    bridge = PerceptionBridge(predictor, to_candidates)
    replay_clock = ReplayClock(now_ms=lambda: time.monotonic_ns() / 1e6)
    runtime = IntegrationRuntime(source_capture=source.folder.name, stream_id='d435i-rgbd',
                                 expected_session_id=source.session_id,
                                 task_id='runtime-real-review', perception_bridge=bridge)
    rows = []
    started = time.perf_counter()
    for index, packet in enumerate(source):
        if index >= count:
            break
        packet = replay_clock.observe(packet)
        target_ns = round(packet.meta['replay_clock']['observed_ms'] * 1_000_000)
        if time.monotonic_ns() < target_ns:
            time.sleep((target_ns - time.monotonic_ns()) / 1e9)
        before = time.perf_counter()
        row = runtime.handle_packet(packet)
        perception = row.get('perception_status') or {}
        serialize_started = time.perf_counter()
        json.dumps({'pose': row['pose'], 'perception': perception,
                    'display': row['dashboard_events']}, ensure_ascii=False, allow_nan=False)
        serialization_ms = (time.perf_counter() - serialize_started) * 1000
        rows.append({'frame_id': row.get('frame_id'),
                     'source_session': row.get('session_id'),
                     'source_rgb_frame_number': packet.meta['source']['rgb_frame'],
                     'source_rgb_timestamp_ms': packet.meta['timestamps']['rgb_ms'],
                     'source_rgb_clock': packet.meta['timestamps']['rgb_clock'],
                     'replay_clock': packet.meta['replay_clock'],
                     'rgb_path': packet.meta['source']['rgb_path'],
                     'rgb_sha256': sha(packet.meta['source']['rgb_path']),
                     'processing_wall_ms': round((time.perf_counter()-before)*1000, 3),
                     'processing_phase_ms': row.get('processing_ms'),
                     'serialization_ms': round(serialization_ms, 3),
                     'pose_tracking': row['pose']['tracking'],
                     'perception': perception,
                     'dashboard_events': row['dashboard_events']})
    end = runtime.handle_source_status({'state': 'subset_end'})
    sources = {
        'runtime': ROOT / 'Main_Control/integration/runtime.py',
        'perception_bridge': ROOT / 'Main_Control/integration/perception_bridge.py',
        'sensor_input': ROOT / 'Main_Control/sensor_input/input.py',
        'object_feed': LAB / 'app/object_feed_v1.py',
        'object_video': LAB / 'app/object_video_v1.py',
        'model_weight': weight, 'model_contract': contract_path,
        'capture_manifest': Path(capture) / 'capture.json',
    }
    out.mkdir(parents=True)
    report = {'schema': 'integration-real-rgb-object-short.v1',
              'evidence': 'real_recorded_rgb_model_file_replay',
              'model_device': device,
              'source_session': source.session_id, 'frame_count': len(rows),
              'model_wall_total_s': round(time.perf_counter()-started, 3),
              'rows': rows, 'end': {'kind': end['kind'], 'reason': end['reason'],
                                    'objects_available': bridge.feed.read().available},
              'source_sha256': {key: sha(path) for key, path in sources.items()},
              'limits': 'CPU功能回放，非新现场、实时并行、GPU性能或跨彩深距离验收'}
    (out / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'frames': len(rows), 'statuses': [(r['frame_id'],r['perception']['state'],
                       r['perception'].get('candidate_count')) for r in rows],
                       'wall_s': report['model_wall_total_s']}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--count', type=int, default=3)
    parser.add_argument('--device', choices=['cpu', '0'], default='cpu')
    args = parser.parse_args()
    run(args.capture, args.out, args.count, args.device)


if __name__ == '__main__':
    main()
