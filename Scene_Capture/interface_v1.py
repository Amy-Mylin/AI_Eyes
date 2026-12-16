"""Scene_Capture v1 只读接口：按 manifest/JSONL/NPZ 读取历史回放。"""
import json
from pathlib import Path
import numpy as np


def open_export(folder):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf8'))
    if manifest['schema_version'] != 1 or manifest['array_shape_yx'] != [240, 320]:
        raise ValueError('不支持的场景导出版本或尺寸')
    return manifest


def iter_frames(folder):
    with (Path(folder) / 'frames.jsonl').open(encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            required = ('capture_id','frame_id','original_depth_timestamp_ms','original_timestamp_domain',
                        'epoch','state','reason','evidence_type','expiry','depth_coordinate_frame',
                        'metric_pose_available','rgb_path','depth_path')
            if any(k not in row for k in required):
                raise ValueError('逐帧字段缺失')
            yield row


def iter_cleared_batches(folder):
    folder = Path(folder)
    arrays = np.load(folder / 'clear_events.npz')
    with (folder / 'clear_events.jsonl').open(encoding='utf8') as f:
        for line in f:
            record = json.loads(line)
            sl = slice(record['offset'], record['offset'] + record['count'])
            batch = {name: arrays[name][sl] for name in arrays.files}
            if any(len(value) != record['count'] for value in batch.values()):
                raise ValueError('清空索引越界')
            yield record, batch


if __name__ == '__main__':
    root = Path(__file__).resolve().parent / 'evidence/surface_v1'
    m = open_export(root)
    frames = list(iter_frames(root))
    batches = list(iter_cleared_batches(root))
    assert len(frames) == m['export_frames']
    assert sum(r['count'] for r, _ in batches) == m['clear_events']
    print({'frames': len(frames), 'clear_events': m['clear_events'], 'schema_version': m['schema_version']})
