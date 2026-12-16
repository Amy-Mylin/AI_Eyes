"""真实调用个人档案适配器，并把显式合成夹具尺寸送入空间检查。"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Moxing/body_measurement_lab/github/ai-eyes-body-model/body_measurement_lab/src'))
sys.path.insert(0, str(ROOT / 'Main_Control/spatial_check'))
from body_spatial_adapter import adapt  # noqa: E402
from check import inspect  # noqa: E402


def run(bundle_path, session_path, spatial_input_path, out_dir):
    now = datetime.now(timezone.utc)
    bundle = json.loads(Path(bundle_path).read_text(encoding='utf-8'))
    session = json.loads(Path(session_path).read_text(encoding='utf-8'))
    adapted = adapt(bundle, session, now=now)
    unconfirmed = adapt(bundle, {**session, 'confirmed': False}, now=now)
    if unconfirmed.get('status') != 'unavailable' or any(
            unconfirmed['body'].get(key) is not None for key in ('width_m', 'height_m', 'depth_m', 'clearance_m')):
        raise AssertionError('失去本次条件确认后必须撤销全部人体数值')
    if adapted.get('status') != 'ready_for_spatial_review' or adapted.get('completeForSpatialCheck') is not True:
        raise ValueError(f"夹具档案缺项，不能进入合成空间检查：{adapted.get('reasons')}")
    if bundle.get('profile', {}).get('participantId') != 'fixture':
        raise ValueError('此入口只允许明确标识的合成夹具档案')
    source_path = Path(spatial_input_path).resolve()
    spatial = json.loads(source_path.read_text(encoding='utf-8'))
    if 'synthetic' not in spatial['depth']['source'].lower():
        raise ValueError('此入口只允许合成深度场景')
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    depth_path = (source_path.parent / spatial['depth']['png']).resolve()
    spatial['depth']['png'] = os.path.relpath(depth_path, out_dir)
    spatial['body'] = adapted['body']
    result = inspect(spatial, out_dir)
    (out_dir / 'spatial_input.json').write_text(json.dumps(spatial, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'spatial_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    summary = {'schema': 'integration-body-fixture.v1', 'evidence': 'synthetic_body_fixture_and_depth',
               'evaluated_at_utc': now.isoformat(), 'body_adapter': adapted,
               'unconfirmed_profile_status': unconfirmed['status'],
               'unconfirmed_profile_reasons': unconfirmed['reasons'],
               'spatial_verdict': result['verdict'], 'spatial_movement_permission': result['movement_permission'],
               'source_sha256': {name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                 for name, path in {'bundle': bundle_path, 'session': session_path,
                                                    'spatial_input': spatial_input_path,
                                                    'body_adapter': ROOT / 'Moxing/body_measurement_lab/github/ai-eyes-body-model/body_measurement_lab/src/body_spatial_adapter.py',
                                                    'spatial_check': ROOT / 'Main_Control/spatial_check/check.py',
                                                    'integration': Path(__file__)}.items()}}
    (out_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--spatial-input', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.bundle, args.session, args.spatial_input, args.out_dir)
    print(result['body_adapter']['status'], result['spatial_verdict'])


if __name__ == '__main__':
    main()
