"""盒端离线文件回放入口；只读已存帧和路线包，不接相机或播放器。"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import uuid

from verify_orin_bundle import check_deps, verify_root


CONFIG_SCHEMA = 'ai-eyes-orin-replay-paths.v1'
DEFAULT_CONFIG = Path('/home/mylin/Downloads/peizhi/control_stack/replay_paths.json')


def inside(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError('配置须使用包内相对路径')
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('配置路径越出集成模块')
    return path


def run(config_path):
    config_path = Path(config_path).resolve()
    if config_path.parent != DEFAULT_CONFIG.parent:
        raise ValueError('固定回放配置须位于 peizhi/control_stack')
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if config.get('schema') != CONFIG_SCHEMA:
        raise ValueError('回放路径配置版本不符')
    root = Path(config['module_root']).resolve()
    if root != Path('/home/mylin/Desktop/Eyes/control_stack'):
        raise ValueError('此部署包只允许集成模块目录')
    manifest = verify_root(root)
    versions = check_deps()
    capture = inside(root, config['capture_relpath'])
    route = inside(root, config['route_relpath'])
    results_dir = inside(root, config['results_relpath'])
    if (config['capture_relpath'] != manifest['capture_relpath']
            or config['route_relpath'] != manifest['route_relpath']
            or config['results_relpath'] != 'results'):
        raise ValueError('生效配置与打包来源不一致')
    if not capture.is_dir() or not route.is_file():
        raise ValueError('原始帧或路线包缺失')
    # 只在依赖、路径和逐文件哈希全部核完后才加载算法。
    from replay_real import replay
    result = replay(capture, route_package=route)
    if result['frame_count'] != 112 or result['source_session'] != manifest['source_session']:
        raise RuntimeError('盒端回放帧数或原会话身份不符')
    mapping = {'sensor_input': 'app/Main_Control/sensor_input/input.py',
               'route_navigation': 'app/Main_Control/route_navigation/navigation.py',
               'spatial_check': 'app/Main_Control/spatial_check/check.py',
               'guidance_control': 'app/Main_Control/guidance_control/control.py',
               'integration': 'app/Main_Control/integration/replay_real.py',
               'replay_clock': 'app/Main_Control/integration/replay_clock.py',
               'capture_manifest': f"{manifest['capture_relpath']}/capture.json",
               'route_package': manifest['route_relpath']}
    expected = {item['path']: item['sha256'] for item in manifest['files']}
    if any(result['source_sha256'][key] != expected[path] for key, path in mapping.items()):
        raise RuntimeError('回放期间来源源码或数据与部署包不符')
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    stem = f'orin_replay_{stamp}_{uuid.uuid4().hex[:6]}'
    result_name = f'{stem}_result.json'
    summary_name = f'{stem}_summary.json'
    counts = Counter(row['pose_tracking'] for row in result['frames'])
    route_rows = [row for row in result['frames'] if row['saved_route_location'] is not None]
    route_actionable_count = sum(bool(row['saved_route_navigation']['actionable']) for row in route_rows)
    eof_revoked = bool(result['events'] and not result['events'][-1]['pose_evidence_valid'])
    if (route_actionable_count or result['guidance_probe']['guidance_event_count'] or not eof_revoked
            or any(row['body_forward_anchor'] is not None or row['task_forward_anchor'] is not None
                   for row in result['frames'])):
        raise RuntimeError('文件回放出现无依据的行动、提示或未撤销终态')
    summary = {'schema': 'ai-eyes-orin-file-replay-result.v1',
               'evidence': 'recorded_offline_replay_on_orin', 'source_session': result['source_session'],
               'capture_time_domain': result['frames'][0]['capture_time_domain'],
               'frames': result['frame_count'], 'pose_states': dict(counts),
               'route_query_count': len(route_rows),
               'route_states': dict(Counter(row['saved_route_location']['route_status'] for row in route_rows)),
               'route_actionable_count': route_actionable_count,
               'guidance_event_count': result['guidance_probe']['guidance_event_count'],
               'eof_revoked': eof_revoked,
               'result_file': str(results_dir / result_name),
               'summary_file': str(results_dir / summary_name),
               'dependencies': versions, 'source_sha256': result['source_sha256'],
               'limits': '文件回放与软件联调；非实时相机、独立复走、佩戴或真实声振验收'}
    for filename, payload in ((result_name, result), (summary_name, summary)):
        destination = results_dir / filename
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=results_dir,
                                         prefix=stem + '_', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(json.dumps(run(args.config), ensure_ascii=False))


if __name__ == '__main__':
    main()
