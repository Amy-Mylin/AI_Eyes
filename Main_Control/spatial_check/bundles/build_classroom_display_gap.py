"""从现行0887包定向生成教室展示依据候选包；不读取工作树运行源码。"""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE_NAME = 'classroom_occlusion_integrated_20261112_0887c6949f8a'
BASE_ZIP = HERE / f'{BASE_NAME}.zip'
BASE_MANIFEST = HERE / f'{BASE_NAME}_manifest.json'
SPATIAL = Path('Main_Control/spatial_check')
RUNNER = SPATIAL / 'classroom_runner.py'
AUDIO = SPATIAL / 'classroom_audio.py'
REPLAY = SPATIAL / 'replay_classroom_recovery.py'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def replace_once(source, old, new, label):
    if source.count(old) != 1:
        raise ValueError(f'{label} 定向补丁锚点不是唯一：{source.count(old)}')
    return source.replace(old, new, 1)


def patch_runner(source):
    source = replace_once(source, 'HEARTBEAT_NS = 5_000_000_000\n',
                          'HEARTBEAT_NS = 5_000_000_000\nNARROW_RATIO = .65\nNARROW_REQUIRED_FRAMES = 3\n',
                          'runner constants')
    source = replace_once(source,
        "self.narrow_count = self.narrow_count + 1 if pair and pair['gap_px'] <= .65 * self.baseline_gap else 0",
        "self.narrow_count = self.narrow_count + 1 if pair and pair['gap_px'] <= NARROW_RATIO * self.baseline_gap else 0",
        'runner ratio')
    source = replace_once(source,
        'current_risk = self.risk_count >= 3 or self.narrow_count >= 3',
        'current_risk = self.risk_count >= 3 or self.narrow_count >= NARROW_REQUIRED_FRAMES',
        'runner confirmation')
    old = """        if self.blocked:
            state = 'blocked'
            text = ('前方可见空隙变窄，先停一下' if self.narrow_count >= 3 and self.risk_count < 3
                    else '前方可见空隙出现新遮挡，先停一下')
        elif visible['visible']:
"""
    new = """        if self.blocked:
            state = 'blocked'
            if not current_risk:
                text = '先停一下，等待重新确认'
            else:
                text = ('前方可见空隙变窄，先停一下'
                        if self.narrow_count >= NARROW_REQUIRED_FRAMES and self.risk_count < 3
                        else '前方可见空隙出现新遮挡，先停一下')
        elif visible['visible']:
"""
    source = replace_once(source, old, new, 'runner held text')
    old = """        row = {'state': state, 'text': text, 'candidate': visible['candidate'],
               'pair': pair, 'metrics': metrics}
        if self.recovery_mode:
"""
    new = """        row = {'state': state, 'text': text, 'candidate': visible['candidate'],
               'pair': pair, 'metrics': metrics}
        if self.blocked and not current_risk:
            gap_reason = 'held'
        elif current_risk and self.risk_count >= 3:
            gap_reason = 'occlusion'
        elif current_risk and self.narrow_count >= NARROW_REQUIRED_FRAMES:
            gap_reason = 'narrow'
        elif self.narrow_count > 0:
            gap_reason = 'pending'
        else:
            gap_reason = 'observing'
        row['gap_evidence'] = {
            'sourceRef': f'{self.identity}:{seq}',
            'span': pair['span_px'] if pair else None,
            'baselinePx': float(self.baseline_gap),
            'currentPx': float(pair['gap_px']) if pair else None,
            'narrowFrames': self.narrow_count,
            'newNearFraction': float(near),
            'nearFrames': self.risk_count,
            'reason': gap_reason,
            'thresholdRatio': NARROW_RATIO,
            'requiredFrames': NARROW_REQUIRED_FRAMES,
        }
        if self.recovery_mode:
"""
    source = replace_once(source, old, new, 'runner evidence')
    source = replace_once(source,
        "                               occlusion_event=row.get('occlusion_exit'))",
        "                               occlusion_event=row.get('occlusion_exit'),\n"
        "                               gap_evidence=row.get('gap_evidence'))",
        'runner voice input')
    source = replace_once(source,
        "                  'movementPermission': False}\n        self.record(record)",
        "                  'movementPermission': False}\n"
        "        if 'gap_evidence' in row and emitted_ns < valid_until:\n"
        "            record['gapEvidence'] = row['gap_evidence']\n"
        "        self.record(record)",
        'runner observation')
    source = replace_once(source,
        "                   'recordDir': str(self.out)}\n        emit(display)",
        "                   'recordDir': str(self.out)}\n"
        "        if 'gapEvidence' in record:\n"
        "            display['gapEvidence'] = record['gapEvidence']\n"
        "        emit(display)",
        'runner frame')
    return source


def patch_audio(source):
    source = replace_once(source,
        "        self.had_risk = False\n        self.risk_phrase = None\n        self.restored_active = False",
        "        self.had_risk = False\n        self.risk_phrase = None\n"
        "        self.risk_deadline_ns = -1\n        self.restored_active = False",
        'voice init')
    source = replace_once(source,
        "            self.risk_phrase = None\n            self.restored_active = False",
        "            self.risk_phrase = None\n            self.risk_deadline_ns = -1\n            self.restored_active = False",
        'voice raw expiry')
    source = replace_once(source,
        "            self.had_risk = False\n\n    def observe(",
        "            self.had_risk = False\n"
        "        if self.risk_deadline_ns > 0 and now_ns >= self.risk_deadline_ns:\n"
        "            self.player.cancel('已确认风险原期限到期', reset_segment=True)\n"
        "            self.risk_phrase = None\n"
        "            self.risk_deadline_ns = -1\n\n    def observe(",
        'voice risk expiry')
    source = replace_once(source,
        '                recovery_trend=None, source_deadline_ns=None, occlusion_event=None):',
        '                recovery_trend=None, source_deadline_ns=None, occlusion_event=None,\n'
        '                gap_evidence=None):',
        'voice signature')
    old = """        self.tick(now_ns)
        if state in ('blocked', '新增遮挡'):
            phrase = 'narrow' if '变窄' in text else 'blocked'
"""
    new = """        self.tick(now_ns)
        gap_reason = gap_evidence.get('reason') if gap_evidence is not None else None
        if (state in ('blocked', '新增遮挡') and gap_evidence is not None
                and gap_reason not in ('narrow', 'occlusion')):
            # 保持帧不续旧风险音；旧请求仍按原帧期限结束。
            self.candidate_start_ns = None
            self.restored_active = False
            return
        if state in ('blocked', '新增遮挡'):
            phrase = ('narrow' if gap_reason == 'narrow' else 'blocked' if gap_reason == 'occlusion'
                      else 'narrow' if '变窄' in text else 'blocked')
"""
    source = replace_once(source, old, new, 'voice held and explicit reason')
    source = replace_once(source,
        '            self.risk_phrase = phrase\n            self.recovery_restored_started',
        "            self.risk_phrase = phrase\n"
        "            self.risk_deadline_ns = (raw_deadline if gap_reason in ('narrow', 'occlusion') else -1)\n"
        '            self.recovery_restored_started',
        'voice confirmed deadline')
    source = replace_once(source,
        "            self.risk_phrase = None\n        if state in ('unknown', '待确认'):",
        "            self.risk_phrase = None\n            self.risk_deadline_ns = -1\n"
        "        if state in ('unknown', '待确认'):",
        'voice risk withdrawn')
    source = replace_once(source,
        "        self.risk_phrase = None\n        self.restored_active = False\n\n\ndef bluetooth_sink",
        "        self.risk_phrase = None\n        self.risk_deadline_ns = -1\n"
        "        self.restored_active = False\n\n\ndef bluetooth_sink",
        'voice other state')
    source = replace_once(source,
        "        if exit_code is not None:\n            row['exitCode'] = exit_code\n        self.emit(row)",
        "        if exit_code is not None:\n            row['exitCode'] = exit_code\n"
        "        if phrase:\n            row['sourceSeq'] = seq\n"
        "        self.emit(row)",
        'audio original source sequence')
    return source


def patch_replay(source):
    source = replace_once(source,
        "                          occlusion_event=result.get('occlusion_exit'))",
        "                          occlusion_event=result.get('occlusion_exit'),\n"
        "                          gap_evidence=result.get('gap_evidence'))",
        'file replay voice')
    source = replace_once(source,
        "                    'depthSha256': digest(path)}\n            stream.write(",
        "                    'depthSha256': digest(path)}\n"
        "            if 'gap_evidence' in result:\n"
        "                line['gapEvidence'] = result['gap_evidence']\n"
        "            stream.write(",
        'file replay frame')
    return source


def prepare_test_data(stage_spatial):
    for name in ('test_classroom_runner.py', 'test_classroom_audio.py'):
        shutil.copy2(ROOT / SPATIAL / name, stage_spatial / name)
    box_source = ROOT / SPATIAL / 'results' / 'continuous_box_20261111T135155Z_5521'
    box_target = stage_spatial / 'results' / box_source.name
    for name in ('result.json',):
        target = box_target / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(box_source / name, target)
    indices = list(range(936, 945)) + list(range(2490, 2496)) + [971, 972, 973]
    for index in indices:
        for folder, suffix in (('depth', 'png'), ('rgb', 'jpg')):
            source = box_source / folder / f'{index:04d}.{suffix}'
            if source.exists():
                target = box_target / folder / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    chair_source = ROOT / SPATIAL / 'results' / 'continuous_chairs_20261111T121347Z_d126' / 'result.json'
    chair_target = stage_spatial / 'results' / chair_source.parent.name / 'result.json'
    chair_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(chair_source, chair_target)


def build():
    base_manifest = json.loads(BASE_MANIFEST.read_text(encoding='utf-8'))
    members = {}
    with zipfile.ZipFile(BASE_ZIP) as archive:
        for item in base_manifest['files']:
            path = item['path']
            data = archive.read(path)
            if len(data) != item['bytes'] or sha(data) != item['sha256']:
                raise ValueError(f'现行包源码与清单不一致: {path}')
            members[path] = data
    if len(members) != 10:
        raise ValueError('现行包不是10份源码')
    patches = {RUNNER: patch_runner, AUDIO: patch_audio, REPLAY: patch_replay}
    for path, patch in patches.items():
        members[str(path).replace('\\', '/')] = patch(members[str(path).replace('\\', '/')].decode('utf-8')).encode('utf-8')
    fingerprint = sha(json.dumps({key: sha(value) for key, value in sorted(members.items())},
                            sort_keys=True).encode('utf-8'))[:12]
    release = f'classroom_display_gap_{fingerprint}'
    with tempfile.TemporaryDirectory(prefix='classroom_display_gap_') as folder:
        stage = Path(folder)
        for name, data in members.items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        spatial = stage / SPATIAL
        prepare_test_data(spatial)
        commands = [
            [sys.executable, '-m', 'py_compile', *members],
            [sys.executable, 'classroom_runner.py', '--help'],
            [sys.executable, '-m', 'unittest',
             'test_classroom_runner.RunnerTests.test_gap_reason_uses_current_confirmation_or_latched_state',
             'test_classroom_runner.RunnerTests.test_recorded_depth_gap_evidence_and_frame_forwarding',
             'test_classroom_runner.RunnerTests.test_pause_resume_fast_forward_and_original_identity',
             'test_classroom_audio.AudioTests.test_narrow_held_expiry_and_new_occlusion_sound',
             'test_classroom_audio.AudioTests.test_same_state_refresh_switch_and_exact_expiry',
             'test_classroom_audio.AudioTests.test_voice_unknown_latch_two_second_candidate_and_real_risk', '-v'],
        ]
        check_results = []
        for command in commands:
            cwd = stage if len(command) > 2 and command[2] == 'py_compile' else spatial
            outcome = subprocess.run(command, cwd=cwd,
                                     capture_output=True, text=True, encoding='utf-8', timeout=30)
            check_results.append({'command': command[1:], 'exit_code': outcome.returncode,
                                  'stdout_tail': outcome.stdout[-700:], 'stderr_tail': outcome.stderr[-1400:]})
            if outcome.returncode:
                raise RuntimeError(json.dumps(check_results[-1], ensure_ascii=False))
    manifest = {
        'schema': 'classroom-occlusion-integrated-bundle.v2',
        'status': 'local_package_tests_passed_not_deployed',
        'release': release,
        'target_release': f'/home/mylin/Desktop/Eyes/spatial_check/releases/{release}',
        'base_release': BASE_NAME,
        'base_zip_sha256': sha(BASE_ZIP.read_bytes()),
        'files': [{'path': path, 'bytes': len(data), 'sha256': sha(data)}
                  for path, data in members.items()],
        'scope': ('从0887十源码定向加入gapEvidence、保持态文案/音频原风险期限及音频sourceSeq；'
                  '不带本地恢复补发与其他工作树改动'),
        'checks': check_results,
        'limits': '本地包内模块测试和文件回放；未部署、未开设备，需主控另核真实连续现场效果。',
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8')
    output = HERE / f'{release}.zip'
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
        archive.writestr('bundle_manifest.json', manifest_bytes)
    (HERE / f'{release}_manifest.json').write_bytes(manifest_bytes)
    print(release, sha(output.read_bytes()))
    return release


if __name__ == '__main__':
    build()
