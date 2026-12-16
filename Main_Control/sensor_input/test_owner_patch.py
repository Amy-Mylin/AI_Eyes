"""仅本地文件预检；不运行盒端相机、焦点控制或完整数据批次。"""
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build_owner_patch as patcher
from input import SharedInput
from owner_path import validate_run_directory
from producer import from_scene_capture


class OwnerPatchTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.eyes = Path(self.temp.name) / 'Eyes'
        self.app = self.eyes / 'camera-imx708-validation' / 'app'
        self.app.mkdir(parents=True)
        self.target = self.app / 'dual_rgb_depth_check.py'
        self.target.write_bytes(patcher.SNAPSHOT.read_bytes())
        (self.app / 'imx708_focus.py').write_bytes(patcher.FOCUS_SNAPSHOT.read_bytes())

    def command(self, action):
        return subprocess.run([sys.executable, str(patcher.BASE / 'build_owner_patch.py'),
                               action, '--workspace', str(self.eyes)],
                              text=True, capture_output=True)

    def test_public_check_apply_and_byte_locked_owner(self):
        compatible = subprocess.run([sys.executable, str(patcher.BASE / 'build_owner_patch.py')],
                                    text=True, capture_output=True)
        self.assertEqual(compatible.returncode, 0, compatible.stderr)
        self.assertEqual(patcher.digest(patcher.PATCH.read_bytes()), patcher.PATCH_SHA256)
        self.assertEqual(self.command('check').returncode, 0)
        changed = self.target.read_bytes() + b'\n# unrelated tail\n'
        self.target.write_bytes(changed)
        for action in ('check', 'apply'):
            rejected = self.command(action)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn(patcher.OWNER_SHA256, rejected.stderr)
            self.assertIn(patcher.digest(changed), rejected.stderr)
            self.assertEqual(self.target.read_bytes(), changed)
        self.target.write_bytes(patcher.SNAPSHOT.read_bytes())
        applied = self.command('apply')
        self.assertEqual(applied.returncode, 0, applied.stderr)
        self.assertEqual(self.target.read_bytes(), patcher.render_patch(patcher.SNAPSHOT.read_bytes())[1].encode())

    def test_render_entry_and_review_snapshots_locked(self):
        source = patcher.SNAPSHOT.read_bytes()
        for changed in (source + b'\n', source.replace(b'import json', b'import json ', 1)):
            with self.assertRaisesRegex(ValueError, 'expected=.*actual='):
                patcher.render_patch(changed)
            with self.assertRaisesRegex(ValueError, 'expected=.*actual='):
                patcher.candidate(changed.decode())
        focus = patcher.FOCUS_SNAPSHOT
        original = focus.read_bytes()
        # 不改快照原件：临时替身验证审核版本门。
        temporary = Path(self.temp.name) / 'wrong-focus.txt'
        temporary.write_bytes(original + b'\n')
        prior = patcher.FOCUS_SNAPSHOT
        try:
            patcher.FOCUS_SNAPSHOT = temporary
            with self.assertRaisesRegex(ValueError, 'expected=.*actual='):
                patcher.verify_snapshots()
        finally:
            patcher.FOCUS_SNAPSHOT = prior

    def test_tampered_published_patch_rejected_before_target_change(self):
        temporary = Path(self.temp.name) / 'tampered.patch'
        temporary.write_bytes(patcher.PATCH.read_bytes() + b'\n')
        original = patcher.PATCH
        before = self.target.read_bytes()
        try:
            patcher.PATCH = temporary
            with self.assertRaisesRegex(ValueError, 'expected=.*actual='):
                patcher.check_workspace(self.eyes, patcher.verify_snapshots())
        finally:
            patcher.PATCH = original
        self.assertEqual(self.target.read_bytes(), before)

    def test_run_name_and_sibling_symlink(self):
        self.assertEqual(validate_run_directory('中文-运行_01', self.target),
                         self.eyes / 'camera-imx708-validation' / 'results' / 'rgb-depth-check' / '中文-运行_01')
        for name in ('', '.', '..', '../escape', 'a/b', 'a\\b', '/tmp/x',
                     'C:\\temp', '\\\\server\\share', 'CON', 'NUL.txt', 'foo.', 'foo ',
                     'a:b', 'x\x00y', 'x\ny'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_run_directory(name, self.target)
        root = self.eyes / 'camera-imx708-validation' / 'results'
        root.mkdir()
        other = root / 'other-run-area'
        other.mkdir()
        try:
            (root / 'rgb-depth-check').symlink_to(other, target_is_directory=True)
        except OSError:
            self.skipTest('当前平台不允许创建测试目录链接')
        with self.assertRaises(ValueError):
            validate_run_directory('safe', self.target)

    def test_same_parent_alias_is_rejected_even_without_platform_symlink(self):
        source = Path.resolve
        def redirected(path, *args, **kwargs):
            if path.name == 'rgb-depth-check':
                return source(path, *args, **kwargs).with_name('other-run-area')
            return source(path, *args, **kwargs)
        with patch.object(Path, 'resolve', redirected), self.assertRaises(ValueError):
            validate_run_directory('safe', self.target)

    def test_candidate_rejects_bad_run_before_focus_import_and_mkdir(self):
        self.target.write_bytes(patcher.render_patch(patcher.SNAPSHOT.read_bytes())[1].encode())
        package = self.eyes / 'sensor_input'
        package.mkdir()
        (package / 'owner_path.py').write_bytes((patcher.BASE / 'owner_path.py').read_bytes())
        marker = Path(self.temp.name) / 'focus-imported.txt'
        (self.app / 'imx708_focus.py').write_text(
            f"from pathlib import Path\nPath({str(marker)!r}).write_text('imported')\nraise RuntimeError('test stop')\n",
            encoding='utf8')
        profile = {'run_id': '../escape', 'session_id': 's',
            'rgb': {'size_hw': [540, 960], 'device_id': 'SC', 'identity_kind': 'sensor_port'},
            'depth': {'size_hw': [480, 640], 'device_id': 'D435i', 'identity_kind': 'serial'}}
        config = Path(self.temp.name) / 'profiles.json'
        config.write_text(json.dumps(profile), encoding='utf8')
        cmd = [sys.executable, str(self.target), '--device', '--profiles', str(config)]
        rejected = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn('run_id 必须是单个安全目录名', rejected.stderr)
        self.assertFalse(marker.exists())
        self.assertFalse((self.eyes / 'camera-imx708-validation' / 'results').exists())
        profile['run_id'] = '中文-运行_01'
        config.write_text(json.dumps(profile, ensure_ascii=False), encoding='utf8')
        reached_import = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(reached_import.returncode, 0)
        self.assertTrue(marker.exists())
        self.assertIn('test stop', reached_import.stderr)

    def test_file_two_consumer_small_sample(self):
        folder = Path(__file__).resolve().parents[2] / 'Scene_Capture' / 'captures' / '20261109_165408'
        if not folder.exists():
            self.skipTest('真实批次不在本机')
        seen_a, seen_b = [], []
        bus = SharedInput(itertools.islice(from_scene_capture(folder), 2))
        bus.subscribe(seen_a.append)
        bus.subscribe(seen_b.append)
        self.assertEqual(bus.run()['state'], 'eof')
        self.assertEqual(len(seen_a), 2)
        self.assertEqual([p.meta['sequence'] for p in seen_b], [0, 1])
        self.assertIsNot(seen_a[0].meta, seen_b[0].meta)
        self.assertIsNot(seen_a[0].rgb_bgr, seen_b[0].rgb_bgr)
        self.assertEqual(seen_a[0].meta['source']['kind'], 'owner_file')


if __name__ == '__main__':
    unittest.main()
