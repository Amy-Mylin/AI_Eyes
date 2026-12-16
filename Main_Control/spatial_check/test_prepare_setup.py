"""临时目录验证中文准备、独占发布和0米量具；无设备操作。"""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from capture import load_setup, read_ruler_width
from prepare_setup import Cancelled, measured_height, prepare
from test_review_capture import ReviewCaptureTests


VALUES = ('tester-1', '卷尺A', '123.4', '镜头沿地面标线正前方', '支架锁紧',
          '室内平整硬地', '两椅与后方纸箱位置已记', '地面胶带箭头')


class PrepareSetupTests(unittest.TestCase):
    def test_setup_and_capture_cli_preflight(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            target = base / "config with space's" / 'setup.json'
            results = base / 'results'
            sdk = base / 'SDK folder'
            sdk.mkdir()
            capture = Path(__file__).with_name('capture.py').resolve()
            values = iter(VALUES)
            prompts = []
            def answer(prompt):
                prompts.append(prompt)
                return next(values)
            output = io.StringIO()
            with redirect_stdout(output):
                command = prepare(target, results, sdk, capture, read=answer)
            self.assertIn('123.4 厘米 = 配置记录 1.234 米',output.getvalue())
            self.assertEqual(len(prompts),8)
            self.assertIn('操作员代号',prompts[0])
            self.assertIn('量具',prompts[1])
            self.assertIn('单位厘米',prompts[2])
            data = load_setup(target)
            self.assertAlmostEqual(data['camera_mount']['height_m'],1.234)
            self.assertIn('tester-1',data['camera_mount']['source'])
            self.assertIn('卷尺A',data['camera_mount']['source'])
            self.assertIn('tester-1',data['scene']['source'])
            self.assertIsNone(data['body']['width_m'])
            self.assertIsNone(data['body']['clearance_m'])
            words = shlex.split(command)
            self.assertIn('--start',words)
            self.assertEqual(words[words.index('--setup')+1],str(target))
            self.assertEqual(Path(words[words.index('--out')+1]).parent,results)
            self.assertEqual(words[0],f'PYTHONPATH={sdk}')
            self.assertEqual(words[1:3],['python3','-B'])
            preflight = subprocess.run([sys.executable,str(capture),'--setup',str(target),
                                        '--out',str(base/'not-created')],
                                       capture_output=True,text=True,check=True)
            self.assertIn('未启流',preflight.stdout)
            self.assertFalse((base/'not-created').exists())
            old = target.read_bytes()
            with self.assertRaises(FileExistsError):
                prepare(target,results,sdk,capture,read=lambda _: self.fail('同名时不应提示'))
            self.assertEqual(target.read_bytes(),old)
            self.assertFalse(list(target.parent.glob('.setup-pending-*')))

    def test_cancel_eof_interrupt_and_missing_required_leave_no_file(self):
        for label, reader, error in (
                ('cancel',lambda _:'q',Cancelled),
                ('eof',lambda _:(_ for _ in ()).throw(EOFError()),EOFError),
                ('interrupt',lambda _:(_ for _ in ()).throw(KeyboardInterrupt()),KeyboardInterrupt),
                ('blank_then_cancel',iter(('', 'q')).__next__,Cancelled)):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as folder:
                target = Path(folder)/'config'/'setup.json'
                if label=='blank_then_cancel':
                    answers = iter(('', 'q'))
                    reader = lambda _: next(answers)
                with self.assertRaises(error):
                    prepare(target,Path(folder)/'results',Path(folder)/'sdk',
                            Path(__file__).with_name('capture.py').resolve(),read=reader)
                self.assertFalse(target.exists())
                self.assertFalse(target.parent.exists())

    def test_zero_missing_negative_and_nan_ruler_flow(self):
        for answers, expected in ((['0'],0.0),([''],None),(['-1','0'],0.0),(['NaN','0'],0.0)):
            with patch('builtins.input',side_effect=answers):
                self.assertEqual(read_ruler_width(),expected)
        fixture = ReviewCaptureTests('test_pending_body_yields_consumable_v2_and_ruler_sidecar')
        fixture.setUp()
        try:
            fixture.manifest['stages'][1]['ruler_clearance_m'] = 0
            zero = fixture.review('zero')
            self.assertEqual(zero['stages'][1]['ruler_edge_clearance_m'],0)
            self.assertIsNotNone(zero['stages'][1]['surface_gap_minus_ruler_m'])
            entry = json.loads((fixture.base/'zero/inputs/01_宽.json').read_text(encoding='utf-8'))
            row = json.loads((fixture.base/'zero/spatial_results.v2.jsonl').read_text(encoding='utf-8').splitlines()[1])
            self.assertEqual(entry['reference_ruler']['clearance_m'],0)
            self.assertEqual(row['reference_ruler']['clearance_m'],0)
            fixture.manifest['stages'][1]['ruler_clearance_m'] = None
            missing = fixture.review('missing')
            self.assertIsNone(missing['stages'][1]['ruler_edge_clearance_m'])
            self.assertIsNone(missing['stages'][1]['surface_gap_minus_ruler_m'])
            fixture.manifest['stages'][1]['ruler_clearance_m'] = -1
            negative = fixture.review('negative')
            self.assertIsNone(negative['stages'][1]['ruler_edge_clearance_m'])
            self.assertIn('已拒绝',negative['stages'][1]['ruler_error'])
        finally:
            fixture.tearDown()

    def test_height_only_requires_representable_positive_meters(self):
        for text, expected in (('1',.01),('300',3.0),('1e-320',1e-322)):
            self.assertEqual(measured_height(lambda _:text),expected)
        for invalid in ('1e-400','1e400','NaN','0','-1'):
            answers = iter((invalid,'100'))
            self.assertEqual(measured_height(lambda _:next(answers)),1.0)


if __name__ == '__main__':
    unittest.main()
