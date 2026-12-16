"""离线入口参数回归；真实帧计算另由同入口完整回放核验。"""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import replay_route_rejoin as replay


class ReplayRouteRejoinCliTests(unittest.TestCase):
    def real_result(self):
        return {'frame_count': 82, 'local_pose_counts': {'tracking': 65, 'lost': 14, 'initializing': 3},
                'route_location_counts': {'localized': 6}}

    def test_default_inputs_keep_real_and_synthetic_and_seven_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'new-result'
            with patch('sys.argv', ['replay_route_rejoin.py', '--out-dir', str(out)]), \
                    patch.object(replay, 'real_replay', return_value=self.real_result()) as real, \
                    patch.object(replay, 'seven_frame_spatial', return_value={'sequence': []}) as seven, \
                    redirect_stdout(io.StringIO()):
                replay.main()
            real.assert_called_once_with(82, capture=replay.CAPTURE, route_path=replay.ROUTE)
            seven.assert_called_once_with()
            summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['real_frame_count'], 82)
            self.assertEqual(len(summary['synthetic_sequence']), 20)
            self.assertTrue(summary['seven_frame_checked'])
            self.assertTrue((out / 'synthetic_seven_frame_space.json').is_file())

    def test_explicit_relative_paths_and_skip_keep_both_required_sequences(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'new-result'
            capture, route = Path('data/20261109_165408'), Path('data/development_route.json')
            args = ['replay_route_rejoin.py', '--capture', str(capture), '--route', str(route),
                    '--out-dir', str(out), '--skip-seven-frame']
            with patch('sys.argv', args), \
                    patch.object(replay, 'real_replay', return_value=self.real_result()) as real, \
                    patch.object(replay, 'seven_frame_spatial') as seven, \
                    redirect_stdout(io.StringIO()):
                replay.main()
            real.assert_called_once_with(82, capture=capture, route_path=route)
            seven.assert_not_called()
            summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['real_frame_count'], 82)
            self.assertEqual(len(summary['synthetic_sequence']), 20)
            self.assertFalse(summary['seven_frame_checked'])
            self.assertTrue((out / 'real_rgbd_refusal.json').is_file())
            self.assertTrue((out / 'synthetic_control.json').is_file())
            self.assertFalse((out / 'synthetic_seven_frame_space.json').exists())

    def test_existing_output_directory_is_refused_before_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            sentinel = out / 'saved-evidence.txt'
            sentinel.write_text('keep', encoding='utf-8')
            with patch('sys.argv', ['replay_route_rejoin.py', '--out-dir', str(out)]), \
                    patch.object(replay, 'real_replay') as real, \
                    self.assertRaises(FileExistsError):
                replay.main()
            real.assert_not_called()
            self.assertEqual(sentinel.read_text(encoding='utf-8'), 'keep')


if __name__ == '__main__':
    unittest.main()
