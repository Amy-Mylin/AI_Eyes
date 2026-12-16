"""慢到原射线只续旧静态层，不改动态500毫秒或复活疑点。"""
import unittest

import numpy as np

from connected_bypass_candidate import ConnectedBypassCandidate


class SampledStaticCommitTest(unittest.TestCase):
    def make_candidate(self, support='controlled_static_free_memory'):
        candidate = ConnectedBypassCandidate(native_workers=1)
        candidate.identity = ('same-map',)
        candidate.last_result = {'status': 'candidate'}
        candidate.last_sequence = 3
        shape = (1, 1, 3, 16)
        candidate.static_layer_expiry = np.full(shape, 10., dtype=float)
        candidate.static_layer_last_observed = np.full(shape, 1., dtype=float)
        candidate.static_layer_original_deadline = np.full(shape, 1.5, dtype=float)
        candidate.static_layer_source = np.ones(shape, dtype=np.int32)
        candidate.static_layer_source_records = {1: {
            'frame_id': 'f1', 'raw_depth_sha256': 'raw1',
            'pose_T_anchor_camera': [[1, 0, 0, 0], [0, 1, 0, 0],
                                     [0, 0, 1, 0], [0, 0, 0, 1]],
            'pose_quality': 'tracked', 'observed_s': 1.,
            'original_dynamic_deadline_s': 1.5}}
        candidate.floor_cells[0, 0] = {'source_frame_id': 'f1',
            'raw_depth_sha256': 'raw1', 'last_observed_s': 1.,
            'expires_at_s': 10.}
        candidate.static_free_cells[0, 0] = {'source_frame_id': 'f1',
            'raw_depth_sha256': 'raw1', 'last_observed_s': 1.,
            'original_dynamic_deadline_s': 1.5, 'static_expires_at_s': 10.}
        candidate.cells[0, 0] = {'state': '已观测', 'support_kind': support,
            'source_frame_id': 'f3' if support == 'current_dynamic' else 'f1',
            'static_free_source_frame_id': 'f1',
            'dynamic_source_frame_id': 'f3' if support == 'current_dynamic' else None,
            'expires_at_s': 2.5 if support == 'current_dynamic' else 10.}
        return candidate

    def prepared(self):
        return {'identity_repr': repr(('same-map',)), 'scene_id': 'scene',
            'frame_number': 2, 'frame_id': 'f2', 'observed_s': 2.,
            'source_max_age_s': .5, 'scene_valid_until_s': 20.,
            'static_floor_ttl_s': 10., 'static_free_ttl_s': 10.,
            'raw_depth_sha256': 'raw2',
            'pose_T_anchor_camera': [[1, 0, 0, 0], [0, 1, 0, 0],
                                     [0, 0, 1, 0], [0, 0, 0, 1]],
            'pose_quality': 'tracked', 'covered': np.ones((1, 1, 3, 16), bool),
            'veto': np.zeros((1, 1), bool)}

    def test_dynamic_current_source_and_deadline_never_extended(self):
        candidate = self.make_candidate('current_dynamic')
        self.assertEqual(candidate.commit_static_refresh(self.prepared(), now_s=2.1), 0)
        self.assertEqual(candidate.cells[0, 0]['source_frame_id'], 'f3')
        self.assertEqual(candidate.cells[0, 0]['expires_at_s'], 2.5)
        self.assertNotIn(2, candidate.static_layer_source_records)

    def test_old_static_only_refreshes_if_no_new_veto(self):
        candidate = self.make_candidate()
        self.assertEqual(candidate.commit_static_refresh(self.prepared(), now_s=2.1), 1)
        self.assertEqual(candidate.cells[0, 0]['static_free_source_frame_id'], 'f2')
        self.assertEqual(candidate.cells[0, 0]['static_free_expires_at_s'], 12.)
        for veto in ('weak', 'strong', 'newer'):
            with self.subTest(veto=veto):
                candidate = self.make_candidate()
                if veto == 'weak':
                    candidate.pending_sparse_since[0, 0] = 2.05
                elif veto == 'strong':
                    candidate.static_layer_expiry[0, 0, 0, 0] = 0.
                else:
                    candidate.static_layer_last_observed[:] = 3.
                self.assertEqual(candidate.commit_static_refresh(
                    self.prepared(), now_s=2.1), 0)
                self.assertNotIn(2, candidate.static_layer_source_records)


if __name__ == '__main__':
    unittest.main()
