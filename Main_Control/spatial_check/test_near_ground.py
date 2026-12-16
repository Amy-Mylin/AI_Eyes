"""近地试验检查的时效、缺测和独立立物检测。"""

import unittest

import numpy as np

from near_ground import NearGround, TRIAL_PROFILE, inspect_frame


INTR = {'height': 480, 'width': 640, 'fx': 384.125, 'fy': 384.125,
        'cx': 323.568, 'cy': 245.902}


def flat_depth():
    yy, xx = np.indices((480, 640))
    ray = np.stack(((xx - INTR['cx']) / INTR['fx'],
                    (yy - INTR['cy']) / INTR['fy'], np.ones_like(xx)), axis=-1)
    up = np.array([0., -.7, -.714])
    up /= np.linalg.norm(up)
    floor_depth = -.7 / (ray @ up)
    raw = np.clip(np.round(floor_depth * 1000), 1, 65534).astype(np.uint16)
    return raw, ray, floor_depth, up


def far_edge_board():
    """竖板的实测表面在区内，但其地面延长射线可能落在区外。"""
    raw, ray, floor_depth, up = flat_depth()
    forward = np.array([0., 0., 1.])
    forward -= up * (up @ forward)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    board_depth = 1.03 / (ray @ forward)
    board_point = ray * board_depth[..., None]
    board_height = board_point @ up + .7
    board_x = board_point @ right
    hit = ((board_depth > 0) & (board_depth < floor_depth)
           & (np.abs(board_x) < .12) & (board_height >= 0) & (board_height <= .30))
    raw[hit] = np.round(board_depth[hit] * 1000).astype(np.uint16)
    return raw


class NearGroundTests(unittest.TestCase):
    def observer(self):
        return NearGround(dict(TRIAL_PROFILE))

    def feed(self, observer, raw, seq, observed_ns=None, **kwargs):
        observed_ns = 1_000_000_000 + seq * 50_000_000 if observed_ns is None else observed_ns
        return observer.observe(raw, .001, INTR, session='s', epoch=1, seq=seq,
                                observed_ns=observed_ns,
                                now_ns=observed_ns + 50_000_000, **kwargs)

    def test_three_new_frames_confirm_only_limited_ground(self):
        raw, *_ = flat_depth()
        observer = self.observer()
        self.assertEqual(self.feed(observer, raw, 1)['status'], 'unknown')
        self.assertEqual(self.feed(observer, raw, 2)['status'], 'unknown')
        result = self.feed(observer, raw, 3)
        self.assertEqual(result['status'], 'clear')
        self.assertEqual(result['sourceRef'], 's:epoch1:3')
        self.assertEqual(result['deadlineNs'], result['observedNs'] + 500_000_000)
        self.assertFalse(result['footSpaceConfirmed'])
        self.assertFalse(result['movementPermission'])
        self.assertEqual(result['coverage']['floorCells'], 36)

    def test_blank_depth_and_motion_revoke(self):
        raw, *_ = flat_depth()
        observer = self.observer()
        for seq in (1, 2, 3):
            self.feed(observer, raw, seq)
        missing = self.feed(observer, np.zeros_like(raw), 4)
        self.assertEqual(missing['status'], 'unknown')
        self.assertIn('不足', missing['reason'])
        self.feed(observer, raw, 5)
        moved = self.feed(observer, raw, 6, camera_moved=True)
        self.assertEqual(moved['status'], 'unknown')
        self.assertIn('转动', moved['reason'])
        self.assertEqual(self.feed(observer, raw, 7)['status'], 'unknown')

    def test_expiry_and_sequence_break_revoke(self):
        raw, *_ = flat_depth()
        observer = self.observer()
        for seq in (1, 2, 3):
            self.feed(observer, raw, seq)
        expired = observer.observe(raw, .001, INTR, session='s', epoch=1, seq=4,
                                   observed_ns=1_200_000_000, now_ns=1_700_000_000)
        self.assertEqual(expired['status'], 'unknown')
        self.assertIn('时效', expired['reason'])
        self.feed(observer, raw, 5)
        broken = self.feed(observer, raw, 7)
        self.assertEqual(broken['status'], 'unknown')
        self.assertIn('断裂', broken['reason'])

    def test_far_edge_vertical_board_is_not_clear(self):
        result = inspect_frame(far_edge_board(), .001, INTR, TRIAL_PROFILE)
        self.assertEqual(result['candidateStatus'], 'blocked')
        self.assertGreater(result['obstacle']['returns'], 1000)

    def test_outside_region_occlusion_is_unknown(self):
        raw, *_ = flat_depth()
        raw[300:460, 250:390] -= 300
        result = inspect_frame(raw, .001, INTR, TRIAL_PROFILE)
        self.assertEqual(result['candidateStatus'], 'unknown')
        self.assertEqual(result['obstacle']['occupiedCells'], 0)
        self.assertGreater(result['coverage']['occludedCells'], 0)

    def test_invalid_input_and_old_epoch_do_not_rewind_high_water(self):
        raw, *_ = flat_depth()
        observer = self.observer()
        for seq in (1, 2, 3):
            self.feed(observer, raw, seq)
        bad = observer.observe(raw, .001, INTR, session='s', epoch=1, seq=True,
                               observed_ns=1_200_000_000, now_ns=1_250_000_000)
        self.assertEqual(bad['status'], 'unknown')
        self.assertIsNone(bad['sourceRef'])
        observer.clear()
        old = self.feed(observer, raw, 2)
        self.assertEqual(old['status'], 'unknown')
        self.assertIn('倒序', old['reason'])
        fresh = observer.observe(raw, .001, INTR, session='s', epoch=2, seq=1,
                                 observed_ns=2_000_000_000, now_ns=2_050_000_000)
        self.assertEqual(fresh['status'], 'unknown')
        retired = observer.observe(raw, .001, INTR, session='s', epoch=1, seq=4,
                                   observed_ns=2_100_000_000, now_ns=2_150_000_000)
        self.assertEqual(retired['status'], 'unknown')
        self.assertIn('旧epoch', retired['reason'])
        self.assertEqual(observer.current_identity, ('s', 2))
        new_session = observer.observe(raw, .001, INTR, session='new', epoch=1, seq=1,
                                       observed_ns=3_000_000_000, now_ns=3_050_000_000)
        self.assertEqual(new_session['status'], 'unknown')
        retired_session = observer.observe(raw, .001, INTR, session='s', epoch=3, seq=1,
                                           observed_ns=3_100_000_000, now_ns=3_150_000_000)
        self.assertEqual(retired_session['status'], 'unknown')
        self.assertIn('退役', retired_session['reason'])
        for value in (None, float('nan'), 1.5, True):
            rejected = observer.observe(raw, .001, INTR, session='new', epoch=1, seq=2,
                                        observed_ns=value, now_ns=2_200_000_000)
            self.assertEqual(rejected['status'], 'unknown')
        bad_intr = dict(INTR, cx=float('nan'))
        rejected = observer.observe(raw, .001, bad_intr, session='new', epoch=1, seq=2,
                                    observed_ns=3_250_000_000, now_ns=3_300_000_000)
        self.assertEqual(rejected['status'], 'unknown')
        self.assertIn('内参', rejected['reason'])

    def test_obstacle_reports_on_first_frame(self):
        observer = self.observer()
        result = self.feed(observer, far_edge_board(), 1)
        self.assertEqual(result['status'], 'blocked')
        self.assertEqual(result['confirmFrames'], 1)

    def test_current_obstacle_survives_motion_or_sequence_gap(self):
        observer = self.observer()
        raw = far_edge_board()
        moved = self.feed(observer, raw, 1, camera_moved=True)
        self.assertEqual(moved['status'], 'blocked')
        self.assertFalse(moved['movementPermission'])
        broken = self.feed(observer, raw, 3)
        self.assertEqual(broken['status'], 'blocked')
        clear_raw, *_ = flat_depth()
        self.assertEqual(self.feed(observer, clear_raw, 4, camera_moved=True)['status'], 'unknown')

    def test_box_top_plane_cannot_replace_floor(self):
        raw, *_ = flat_depth()
        # 整幅只有一个平行箱顶，距镜头约35厘米，没有原地面可见。
        top = np.round(raw.astype(float) * .5).astype(np.uint16)
        result = inspect_frame(top, .001, INTR, TRIAL_PROFILE)
        self.assertEqual(result['candidateStatus'], 'unknown')
        self.assertIsNone(result['plane'])


if __name__ == '__main__':
    unittest.main()
