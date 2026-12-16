"""有限地面证据只更新局部事实，风险、暂停和来源失效不能被正例盖过。"""
import unittest

from observation_recovery import ObservationRecovery


class GroundSemanticsTests(unittest.TestCase):
    def setUp(self):
        self.machine=ObservationRecovery()

    def frame(self, seq, status=None, **changes):
        stamp=seq*100_000_000
        ref=f'walk:epoch1:{seq}'
        ctx=dict(session='walk',epoch=1,seq=seq,observedNs=stamp,
                 nowNs=stamp+1_000_000,sourceRef=ref,rawState='unknown',
                 missingArea='connection' if status=='clear' else 'foot')
        if status is not None:
            ctx['nearGround']=dict(status=status,sourceRef=ref,
                                   observedNs=stamp,deadlineNs=stamp+500_000_000)
        ctx.update(changes)
        return self.machine.update(ctx)

    def test_clear_patch_stays_partial_and_does_not_repeat_look_down(self):
        first=self.frame(1,'clear')
        self.assertEqual(first['recoveryState'],'partial_observation')
        self.assertEqual(first['cueKind'],'ground_seen')
        self.assertTrue(first['stopRequired'])
        self.assertIsNone(self.frame(2,'clear')['cueKind'])

    def test_blocked_overrides_ground_and_recovers_only_once(self):
        self.frame(1,'clear')
        self.assertEqual(self.frame(2,'blocked')['cueKind'],'ground_blocked')
        self.assertEqual(self.frame(3,'clear')['cueKind'],'ground_restored')
        self.assertIsNone(self.frame(4,'clear')['cueKind'])

    def test_other_current_risk_overrides_clear_patch(self):
        out=self.frame(1,'clear',rawState='blocked')
        self.assertEqual(out['recoveryState'],'blocked')
        self.assertEqual(out['cueKind'],'blocked')

    def test_old_source_and_extended_deadline_do_not_confirm_ground(self):
        for change in ({'sourceRef':'other:epoch1:1'},
                       {'observedNs':0}, {'deadlineNs':900_000_000}):
            with self.subTest(change=change):
                self.machine=ObservationRecovery()
                ground=dict(status='clear',sourceRef='walk:epoch1:1',
                            observedNs=100_000_000,deadlineNs=600_000_000)
                ground.update(change)
                out=self.frame(1,nearGround=ground)
                self.assertNotEqual(out['recoveryState'],'partial_observation')
                self.assertTrue(out['stopRequired'])

    def test_new_view_is_new_surface_not_old_obstacle_restore(self):
        self.frame(1,'blocked')
        self.machine.invalidate_ground()
        self.assertEqual(self.frame(2,'clear')['cueKind'],'ground_seen')

    def test_pause_and_stop_cannot_be_revived_by_current_ground(self):
        self.frame(1,'blocked')
        self.frame(2,command='pause')
        self.assertIsNone(self.frame(3,'clear')['cueKind'])
        self.assertEqual(self.machine.state,'paused')
        self.frame(4,command='resume')
        self.assertEqual(self.frame(5,'clear')['cueKind'],'ground_seen')
        self.frame(6,command='stop')
        self.assertIsNone(self.frame(7,'clear')['cueKind'])
        self.assertEqual(self.machine.state,'ended')


if __name__=='__main__':
    unittest.main()
