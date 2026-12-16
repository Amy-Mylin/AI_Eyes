"""核对候选撤销时序，尤其是风险尚在确认时立即撤掉旧显示。"""
import unittest
from candidate_display import CandidateDisplay


class CandidateDisplayTests(unittest.TestCase):
    def setUp(self):
        self.display = CandidateDisplay()
        self.send(1)
        self.assertTrue(self.send(2)['visible'])

    def send(self, frame, state='clear', confirmed=True, session='a', age=0):
        at = frame*10_000_000
        return self.display.update(session=session,frame=frame,observed_ns=at,now_ns=at+age,
                                   raw_state=state,confirmed_clear=confirmed,span=[290,450,360,450])

    def test_first_possible_block_withdraws_before_confirmation(self):
        result=self.send(3,'block',False)
        self.assertFalse(result['visible'])
        self.assertEqual(result['withdrawn_ref'],'a:2')
        self.assertFalse(self.send(4,'clear',False)['visible'])
        self.assertTrue(self.send(5)['visible'])

    def test_stale_clear_cannot_restore(self):
        self.send(3,'unknown')
        self.assertFalse(self.send(4,age=500_000_000)['visible'])
        self.assertFalse(self.send(4)['visible'])
        self.assertTrue(self.send(5)['visible'])

    def test_session_change_clears(self):
        self.assertFalse(self.send(3,session='b')['visible'])
        self.assertTrue(self.send(4,session='b')['visible'])

    def test_exact_deadline_removes_without_new_frame(self):
        result=self.display.expire(20_000_000+500_000_000)
        self.assertFalse(result['visible'])
        self.assertEqual(result['withdrawn_ref'],'a:2')


if __name__=='__main__':
    unittest.main()
