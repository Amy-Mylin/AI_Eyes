"""检查旧名称串物、重复告知和失效恢复等实际回归风险。"""
import unittest
import tempfile
from pathlib import Path
from replay import consume_audio
from policy import NoticePolicy


def fact(stamp=10, status='blocked'):
    return dict(session='s',sourceEpoch=1,sourceRef=f's:{stamp}',observedNs=stamp,
                deadlineNs=stamp+100,status=status)


class PolicyTests(unittest.TestCase):
    def test_name_and_duplicate(self):
        p=NoticePolicy()
        name=dict(object_id='chair1',sourceRef='s:10',associated=True,reliable=True,
                  deadlineNs=100,label='chair')
        self.assertEqual(p.update(fact(),object_id='chair1',now_ns=10,name=name)['text'],'前方有椅子。')
        p.delivered('chair1')
        self.assertIsNone(p.update(fact(11),object_id='chair1',now_ns=11)['text'])

    def test_replacement_rejects_old_name(self):
        p=NoticePolicy()
        old=dict(object_id='chair1',sourceRef='s:10',associated=True,reliable=True,
                 deadlineNs=100,label='chair')
        self.assertEqual(p.update(fact(11),object_id='box2',now_ns=11,name=old)['text'],'前方有障碍物。')

    def test_late_name_is_silent(self):
        p=NoticePolicy()
        p.update(fact(),object_id='x',now_ns=10)
        p.delivered('x')
        name=dict(object_id='x',sourceRef='s:11',associated=True,reliable=True,
                  deadlineNs=100,label='chair')
        self.assertIsNone(p.update(fact(11),object_id='x',now_ns=11,name=name)['text'])

    def test_clear_and_stale(self):
        p=NoticePolicy()
        self.assertIsNone(p.update(fact(status='clear'),object_id=None,now_ns=10)['text'])
        self.assertEqual(p.update(fact(11),object_id='x',now_ns=200)['text'],'当前看不清前方。')

    def test_failed_delivery_can_retry(self):
        p=NoticePolicy()
        self.assertIsNotNone(p.update(fact(),object_id='x',now_ns=10)['text'])
        self.assertIsNotNone(p.update(fact(11),object_id='x',now_ns=11)['text'])

    def test_unassociated_label(self):
        p=NoticePolicy()
        name=dict(object_id='x',sourceRef='s:10',associated=False,reliable=True,
                  deadlineNs=100,label='chair')
        self.assertEqual(p.update(fact(),object_id='x',now_ns=10,name=name)['text'],'前方有障碍物。')

    def test_unknown_notice_once(self):
        p=NoticePolicy()
        self.assertEqual(p.update(fact(status='unknown'),object_id=None,now_ns=10)['text'],'当前看不清前方。')
        p.delivered('unknown')
        self.assertIsNone(p.update(fact(11,status='unknown'),object_id=None,now_ns=11)['text'])

    def test_missing_audio_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                consume_audio('前方有障碍物。',Path(folder),Path(folder),'test')

    def test_old_session_cannot_return(self):
        p=NoticePolicy()
        p.update(fact(),object_id='x',now_ns=10)
        other=fact(11)
        other['sourceEpoch']=2
        p.update(other,object_id='y',now_ns=11)
        self.assertIsNone(p.update(fact(12),object_id='x',now_ns=12)['text'])


if __name__=='__main__':
    unittest.main()
