"""主动问景与障碍状态无关，旧回答不能覆盖换视角或重新发起的问题。"""
import unittest
import numpy as np
from scene_question import SceneQuestion


class Model:
    def complete(self, prompt, **kwargs):
        return '["办公椅","走廊"]'


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.clock = [10.0]
        self.scene = SceneQuestion(Model(), '', lambda:self.clock[0])
        self.frame = dict(rgb=np.zeros((64,64,3),np.uint8), observed_ns=10_000_000_000)
        self.addCleanup(self.scene.executor.shutdown)

    def test_question_uses_new_rgb_without_depth_or_target(self):
        self.scene.ask()
        self.scene.update(dict(self.frame,observed_ns=9_900_000_000),'old')
        self.assertIsNone(self.scene.future)
        self.scene.update(self.frame,'asked-frame')
        self.scene.future.result(timeout=1)
        answer=self.scene.update(self.frame,'next')
        self.assertEqual(answer['source'],'asked-frame')
        self.assertEqual(answer['text'],'我看到办公椅、走廊。')

    def test_changed_view_labels_original_snapshot(self):
        self.scene.ask()
        self.scene.update(self.frame, 'old')
        self.scene.future.result(timeout=1)
        new = dict(self.frame, rgb=np.full_like(self.frame['rgb'], 255))
        out = self.scene.update(new, 'new')
        self.assertTrue(out['text'].startswith('刚才画面里有'))
        self.assertEqual(out['basis'],'snapshot')
        self.assertEqual(out['source'],'old')

    def test_changed_view_does_not_kill_pending_answer(self):
        """画面变了但答案还在算：不下结论，等答案回来再念。"""
        import time as _time

        class SlowModel(Model):
            def complete(self, prompt, **kwargs):
                _time.sleep(1.0)
                return '["椅子"]'

        scene = SceneQuestion(SlowModel(), '', lambda: self.clock[0])
        self.addCleanup(scene.executor.shutdown)
        scene.ask()
        scene.update(self.frame, 'old')
        new = dict(self.frame, rgb=np.full_like(self.frame['rgb'], 255))
        self.assertIsNone(scene.update(new, 'new'))
        scene.future.result(timeout=3)
        out = scene.update(new, 'new')
        self.assertIsNotNone(out)
        self.assertTrue(out['text'].startswith('刚才画面里有'))
        scene.cancel()

    def test_small_brightness_change_keeps_current_answer(self):
        self.scene.ask();self.scene.update(self.frame,'original')
        self.scene.future.result(timeout=1)
        slightly_changed=dict(self.frame,rgb=np.full_like(self.frame['rgb'],5))
        answer=self.scene.update(slightly_changed,'new')
        self.assertEqual(answer['basis'],'current_view')
        self.assertEqual(answer['text'],'我看到办公椅、走廊。')

    def test_slow_overview_identifies_its_source_even_with_a_similar_new_frame(self):
        self.scene.ask('前方有什么？')
        self.scene.update(self.frame, 'original')
        self.scene.future.result(timeout=1)
        self.clock[0] += 1.43
        recent = dict(self.frame, observed_ns=int(self.clock[0]*1e9))
        answer = self.scene.update(recent, 'recent')
        self.assertEqual(answer['basis'], 'snapshot')
        self.assertEqual(answer['source'], 'original')
        self.assertTrue(answer['text'].startswith('刚才画面里'))

    def test_small_central_object_removal_and_exposure_are_distinct(self):
        rgb = np.zeros((160, 200, 3), np.uint8)
        rgb[60:100, 75:125] = 180
        original = dict(self.frame, rgb=rgb)
        self.scene.ask()
        self.scene.update(original, 'original')
        self.scene.future.result(timeout=1)
        brighter = dict(original, rgb=rgb + 30)
        self.assertEqual(self.scene.update(brighter, 'exposure')['basis'], 'current_view')
        removed = dict(original, rgb=np.zeros_like(rgb))
        self.assertEqual(self.scene.update(removed, 'object-removed')['basis'], 'snapshot')

    def test_object_question_uses_crop_and_rechecks_depth_association(self):
        captured = []
        def complete(prompt, *, images, **options):
            captured.append((prompt, images[0].shape))
            return '["箱子"]'
        self.scene.client.complete = complete
        frame = dict(self.frame, focus_roi=(16, 10, 45, 42), obstacle_id='box')
        self.scene.ask('这是什么？')
        self.scene.update(frame, 'box')
        self.scene.future.result(timeout=1)
        self.assertEqual(captured[0][1], (32, 29, 3))
        self.assertIn('一个通用物体名称', captured[0][0])
        answer = self.scene.update(dict(frame, obstacle_id='chair'), 'swapped')
        self.assertEqual(answer['basis'], 'snapshot')
        self.assertIn('刚才画面', answer['text'])

    def test_lost_current_frame_preserves_snapshot_provenance(self):
        self.scene.ask();self.scene.update(self.frame,'original')
        self.scene.future.result(timeout=1)
        self.clock[0]+=1
        answer=self.scene.update(None,None)
        self.assertEqual(answer['basis'],'snapshot')
        self.assertEqual(answer['source_observed_ns'],10_000_000_000)
        self.assertEqual(answer['age_ms'],1000)

    def test_change_during_playback_yields_one_status_without_repeating_name(self):
        self.scene.ask();self.scene.update(self.frame,'original')
        self.scene.future.result(timeout=1)
        answer=self.scene.update(self.frame,'same')
        self.scene.begin_delivery(answer)
        changed=dict(self.frame,rgb=np.full_like(self.frame['rgb'],255))
        notice=self.scene.update(changed,'new')
        self.assertEqual(notice['basis'],'status')
        self.assertEqual(notice['text'],'画面已变化，请重新观察。')
        self.assertEqual(self.scene.update(changed,'newer')['key'],notice['key'])

    def test_cancelled_question_cannot_return_old_answer(self):
        self.scene.ask();self.scene.update(self.frame,'old')
        self.scene.future.result(timeout=1)
        self.scene.ask('现在有什么')
        self.scene.update(self.frame,'new')
        self.scene.future.result(timeout=1)
        self.assertEqual(self.scene.update(self.frame,'newest')['source'],'new')

    def test_missing_frame_and_cancel(self):
        self.scene.ask()
        self.clock[0]+=1
        self.assertEqual(self.scene.update(None,None)['text'],'当前看不清是什么。')
        self.scene.cancel()
        self.assertIsNone(self.scene.update(self.frame,'later'))
