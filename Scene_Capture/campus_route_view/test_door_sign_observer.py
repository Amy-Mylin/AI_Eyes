import unittest
from unittest.mock import patch

import numpy as np

from door_sign_observer import DoorSignObserver, classify_rows, feedback


BOX = [[1, 1], [18, 1], [18, 9], [1, 9]]


class DoorSignTests(unittest.TestCase):
    def test_spoken_feedback_distinguishes_target_other_and_lost_evidence(self):
        same = {"status": "read", "room_code": "C102"}
        other = {"status": "read", "room_code": "C103"}
        self.assertEqual(feedback(same, "C102"), "读到 C102。还没确认你在门口。")
        self.assertEqual(feedback(other, "C102"), "读到 C103。你要找的是 C102。")
        for stale in ({"status": "unknown", "room_code": "C102"}, {"status": "read", "room_code": "C1O2"}):
            self.assertEqual(feedback(stale, "C102"), "门牌没读清，当前位置还没确认。")
        with self.assertRaises(ValueError):
            feedback(same, "102")

    def test_conflict_cannot_select_the_highest_scoring_room(self):
        observation = classify_rows([(BOX, "C102", 0.999), (BOX, "C202", 0.98)])
        self.assertEqual(observation["reason"], "multiple_room_codes")
        self.assertIsNone(observation["room_code"])

    def test_low_scores_or_substituted_letters_cannot_create_a_room(self):
        for text, score in (("C1O2", 0.999), ("G107", 0.999), ("去C102", 0.999),
                            ("C102", 0.96), ("C102", float("nan"))):
            with self.subTest(text=text, score=score):
                self.assertEqual(classify_rows([(BOX, text, score)])["status"], "unknown")
        self.assertEqual(classify_rows([(BOX, "Ｃ１０２", 0.99)])["room_code"], "C102")

    @patch("door_sign_observer.RapidOCR")
    def test_current_frame_controls_the_result_after_a_success(self, factory):
        factory.return_value.side_effect = [([(BOX, "C102", 0.99)], None),
                                            (None, None), RuntimeError("backend unavailable")]
        reader = DoorSignObserver()
        frame = np.zeros((50, 50, 3), dtype=np.uint8)
        self.assertEqual(reader.observe(frame)["room_code"], "C102")
        self.assertEqual(reader.observe(frame)["reason"], "no_room_code")
        self.assertEqual(reader.observe(frame)["reason"], "ocr_error")
        self.assertEqual(reader.observe(None)["reason"], "invalid_frame")


if __name__ == "__main__":
    unittest.main()
