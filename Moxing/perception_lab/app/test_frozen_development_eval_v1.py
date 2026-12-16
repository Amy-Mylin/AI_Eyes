"""synthetic输入门槛与像素分母检查；不代表真人标签、新素材或模型质量验收。"""

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

import frozen_development_eval_v1 as ev


class DevelopmentBoundaryTests(unittest.TestCase):
    def setUp(self):
        ev.RESULTS.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="synthetic_", dir=ev.RESULTS)
        self.folder = Path(self.temp.name)
        self.path = lambda p: (self.folder / p).relative_to(ev.ROOT).as_posix()
        Image.fromarray(np.arange(72, dtype=np.uint8).reshape(4, 6, 3)).save(self.folder / "image.png")
        self.mask = np.array([[0, 0, 255, 255, 1, 1], [3, 3, 4, 4, 5, 5],
                              [0, 0, 255, 255, 1, 1], [3, 3, 4, 4, 5, 5]], dtype=np.uint8)
        Image.fromarray(self.mask).save(self.folder / "mask.png")
        (self.folder / "source.mp4").write_bytes(b"synthetic source bytes; not a real recording")
        self.group = {"id": "synthetic_group", "capture_batch": "synthetic_batch",
                      "site": "synthetic_site", "room": "synthetic_room", "complete_capture_group": "synthetic_whole",
                      "site_relation": "reported_new_site"}
        self.item = {"id": "SYNTHETIC001", "split": "new_development", "group": self.group["id"],
                     "image": self.path("image.png"), "mask": self.path("mask.png"),
                     "binding": {"image": ev.sha(self.folder / "image.png"), "mask": ev.sha(self.folder / "mask.png")},
                     "source": {"kind": "video", "identity": "synthetic_source", "path": self.path("source.mp4"),
                                "sha256": ev.sha(self.folder / "source.mp4"), "timestamp_seconds": 0.5,
                                "extraction": "synthetic fixture only; no real source binding claim"},
                     "approval": {"path": self.path("approval.json")}}
        self.approval = {"status": "approved", "reviewer": "synthetic_test_only",
                         "reviewed_at": "synthetic_test_time", "source": "synthetic_fixture_not_a_person",
                         "statement": "synthetic validation branch only", "source_and_group_reviewed": True,
                         "capture_group_not_in_known_sets": True, "records": []}
        self.manifest = {"version": "frozen-development-manifest-v1", "purpose": "new_development",
                         "groups": [self.group], "items": [self.item]}
        self.inventory = {k: set() for k in ("hashes", "pixels", "identities", "groups", "batches", "locations", "ids", "paths")}
        self.reapprove()

    def tearDown(self):
        self.temp.cleanup()

    def reapprove(self):
        self.approval["records"] = [{"id": self.item["id"], "approved_payload_sha256":
                                      ev.digest(ev.approval_payload(self.item, self.group))}]
        ev.save(self.folder / "approval.json", self.approval)
        self.item["approval"]["sha256"] = ev.sha(self.folder / "approval.json")

    def reject(self, message):
        with self.assertRaisesRegex(ev.InputRejected, message):
            ev.validate_manifest(self.manifest, self.inventory)

    def test_synthetic_valid_nontrigger(self):
        self.assertEqual(len(ev.validate_manifest(self.manifest, self.inventory)), 1)

    def test_no_new_items(self):
        self.manifest["items"] = []
        self.reject("待输入")

    def test_unapproved(self):
        self.approval["status"] = "pending"
        self.reapprove()
        self.reject("尚未获真人批准")

    def test_missing_review_source(self):
        self.approval["source"] = None
        self.reapprove()
        self.reject("批准.source")

    def test_image_hash_changed(self):
        Image.fromarray(np.zeros((4, 6, 3), np.uint8)).save(self.folder / "image.png")
        self.reject("image SHA256")

    def test_mask_rebound_without_new_approval(self):
        self.mask[0, 0] = 5
        Image.fromarray(self.mask).save(self.folder / "mask.png")
        self.item["binding"]["mask"] = ev.sha(self.folder / "mask.png")
        self.reject("批准未绑定")

    def test_approval_file_hash_changed(self):
        (self.folder / "approval.json").write_text("{}", encoding="utf-8")
        self.reject("批准记录 SHA256")

    def test_source_hash_changed(self):
        (self.folder / "source.mp4").write_bytes(b"changed synthetic bytes")
        self.reject("源图/视频 SHA256")

    def test_known_source_hash(self):
        self.inventory["hashes"].add(self.item["source"]["sha256"])
        self.reject("保护来源泄漏")

    def test_known_source_alias(self):
        self.inventory["identities"].add(ev.name(self.item["source"]["identity"]))
        self.reject("保护来源泄漏")

    def test_real_known_registry_includes_protected_identity_and_53_images(self):
        inventory = ev.known_inventory(ev.read(ev.FROZEN))
        self.assertEqual(inventory["known_unique_images"], 53)
        self.assertIn("n04v08", inventory["identities"])
        self.assertIn("courtyard_route_20261104", inventory["groups"])
        self.assertIn("user_confirmed_same_round_20261104", inventory["batches"])

    def test_known_full_group(self):
        self.inventory["groups"].add(self.group["complete_capture_group"])
        self.reject("完整拍摄组泄漏")

    def test_known_batch(self):
        self.inventory["batches"].add(self.group["capture_batch"])
        self.reject("批次泄漏")

    def test_known_room(self):
        self.inventory["locations"].add(self.group["room"])
        self.reject("房间记录冲突")

    def test_same_room_new_batch_allowed(self):
        self.inventory["locations"].add(self.group["room"])
        self.group["site_relation"] = "same_site_new_batch"
        self.reapprove()
        self.assertEqual(len(ev.validate_manifest(self.manifest, self.inventory)), 1)
        self.assertIn("不证明新场地独立", ev.SCOPE)

    def test_same_room_same_batch_still_rejected(self):
        self.group["site_relation"] = "same_site_new_batch"
        self.inventory["batches"].add(self.group["capture_batch"])
        self.reapprove()
        self.reject("批次泄漏")

    def test_missing_site_relation(self):
        self.group.pop("site_relation")
        self.reject("场地关系声明")

    def test_source_mutation_during_run(self):
        ev.save(self.folder / "manifest.json", self.manifest)
        signatures = {self.item["source"]["path"]: ev.file_signature(self.item["source"]["path"])}
        (self.folder / "source.mp4").write_bytes(b"synthetic changed during run")
        with self.assertRaisesRegex(ev.InputRejected, "运行中源图/视频文件改变"):
            ev.verify_running_inputs(self.folder / "manifest.json", ev.sha(self.folder / "manifest.json"), signatures, self.item)

    def test_unknown_site(self):
        self.group["site"] = "unknown"
        self.reject("明确的site")

    def test_seen_image(self):
        self.inventory["hashes"].add(self.item["binding"]["image"])
        self.reject("seen图像泄漏")

    def test_reencoded_seen_pixels(self):
        self.inventory["pixels"].add(ev.hashlib.sha256(np.asarray(Image.open(self.folder / "image.png")).tobytes()).hexdigest())
        self.reject("seen图像泄漏")

    def test_unknown_class(self):
        self.mask[0, 0] = 13
        Image.fromarray(self.mask).save(self.folder / "mask.png")
        self.item["binding"]["mask"] = ev.sha(self.folder / "mask.png")
        self.reapprove()
        self.reject("未知类")

    def test_all_ignore(self):
        Image.fromarray(np.full((4, 6), 255, np.uint8)).save(self.folder / "mask.png")
        self.item["binding"]["mask"] = ev.sha(self.folder / "mask.png")
        self.reapprove()
        self.reject("全ignore")

    def test_rgb_mask(self):
        Image.fromarray(np.zeros((4, 6, 3), np.uint8)).save(self.folder / "mask.png")
        self.item["binding"]["mask"] = ev.sha(self.folder / "mask.png")
        self.reapprove()
        self.reject("单通道")

    def test_wrong_mask_dimensions(self):
        Image.fromarray(np.zeros((3, 6), np.uint8)).save(self.folder / "mask.png")
        self.item["binding"]["mask"] = ev.sha(self.folder / "mask.png")
        self.reapprove()
        self.reject("同尺寸")

    def test_missing_video_pts(self):
        self.item["source"]["timestamp_seconds"] = None
        self.reapprove()
        self.reject("PTS")

    def test_group_change_invalidates_approval(self):
        self.group["room"] = "another_synthetic_room"
        self.reject("批准未绑定")

    def test_source_change_invalidates_approval(self):
        self.item["source"]["timestamp_seconds"] = 1.5
        self.reject("批准未绑定")

    def test_missing_group_binding(self):
        self.item["group"] = "absent_synthetic_group"
        self.reject("未绑定完整采集组")

    def test_full_capture_split_across_group_ids(self):
        self.manifest["groups"].append({**self.group, "id": "second_synthetic_group"})
        self.reject("拆为多个组")

    def test_no_ground_hazard_denominator(self):
        Image.fromarray(np.zeros(self.mask.shape, np.uint8)).save(self.folder / "mask.png")
        result = ev.score(self.item, np.zeros(self.mask.shape, np.uint8))["fine13"]
        for key in ("road_to_ground", "stairs_to_ground", "curb_to_ground"):
            self.assertEqual(result[key], {"numerator": 0, "denominator": 0, "fraction": None})

    def test_pixel_denominators_and_missing_class(self):
        predicted = np.zeros(self.mask.shape, np.uint8)
        row = ev.score(self.item, predicted)
        m = row["fine13"]
        self.assertEqual(m["valid_pixels"], 20)
        self.assertEqual(m["classes"][0]["TP"], 4)
        self.assertEqual(m["classes"][0]["FP"], 16)
        for key in ("stairs_to_ground", "curb_to_ground", "road_to_ground"):
            self.assertEqual(m[key], {"numerator": 4, "denominator": 4, "fraction": 1.0})
        self.assertIsNone(m["classes"][10]["recall"])
        self.assertEqual(row["risks"]["status"], "not_evaluated_no_approved_risk_ROI")

    def test_thin_roi_ignore_hole_overlap_and_dedup(self):
        region = {"id": "chair", "class_id": 10, "points": [[0, 0], [5, 0], [5, 3], [0, 3]], "holes": [[[0, 0], [1, 0], [1, 1], [0, 1]]]}
        risk = {"id": "leg1", "risk_type": "thin_support", "points": [[0, 0], [5, 0], [5, 3], [0, 3]],
                "region_ids": ["chair"], "expected_class_ids": [10]}
        annotation = {"coordinate_system": "pixel_xy_on_reference_png", "regions": [region],
                      "risk_attributes": [risk, {**risk, "id": "leg2"}]}
        gt = np.full((4, 6), 10, np.uint8)
        gt[3, 5] = 255
        stats = ev.structure_counts(annotation, gt, np.zeros_like(gt), self.item)
        self.assertEqual([r["GT"] for r in stats["rows"]], [19, 19])
        self.assertEqual(stats["summary"][0]["GT"], 19)
        self.assertEqual(stats["summary"][0]["fine_missed"], 19)
        self.assertEqual(stats["summary"][0]["as_walking_surface"], 19)
        empty = ev.structure_counts(annotation, np.zeros_like(gt), np.zeros_like(gt), self.item)
        self.assertEqual(empty["status"], "not_evaluated_no_valid_risk_GT")


if __name__ == "__main__":
    unittest.main()
