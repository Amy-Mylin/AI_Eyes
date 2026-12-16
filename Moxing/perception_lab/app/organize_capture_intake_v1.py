"""按用户授权整理首批现场素材；逐文件核对摘要，不删除、不转码。"""

import csv
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image

from review_capture_intake_v1 import ROOT, DATA, OUT, digest, write

VIDEO_NAMES = {
    "V001": ("corridor_stairs", "走廊、楼梯及转角", ["clear_corridor", "stairs", "railing", "light_transition"]),
    "V002": ("chair_wall_side", "靠墙一侧放椅子，接近与回看", ["chair_obstacle", "thin_legs", "wall_side"]),
    "V003": ("chair_railing_side", "靠栏杆一侧放椅子，接近与回看", ["chair_obstacle", "thin_legs", "railing_side"]),
    "V004": ("clear_corridor", "无额外椅子的通道、缓慢前进", ["clear_corridor", "floor", "railing"]),
    "V005": ("corridor_turning", "走廊转头、回看及多椅近景", ["turning", "motion_blur", "railing", "chairs"]),
    "V006": ("multiple_chairs", "多把椅子占据通道、接近及近景", ["chairs", "thin_legs", "close_view", "motion_blur"]),
}
PHOTO_PLAN = {
    "P001": ("other/camera_ui/P001_camera_interface.jpg", "相机界面截图；不是原始场景照片", "other_reference", "campus_C_same_day_01"),
    "P002": ("raw/photos_support/P002_campus_railing.jpg", "栏杆、孔洞与后方建筑/植被", "annotation_support", "campus_C_same_day_01"),
    "P003": ("raw/photos_support/P003_floor_mark_close.jpg", "地面图案近景；可作为平地印刷图案负例", "annotation_support", "mall_signs_possible_same_session"),
    "P004": ("other/similar_views/P004_floor_mark_similar.jpg", "与同组地贴照片视角相近，暂不优先标注", "other_similar_view", "mall_signs_possible_same_session"),
    "P005": ("raw/photos_support/P005_reflective_floor_context.jpg", "反光地面及周围场景，含可见人体下部", "annotation_support", "mall_signs_possible_same_session"),
    "P006": ("other/similar_views/P006_floor_mark_similar.jpg", "同组地贴的相近视角", "other_similar_view", "mall_signs_possible_same_session"),
    "P007": ("other/similar_views/P007_floor_mark_similar.jpg", "同组地贴的相近视角", "other_similar_view", "mall_signs_possible_same_session"),
    "P008": ("raw/photos_support/P008_floor_entrance_reflection.jpg", "反光铺装、地贴与店前边界", "annotation_support", "mall_signs_possible_same_session"),
    "P009": ("other/similar_views/P009_floor_mark_similar.jpg", "与P008相近的地面视角", "other_similar_view", "mall_signs_possible_same_session"),
    "P010": ("other/signs/P010_mall_overhead_sign_context.jpg", "吊牌及商场上部场景，留作后续标志任务", "other_future_sign_task", "mall_signs_possible_same_session"),
    "P011": ("other/signs/P011_mall_overhead_sign.jpg", "吊牌，当前不开发OCR或通用问答", "other_future_sign_task", "mall_signs_possible_same_session"),
    "P012": ("other/signs/P012_mall_overhead_sign_close.jpg", "吊牌近景", "other_future_sign_task", "mall_signs_possible_same_session"),
    "P013": ("other/signs/P013_mall_overhead_sign_similar.jpg", "吊牌相近视角", "other_future_sign_task", "mall_signs_possible_same_session"),
}


def main():
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = json.loads((OUT / "technical_audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "complete":
        raise RuntimeError("技术检查尚未完成，不移动源文件")
    user_metadata = {
        "video_site": "校园教学楼C栋", "video_same_capture_day": True,
        "capture_date": None, "exact_capture_date_note": "用户确认同一天，未提供确切日期",
        "device_reported": "Redmi Note 12T Pro", "height_choices_cm_reported": [155, 170],
        "height_unit_confirmed_by_user": True, "per_video_height_cm": None,
        "transfer_reported": "用户确认经微信发送时未选原图/原文件，认为有压缩",
        "compression_loss_verified": False,
        "mall_photo_location_reported": "大部分厕所标志照片拍摄于万达广场，未逐张指定",
        "depth_and_imu": "本次文件未提供可用深度/IMU及标定；不据图像估造距离",
        "authority": "本聊天用户明确补充；设备截图与文字相符，非文件EXIF读取",
    }
    moves = []
    for item in manifest["items"]:
        ident = item["id"]
        if item["kind"] == "video":
            stem, description, tags = VIDEO_NAMES[ident]
            relative = f"raw/videos/{ident}_{stem}.mp4"
            role, group = "annotation_candidate_source", "campus_C_same_day_01"
            item.update(content_description=description, scene_attributes=tags,
                        capture_location_verified=True, capture_device_verified=True,
                        capture_location_verification_method="user_report",
                        capture_device_verification_method="user_report_and_device_screenshot_not_EXIF",
                        device_reported="Redmi Note 12T Pro", height_choices_cm_reported=[155,170],
                        per_video_height_cm=None, capture_session_id=group)
        else:
            relative, description, role, group = PHOTO_PLAN[ident]
            item.update(content_description=description)
        source = (ROOT / item["current_path"]).resolve()
        destination = (DATA / relative).resolve()
        if not source.is_relative_to((ROOT / "data").resolve()) or not destination.is_relative_to(DATA.resolve()):
            raise ValueError("源或目标不在授权数据目录")
        if digest(source) != item["sha256"]:
            raise ValueError(f"内容变化：{ident}")
        if destination.exists() and source != destination:
            raise FileExistsError(destination)
        moves.append((item, source, destination, role, group))
    rename_rows = []
    for item, source, destination, role, group in moves:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source != destination:
            source.rename(destination)
        if digest(destination) != item["sha256"]:
            raise ValueError(f"移动后摘要不一致：{item['id']}")
        item.update(current_path=destination.relative_to(ROOT).as_posix(), role=role,
                    leakage_group=group, grouping_status="confirmed_video_site_group" if item["kind"] == "video" else "conservative_visual_group",
                    split="train_development_candidate" if role.startswith("annotation") else "not_in_training",
                    relocation_sha256_verified=True, image_content_modified=False)
        rename_rows.append({"id": item["id"], "original_path": item["original_path"], "current_path": item["current_path"],
                            "bytes": item["bytes"], "sha256": item["sha256"], "role": role, "leakage_group": group})
        # 中途失败也能从清单恢复，已移动文件不依赖旧incoming路径。
        write(manifest_path, manifest)
    evidence_source = Path("D:/APP/xwechat_files/wxid_0n08pae6kucb22_1889/temp/RWTemp/2026-11/eb60ac6f47294f072c6471efc19f8427/61345ca83a28ceb1621c0a53f3e959b3.jpg")
    evidence_target = DATA / "other/device_info/Redmi_Note_12T_Pro_device_info.jpg"
    evidence_target.parent.mkdir(parents=True, exist_ok=True)
    if not evidence_target.exists():
        shutil.copy2(evidence_source, evidence_target)
    if digest(evidence_target) != digest(evidence_source):
        raise ValueError("设备证据副本摘要不一致")
    with Image.open(evidence_target) as image:
        image.load()
    manifest.update(user_reported_metadata=user_metadata, items=manifest["items"],
                    auxiliary_evidence=[{"id":"E001","path":evidence_target.relative_to(ROOT).as_posix(),
                                         "sha256":digest(evidence_target),"purpose":"用户提供手机信息截图，仅设备来源佐证，不训练"}],
                    organization_status="organized_without_transcoding", independent_test_selected=False)
    write(manifest_path, manifest)
    write(DATA / "capture_metadata.json", user_metadata)
    write(OUT / "rename_map.json", rename_rows)
    with (OUT / "rename_map.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rename_rows[0]))
        writer.writeheader()
        writer.writerows(rename_rows)
    write(OUT / "organization_check.json", {"source_assets":len(rename_rows),"all_hashes_match":True,
          "moved_without_transcoding":True,"deleted_assets":0,"device_screenshot_copied_not_moved":True,
          "main_videos":6,"support_photos":4,"other_original_images":9,"extra_device_evidence":1})
    print(json.dumps({"organized_source_assets":len(rename_rows),"device_screenshot_copied":True,"source_bytes_unchanged":True},ensure_ascii=False))


if __name__ == "__main__":
    main()
