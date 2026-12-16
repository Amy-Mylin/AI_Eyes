"""记录用户确认的C栋/C201补拍信息，按同一空间组选择少量新候选。"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from review_capture_intake_v1 import ROOT, DATA, digest, panel, sheet, write

OUT = ROOT / "results/phone_sources_v1"
SCENES = {
    "V007": ("C栋暗走廊", ["low_light", "corridor", "floor", "railing"], [0.2, 8.8, 17.4]),
    "V008": ("C栋较长暗走廊与回看", ["low_light", "corridor", "turning", "dark_occlusion"], [0.2, 23.4, 46.5]),
    "V009": ("C201教室内部弱光", ["low_light", "classroom", "desk_chair_shapes", "low_visibility"], [0.2, 6.4, 12.6]),
    "V010": ("C栋开灯走廊与明暗过渡", ["artificial_light", "corridor", "light_transition"], [0.2, 9.2, 18.1]),
}


def main():
    path = DATA / "phone_source_registry.json"
    registry = json.loads(path.read_text(encoding="utf-8"))
    metadata = {"user_confirmed_same_C_building": True, "new_classroom_id": "C201",
                "original_capture_time_approx_user": "同日约16:30", "supplement_capture_time_approx_user": "同日约17:30",
                "device_filename_times": "前批17:00～17:10，新批17:48～17:51",
                "time_discrepancy": "用户近似口述与手机文件名/元数据不完全相符，均保留，未做时钟校准",
                "same_supplement_round_confirmed": True,
                "split_decision": "同C栋同日走廊与相连C201整组作训练/开发候选，独立验证/测试仍未建立"}
    for item in registry["recording_families"]:
        item.update(leakage_group="campus_C_same_day_01", split="train_development_candidate")
        if item["id"] in SCENES:
            description, tags, _ = SCENES[item["id"]]
            item.update(description=description, scene_attributes=tags,
                        room_id="C201" if item["id"] == "V009" else "C栋走廊（具体楼层未逐段确认）",
                        capture_round="supplement_same_day_approx1730", grouping_status="user_confirmed_C_building_same_round")
        else:
            item["capture_round"] = "original_same_day_approx1630"
    registry.update(user_reported_supplement_metadata=metadata, spatial_group_count_for_current_data=1,
                    validation_groups=[], independent_test_groups=[])
    write(path, registry)
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    previous_path = ROOT / manifest["candidate_frames_manifest"]
    original = json.loads(previous_path.read_text(encoding="utf-8"))
    if original.get("source_version") != "phone_original":
        raise ValueError("必须先完成原片候选升级")
    for row in original["items"]:
        if "decoded_frame_index_zero_based" in row:
            row["opencv_reported_frame_index_zero_based"] = row.pop("decoded_frame_index_zero_based")
        row["frame_index_note"] = "随机定位后OpenCV报告的位置；原片为变帧率，未将它核验为逐帧顺序号"
    write(previous_path, original)
    destination = DATA / "annotation_candidates/campus_C_evening_originals_v1"
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "frames_manifest.json").exists():
        raise FileExistsError("已有晚间候选，不覆盖")
    write(destination / "selection_plan.json", {"group": "campus_C_same_day_01", "split_assigned_before_extraction": "train_development_candidate",
          "requested_times": {k:v[2] for k,v in SCENES.items()}, "new_frames": 12,
          "note": "整栋同日采集不因变暗、开灯或走入C201就改分独立测试"})
    rows, cards = [], []
    by_id = {x["id"]: x for x in registry["recording_families"]}
    for ident, (description, tags, times) in SCENES.items():
        source = ROOT / by_id[ident]["preferred_path"]
        if digest(source) != by_id[ident]["preferred_sha256"]:
            raise ValueError("原片摘要变更")
        capture = cv2.VideoCapture(str(source))
        try:
            for t in times:
                capture.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                ok, image = capture.read()
                if not ok or list(image.shape[:2]) != [1920,1080]:
                    raise ValueError("旋转后的原片尺寸不正确")
                pts = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                index = int(round(capture.get(cv2.CAP_PROP_POS_FRAMES))) - 1
                frame_id = f"C01O_{ident}_cvf{index:06}"
                frame_path = destination / f"{frame_id}.png"
                cv2.imencode(".png", image)[1].tofile(str(frame_path))
                if not np.array_equal(image, cv2.imdecode(np.fromfile(frame_path,np.uint8),cv2.IMREAD_COLOR)):
                    raise ValueError("PNG像素不一致")
                gray = cv2.cvtColor(cv2.resize(image,(180,320)),cv2.COLOR_BGR2GRAY)
                rows.append({"id":frame_id,"source_id":ident,"source_family_id":by_id[ident]["source_family_id"],
                    "source_path":by_id[ident]["preferred_path"],"source_sha256":by_id[ident]["preferred_sha256"],
                    "requested_time_s":t,"decoded_timestamp_s":pts,"opencv_reported_frame_index_zero_based":index,
                    "frame_index_note":"变帧率原片随机定位报告位置，未核验为逐帧顺序号",
                    "path":frame_path.relative_to(ROOT).as_posix(),"sha256":digest(frame_path),"wh":[1080,1920],
                    "png_pixel_roundtrip_pass":True,"leakage_group":"campus_C_same_day_01","split":"train_development_candidate",
                    "scene_attributes":tags,"room_id":by_id[ident]["room_id"],"mean_luma_8bit":float(gray.mean()),
                    "review_priority":"low_light_visibility_and_ignore_review" if "low_light" in tags else "semantic_annotation_review",
                    "label_status":"unlabeled","training_allowed":False,
                    "annotation_limit":"暗处只标真实可见表面，不凭同场景记忆补出黑暗中的物体；255为标签忽略，不是模型已支持未知检测"})
                cards.append(panel(Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)),f"{ident} · {pts:.2f}s",description,(330,280)))
        finally:
            capture.release()
    write(destination / "frames_manifest.json", {"items":rows,"candidate_frames":len(rows),"human_semantic_labels":0,"source_version":"phone_original"})
    all_rows = original["items"] + rows
    combined = DATA / "annotation_candidates/phone_originals_v1_manifest.json"
    write(combined,{"items":all_rows,"candidate_frames":len(all_rows),"source_version":"phone_original",
        "constituent_manifests":[previous_path.relative_to(ROOT).as_posix(),(destination/'frames_manifest.json').relative_to(ROOT).as_posix()],
        "spatial_group_count":1,"validation_groups":[],"independent_test_groups":[],"human_semantic_labels":0,"training_started":False})
    sheet(cards,4,OUT/'new_candidates_contact.jpg')
    manifest.update(candidate_frames_manifest=combined.relative_to(ROOT).as_posix(),annotation_candidate_count=len(all_rows),
                    supplement_metadata=metadata,independent_test_selected=False,candidate_source_version="phone_original")
    write(manifest_path,manifest)
    review_path=OUT/'source_review.json';review=json.loads(review_path.read_text(encoding='utf-8'))
    for item in review['new_items']:
        item.update(group_status='user_confirmed_C_building_same_round',split='train_development_candidate',
                    leakage_group='campus_C_same_day_01',description=by_id[item['id']]['description'])
    write(review_path,review)
    print(json.dumps({'phone_original_candidates':len(all_rows),'new_candidates':len(rows),'spatial_groups':1,'labels':0,'training_started':False},ensure_ascii=False))


if __name__ == '__main__':
    main()
