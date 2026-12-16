"""记录本轮来源事实，选少量多视角开发候选；不生成真值或运行模型。"""

import hashlib
import html
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageOps
from annotation_pilot_v1 import font

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/xiamen_capture_incoming/development_next/phone_originals_20261106"
OUT = ROOT / "results/development_capture_20261106"


def save(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert not OUT.exists(), "已有候选不覆盖"
    intake_path = ROOT / "results/capture_intake_20261106/intake.json"
    intake = json.loads(intake_path.read_text(encoding="utf-8"))
    assert len(intake["items"]) == 7 and all(v["full_decode_passed"] for v in intake["items"])
    OUT.mkdir()
    (OUT / "frames").mkdir()
    facts = {
        "recorded_date": "2026-11-06",
        "user_source": "request_user_input_async call_ba2a09312a504369aab19a7465fd0fa0 replies 0 and1",
        "user_statements": ["是的，同场地的，高度就是你给的那个高度区间", "没有，先用这7段"],
        "site_relation": "same_site_new_batch", "camera_height_cm": [155, 170],
        "height_scope": "用户报告约区间；非逐帧测量或相机标定",
        "capture_batch": "20261106_received_7_videos", "complete_capture_group": "courtyard_and_adjacent_stairs_20261106",
        "grouping_origin": "用户确认同场地；助手保守将7段作为一个完整接收组，禁止按相邻视频/帧拆训练与开发",
        "same_physical_chair_and_box_as_old": "not_explicitly_confirmed",
        "precise_site_code": "same_courtyard_user_report", "room": "courtyard_and_adjacent_stairs",
        "device": "Redmi Note 12T Pro", "use": "new_development_candidate_only",
        "other_new_classroom_or_pedestrian_videos": False,
        "human_label_review": "not_started", "training_allowed": False,
        "independent_site_claim": False, "independent_final_test": False,
    }
    save(DATA / "source_facts.json", facts)
    observations = {
        "N06V01": "庭院椅子纸箱由远到近，起始俯拍井盖，近处目标裁切；可选完整目标帧",
        "N06V02": "同处椅子纸箱另一观察过程，俯拍较多，与V01有内容重叠，少量补角度",
        "N06V03": "庭院路面、树干、草地和小路弯曲；不能把铺装花纹当落差",
        "N06V04": "庭院反向路径与椅子纸箱，远处目标较小；不同接近方向",
        "N06V05": "庭院至建筑入口，含入口少级台阶由远到近",
        "N06V06": "近处台阶/平台和自身鞋腿，镜头朝下；不当路人外观样本",
        "N06V07": "楼梯踏步与平台近景、自身鞋腿，俯拍较多；仅部分时刻适合完整梯段",
    }
    videos = []
    for video in intake["items"]:
        videos.append({**video, "assistant_observation": observations[video["id"]],
                       "capture_round": facts["capture_batch"], "complete_capture_group": facts["complete_capture_group"],
                       "site_relation": "same_site_new_batch", "role": "development_candidate_pending_labels",
                       "human_review": "not_started", "training_allowed": False})
    save(DATA / "scene_groups.json", {"facts": facts, "items": videos,
         "original_N04V08_to_13_assignment_unchanged": True,
         "test_boundary": "同场地新拍摄组，不宣称独立新场地；以后若调参，继续属于开发组"})
    # 整组用途已固定后才选帧；不是大量相邻帧抽样，也不是独立物体计数。
    selections = [(1, 14.0, "椅子纸箱较远完整视角"), (1, 20.0, "椅子纸箱较近视角"),
                  (2, 16.0, "椅子纸箱侧向轮廓"), (3, 18.0, "路面与树干自然地面"),
                  (3, 33.5, "弯道铺装与草地边界"), (4, 15.0, "反方向接近障碍"),
                  (5, 45.0, "入口台阶整体"), (5, 60.0, "入口台阶近处边缘"),
                  (6, 6.2, "台阶近景与自身遮挡"), (7, 5.2, "梯段观察候选"),
                  (7, 22.6, "梯段近景候选"), (7, 42.0, "梯段与平台交界候选")]
    selected, cards = [], []
    for i, (number, second, purpose) in enumerate(selections, 1):
        video = videos[number-1]
        cap = cv2.VideoCapture(str(ROOT / video["path"]))
        try:
            assert cap.isOpened()
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
            cap.set(cv2.CAP_PROP_POS_MSEC, second*1000)
            ok, frame = cap.read()
            assert ok
            pts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        finally:
            cap.release()
        ident = f"N06D{i:02d}"
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        native_wh = image.size
        image = ImageOps.contain(image, (1280, 720), Image.Resampling.LANCZOS)
        image_path = OUT / "frames" / f"{ident}.png"
        image.save(image_path)
        selected.append({"id": ident, "video_id": video["id"], "source_video": video["path"],
            "source_sha256": video["sha256"], "image": image_path.relative_to(ROOT).as_posix(),
            "image_sha256": sha(image_path), "requested_seconds": second, "decoded_pts_seconds": pts,
            "native_wh": list(native_wh), "reference_wh": list(image.size),
            "source_to_reference": [[image.width/native_wh[0],0,0],[0,image.height/native_wh[1],0],[0,0,1]],
            "purpose": purpose, "capture_batch": facts["capture_batch"],
            "complete_capture_group": facts["complete_capture_group"], "site_relation": "same_site_new_batch",
            "role": "development_candidate_pending_labels", "human_review": "not_started",
            "training_allowed": False, "is_human_ground_truth": False})
        cards.append(f'<section><h2>{ident} · {html.escape(purpose)}</h2><p>{video["id"]}，请求{second:.2f}s / 解码PTS {pts:.3f}s。'
            '候选帧，尚无标签；不需要把本页当标签验收。</p>'
            f'<img loading="lazy" src="frames/{ident}.png"></section>')
    save(OUT / "candidate_manifest.json", {"items": selected, "source_facts": str((DATA/"source_facts.json").relative_to(ROOT)),
        "group_assignment_before_extraction": True, "intake_sha256": sha(intake_path),
        "training_steps": 0, "model_forwards": 0, "new_ground_truth_count": 0})
    (OUT / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>11月6日开发素材候选</title>'
        '<style>body{font:17px/1.6 system-ui;max-width:1300px;margin:24px auto;background:#f3f5f8;color:#172033}section{background:white;padding:18px;margin:20px 0}img{max-width:100%}</style>'
        '<h1>11月6日：同场地新采集组，12张无标签候选</h1>'
        '<p>7段原片、约5分27秒，摘要与完整解码通过。整组先作开发候选，暂不训练。'
        '用户报告镜头155～170cm；同场地新批次不能称陌生场地独立验证。</p>'
        '<p>椅子纸箱、树干、铺装/草地边界、入口台阶及楼梯可用；室内/完整路人尚缺。'
        '装饰边、砖缝不直接标路沿；自身鞋腿不当作路人样本；不能从画面推断距离或通行。</p>'
        + ''.join(cards), encoding="utf-8")
    save(OUT / "checks.json", {"selected_frames": len(selected), "all_dimensions": [list(Image.open(ROOT/x["image"]).size) for x in selected],
        "all_source_keys_in_verified_intake": all(x["source_sha256"] in {v["sha256"] for v in videos} for x in selected),
        "model_forwards": 0, "training_steps": 0, "new_label_approvals": 0})
    print({"received_videos":7, "candidate_frames":len(selected), "new_labels":0, "models_run":0})


if __name__ == "__main__":
    main()
