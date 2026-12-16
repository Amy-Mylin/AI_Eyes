"""盘点试标覆盖和新素材接收状态；只读取本地文件，不采集或启动训练。"""

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path

from PIL import Image

from annotation_pilot_v1 import ROOT, DATA, RESULTS, review_is_current, write_json

INCOMING = ROOT / "data/xiamen_capture_incoming"
OUTPUT = ROOT / "results/training_readiness_v1"
IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEOS = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    checks = json.loads((RESULTS / "checks.json").read_text(encoding="utf-8"))
    schema = json.loads((DATA / "label_schema_draft.json").read_text(encoding="utf-8"))
    old_inputs = json.loads((ROOT / "results/xiamen_ns_v1/inputs.json").read_text(encoding="utf-8"))["items"]
    old_hashes = {item["original_sha256"] for item in old_inputs}
    reviewed = []
    for item in checks["samples"]:
        annotation = json.loads((DATA / "annotations" / f"{item['id']}.json").read_text(encoding="utf-8"))
        if review_is_current(annotation):
            reviewed.append(item)
    coverage = []
    for category in schema["classes"]:
        ident = str(category["id"])
        samples = [item["id"] for item in reviewed if item["pixels_per_class"].get(ident, 0) > 0]
        coverage.append({"id": category["id"], "name": category["name"],
                         "image_count": len(samples), "sample_ids": samples,
                         "pixels": sum(item["pixels_per_class"].get(ident, 0) for item in reviewed)})
    media = []
    # 已整理的原件从清单读取，不递归把派生候选帧或设备截图重复计成新素材。
    incoming_paths = [p for p in INCOMING.rglob("*") if p.is_file() and p.suffix.lower() in IMAGES | VIDEOS] if INCOMING.exists() else []
    capture_registry = ROOT / "data/xiamen_capture_v1/manifest.json"
    organized_items = json.loads(capture_registry.read_text(encoding="utf-8"))["items"] if capture_registry.exists() else []
    organized = {(ROOT / item["current_path"]).resolve(): item for item in organized_items}
    phone_registry = ROOT / "data/xiamen_capture_v1/phone_source_registry.json"
    families = json.loads(phone_registry.read_text(encoding="utf-8"))["recording_families"] if phone_registry.exists() else []
    family_by_path = {}
    for family in families:
        for key in ("preferred_path", "wechat_path"):
            if family.get(key):
                family_by_path[(ROOT / family[key]).resolve()] = family
    paths = sorted(set(p.resolve() for p in incoming_paths) | set(organized))
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in IMAGES | VIDEOS:
            continue
        item = organized.get(path, {})
        family = family_by_path.get(path, {})
        record = {"file": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                  "sha256": sha256(path), "batch_folder_hint": str(path.parent.relative_to(ROOT / "data")),
                  "capture_metadata_verified": False, "dataset_split": item.get("split", family.get("split", "unassigned")),
                  "role": item.get("role", "phone_original" if family else "unreviewed"),
                  "leakage_group": item.get("leakage_group", family.get("leakage_group")),
                  "source_family_id": family.get("source_family_id"),
                  "preferred_video_version": bool(family) and path == (ROOT / family["preferred_path"]).resolve(),
                  "metadata_note": "有用户确认的字段见现场manifest；确切日期、逐视频高度和标定仍未齐"}
        record["duplicates_seen_pilot_source"] = record["sha256"] in old_hashes
        # 视频只读首帧验证文件可解码；完整解码、时序与场次归属留到素材接收审核。
        try:
            if path.suffix.lower() in IMAGES:
                with Image.open(path) as source:
                    record["wh"] = list(source.size)
                    source.load()
                record["kind"] = "image"
                record["decode_status"] = "image_decoded"
            else:
                import cv2
                capture = cv2.VideoCapture(str(path))
                try:
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError("首帧无法解码")
                    record["kind"] = "video"
                    record["wh"] = [int(frame.shape[1]), int(frame.shape[0])]
                    record["reported_fps"] = capture.get(cv2.CAP_PROP_FPS)
                    record["reported_frames"] = capture.get(cv2.CAP_PROP_FRAME_COUNT)
                    record["decode_status"] = "first_frame_only"
                finally:
                    capture.release()
        except Exception as error:
            record["decode_status"] = "failed"
            record["error"] = f"{type(error).__name__}: {error}"
        media.append(record)
    model_manifest = json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8"))
    base = next(m for m in model_manifest["models"] if m["file"] == "models/yolo26n-sem.pt")
    weight = ROOT / base["file"]
    weight_check = {
        "file": base["file"], "exists": weight.exists(), "source": base["source"],
        "recorded_license": base["license"], "recorded_implementation": base["implementation"],
        "sha256_matches_record": weight.exists() and sha256(weight) == base["sha256"],
        "current_classes": base["classes"], "planned_classes": len(schema["classes"]),
        "scope": "仅确认既有文件和出处记录，未重新判定许可适用于最终发布/产品，未创建10类训练模型",
    }
    duplicate_counts = Counter(m["sha256"] for m in media)
    duplicate_groups = [[m["file"] for m in media if m["sha256"] == digest]
                        for digest, count in duplicate_counts.items() if count > 1]
    if not media:
        data_status = "awaiting_real_capture"
    elif families and all(f.get("leakage_group") and f.get("split") == "train_development_candidate" for f in families):
        data_status = "ready_for_pilot_annotation_missing_independent_eval"
    else:
        data_status = "requires_capture_and_group_review"
    result = {
        "recorded_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "status": data_status, "inventory_only": True, "training_authorized_by_this_inventory": False,
        "pilot_reviewed_images": len(reviewed), "pilot_class_coverage": coverage,
        "pilot_split": "development_only", "seen_sources_excluded_from_new_independent_test": len(old_inputs),
        "seen_source_sha256": sorted(old_hashes), "incoming_media_count": len(media),
        "media_count_scope": "兼容旧字段名：计数含已登记搬移原件，不含派生帧与额外设备截图",
        "unorganized_incoming_media_count": len(incoming_paths), "organized_original_count": len(organized),
        "video_file_versions": sum(x.get("kind") == "video" for x in media),
        "registered_video_recording_families": len(families),
        "same_recording_version_families": [f["source_family_id"] for f in families if f.get("wechat_path")],
        "incoming_media": media, "incoming_exact_duplicate_groups": duplicate_groups,
        "deduplication_limit": "文件SHA256只查完全相同文件，不能识别重编码、裁剪和相邻帧；划分前仍需场地/房间/批次审核",
        "base_weight": weight_check,
        "pending_stages": ["现场素材及采集信息核验", "先按场地、房间、完整批次划分训练/验证/独立测试，再抽帧",
                           "约200～300张代表性标注及人工复核，按实际覆盖调整数量", "数据/标签/权重许可与配置核查",
                           "1～3轮训练链路检查后才做n版训练小试"],
        "formal_training_dataset_and_config": "尚未生成，不提供虚构可执行开训命令",
        "training_started": False,
    }
    write_json(OUTPUT / "inventory.json", result)
    rows = "\n".join(f"| {c['id']} | {c['name']} | {c['image_count']} / {len(reviewed)} | {', '.join(c['sample_ids'])} |" for c in coverage)
    input_validation_note = ("本轮实际现场输入为0，因此新视频首帧解码与重复检查分支尚未用真实现场素材验证。"
                             if not media else "本轮收到的媒体已按inventory.json记录解码状态；视频只检查首帧，不代表全片或时间同步通过。")
    text = f"""# 训练前数据盘点

记录时间：{result['recorded_at']}。有效用户单人复核试标数：{len(reviewed)}；现场数据准备状态：{data_status}；未开始训练。

## 本轮实际检查

- 有效批准标签：{len(reviewed)}张；类别ID保持pilot-v0.2，ignore和粗略边界限制保留。
- 已登记现场源媒体：{len(media)}个，其中接收目录未整理{len(incoming_paths)}个、已整理原件{len(organized)}个；说明模板、派生帧与额外设备截图不重复计数。用途和质量见[本批接收报告](../capture_intake_v1/素材接收与使用建议.md)。
- 手机原片与微信副本按同源组关联，当前{sum(x.get('kind') == 'video' for x in media)}个视频文件版本对应已登记{len(families)}段录制；不是同样数量的独立场地。最新关系见[原片对应与新场景报告](../phone_sources_v1/原片对应与补拍整理.md)。
- 现有已看过的{len(old_inputs)}张图片排除出新的独立测试集。SHA256只查完全重复，不能代替场次隔离或近似帧检查。
- 既有n预训练权重存在：{weight_check['exists']}；SHA256与模型清单一致：{weight_check['sha256_matches_record']}。
- 来源、版本与许可有本地登记：{base['implementation']}、{base['license']}。这是记录完整性检查，不是新的许可适用性结论。模型仍为19类，尚未生成或训练项目10类网络。

## 试标类别覆盖

表内是“至少有一个有效标注像素的图片数”，不是独立场次数、目标实例数或准确率。像素较少、轮廓粗略、忽略比例高的图，不能因被计数就当成足够训练样本。

| ID | 类别 | 含该类图片数 | 图号 |
| --- | --- | ---: | --- |
{rows}

上表仅统计已获人工复核的10张公开试标，未把新收到的视频/照片或无标签候选帧计入语义标注覆盖。新素材的场景覆盖、缺口和分组见本批接收报告。X14忽略区域约56.87%，只用于已确认重点区域的规则/回归检查，不算完整精标训练图。

## 下一步及开训前条件

1. 按[采集清单](../../docs/现场素材采集清单.md)先补少量完整视频，每项1～2段、每段约20～40秒；不要求立即提供200～300张照片。
2. 文件放入[现场接收目录](../../data/xiamen_capture_incoming/)，按场地/房间/日期/完整批次分别放，附采集说明。
3. 收到后先核来源和批次，确定训练、验证、独立测试分组，再选取不重复的代表帧、标注和复核。
4. 正式训练数据配置尚未生成。数据、标注、许可和配置检查通过后再做1～3轮链路检查，不能直接把10张试标当作完整训练集开训。

## 可复现方式与未测边界

在工程目录运行：`.\\.venv\\Scripts\\python.exe app\\inventory_training_data_v1.py`。

脚本只盘点本地媒体、既有标签与模型登记，不开启相机/麦克风、不抽帧划分、不启动训练。{input_validation_note}机器可读结果见[inventory.json](inventory.json)。

部署最新证据见[CM5实测报告](../cm5_pipeline_v1/CM5实测报告.md)；本次素材盘点不新增运行器或整机性能结论。
"""
    (OUTPUT / "训练前数据盘点.md").write_text(text, encoding="utf-8")
    print(json.dumps({"status": data_status, "reviewed_images": len(reviewed),
                      "incoming_media": len(media), "weight_hash_matches": weight_check["sha256_matches_record"],
                      "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
