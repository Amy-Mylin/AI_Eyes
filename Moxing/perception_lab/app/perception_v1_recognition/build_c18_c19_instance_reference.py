"""从两张已批准语义部件派生局部椅实例参考，原图和原标签只读。"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/perception_v1_recognition/C18_C19_instances"
CONTRACT = ROOT / "configs/eyeview_structure53_v1/contract.json"
GROUPS = {
    "C18": {"left_chair": 1, "middle_chair": 2, "right_chair": 3},
    "C19": {"left_rear": 1, "middle_rear": 2, "right_side": 3},
}
SOURCE_VIDEOS = {
    "C18": ("data/xiamen_capture_incoming/phone_originals_20261101/VID_20261101_170555.mp4",
            "d8198f84040edf393a49874be375664df3bd45cc856ad1ba7e7f45b99464d8c0"),
    "C19": ("data/xiamen_capture_incoming/phone_originals_20261101/VID_20261101_171015.mp4",
            "3ed15d2cf841ff7bf8f18c28b65acfe6126a22618d251962a82d18fc5d79339b"),
}
COLORS = {1: (245, 70, 95), 2: (70, 220, 115), 3: (65, 150, 250)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def region_mask(region, size):
    # 与旧annotation_pilot_v1.points/region_mask保持同一round及孔洞规则。
    width, height = size
    points = lambda pairs: [(round(x / 1000 * (width - 1)), round(y / 1000 * (height - 1))) for x, y in pairs]
    image = Image.new("L", size, 0)
    draw = ImageDraw.Draw(image)
    draw.polygon(points(region["points"]), fill=1)
    for hole in region.get("holes", []):
        draw.polygon(points(hole), fill=0)
    return np.asarray(image) != 0


def group_for(sid, name):
    matches = [instance_id for prefix, instance_id in GROUPS[sid].items() if name.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"未决椅部件归属：{sid}/{name}")
    return matches[0]


def derive(sid, item):
    video_path, video_sha = SOURCE_VIDEOS[sid]
    if sha(ROOT / video_path) != video_sha:
        raise RuntimeError(f"原片摘要不符：{sid}")
    paths = {key: ROOT / item[key] for key in ("image", "mask", "annotation", "approval")}
    hashes = {key: sha(path) for key, path in paths.items()}
    if hashes != {key: item["binding"][key] for key in paths}:
        raise RuntimeError(f"源绑定摘要不符：{sid}")
    image = np.asarray(Image.open(paths["image"]).convert("RGB"))
    semantic = np.asarray(Image.open(paths["mask"]))
    annotation = json.loads(paths["annotation"].read_text(encoding="utf-8"))
    assert image.shape[:2] == semantic.shape and semantic.dtype == np.uint8
    assert annotation["human_review"]["status"] == "approved"
    assert annotation["training_allowed"] is False
    size = (image.shape[1], image.shape[0])
    rebuilt = np.full(semantic.shape, 255, np.uint8)
    owner = np.full(semantic.shape, -1, np.int16)
    raw_group_masks = {i: np.zeros(semantic.shape, bool) for i in (1, 2, 3)}
    region_ids = {i: [] for i in (1, 2, 3)}
    for index, region in enumerate(annotation["regions"]):
        mask = region_mask(region, size)
        rebuilt[mask] = region["class_id"]
        owner[mask] = index
        if region["class_id"] == 10:
            assert region.get("review_status") == "approved_by_user"
            instance_id = group_for(sid, region["id"])
            raw_group_masks[instance_id] |= mask
            region_ids[instance_id].append(region["id"])
    if not np.array_equal(rebuilt, semantic):
        raise RuntimeError(f"原语义标注无法逐像素重绘：{sid}，禁止派生")
    instance = np.zeros(semantic.shape, np.uint16)
    instance[semantic == 255] = 65535
    unresolved = []
    for index, region in enumerate(annotation["regions"]):
        if region["class_id"] != 10:
            continue
        instance_id = group_for(sid, region["id"])
        instance[(owner == index) & (semantic == 10)] = instance_id
    unknown_chair = (semantic == 10) & (instance == 0)
    if unknown_chair.any():
        instance[unknown_chair] = 65535
        unresolved.append({"reason": "class10_owner_unmapped", "pixels": int(unknown_chair.sum())})
    overlap = {f"{a}_{b}": int((raw_group_masks[a] & raw_group_masks[b] & (semantic == 10)).sum())
               for a, b in ((1, 2), (1, 3), (2, 3))}
    cross_group = ((raw_group_masks[1] & raw_group_masks[2]) |
                   (raw_group_masks[1] & raw_group_masks[3]) |
                   (raw_group_masks[2] & raw_group_masks[3])) & (semantic == 10)
    if cross_group.any():
        yy, xx = np.where(cross_group)
        instance[cross_group] = 65535
        unresolved.append({"reason": "different_chair_polygons_overlap_no_independent_instance_review",
                           "pixels": int(cross_group.sum()),
                           "bbox_xyxy_inclusive": [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())]})
    assert np.all(instance[semantic == 255] == 65535)
    assert np.all(np.isin(instance[semantic == 10], [1, 2, 3, 65535]))
    sizes = {str(i): int((instance == i).sum()) for i in (1, 2, 3)}
    if any(value == 0 for value in sizes.values()):
        unresolved.append({"reason": "empty_instance_after_visible_order", "pixels_by_id": sizes})
    return paths, hashes, image, semantic, instance, region_ids, overlap, sizes, unresolved, cross_group


def build(sid, item, data):
    paths, hashes, image, semantic, instance, region_ids, overlap, sizes, unresolved, cross_group = data
    folder = OUT / sid
    folder.mkdir(parents=True)
    ids_path = folder / "instance_ids.uint16.png"
    Image.fromarray(instance).save(ids_path)
    restored = np.asarray(Image.open(ids_path))
    if not np.array_equal(restored, instance):
        raise RuntimeError("实例PNG回读不一致")
    if cross_group.any():
        Image.fromarray(cross_group.astype(np.uint8) * 255).save(folder / "unresolved_cross_group.png")
    overlay = image.copy()
    for number, color in COLORS.items():
        selected = instance == number
        overlay[selected] = (.55 * overlay[selected] + .45 * np.array(color)).astype(np.uint8)
        contours, _ = cv2.findContours(selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 2)
    Image.fromarray(overlay).save(folder / "overlay.png")
    # 四列：原图、语义可见椅、实例叠加、原忽略区。最后一列只显示255来源，不涂成背景。
    semantic_view = image.copy()
    semantic_view[semantic == 10] = (.4 * semantic_view[semantic == 10] + .6 * np.array([125, 65, 200])).astype(np.uint8)
    ignored = image.copy()
    ignored[semantic == 255] = (.25 * ignored[semantic == 255] + .75 * np.array([110, 110, 110])).astype(np.uint8)
    contact = np.concatenate([image, semantic_view, overlay, ignored], axis=1)
    Image.fromarray(contact).resize((2160, 960)).save(folder / "review.jpg", quality=93)
    meta = {"sample_id": sid, "status": "assistant_derived_from_user_approved_semantic_regions",
            "not_user_pixel_reviewed_as_instance_truth": True, "training_allowed": False,
            "source_video": SOURCE_VIDEOS[sid][0], "source_video_sha256": SOURCE_VIDEOS[sid][1],
            "source_paths": {key: str(path.relative_to(ROOT)).replace("\\", "/") for key, path in paths.items()},
            "source_sha256": hashes, "instance_mask": str(ids_path.relative_to(ROOT)).replace("\\", "/"),
            "instance_mask_sha256": sha(ids_path), "image_hw": list(semantic.shape),
            "encoding": {"0": "其他已标可见语义；非可通行声明", "1": "左椅可见部件", "2": "中椅可见部件",
                         "3": "右椅可见部件", "65535": "原语义255及跨椅归属未决，均忽略"},
            "instances": [{"id": i, "visible_pixels": sizes[str(i)], "source_region_ids": region_ids[i],
                           "derivation": "按原region顺序最后可见归属，裁于原class10"} for i in (1, 2, 3)],
            "raw_cross_group_polygon_overlap_visible_pixels": overlap,
            "unresolved": unresolved, "same_group_rule": "C18/C19同属campus_C_same_day_01，不能分到训练和验证两侧",
            "scope": "局部可见实例参考；旧语义标签/孔洞/ignore不变，不补不可见椅，不作为整图实例GT"}
    (folder / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if args.inspect == args.build:
        parser.error("只能选择 --inspect 或 --build")
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    items = {entry["id"]: entry for entry in contract["items"]}
    derived = {sid: derive(sid, items[sid]) for sid in ("C18", "C19")}
    if args.inspect:
        print(json.dumps({sid: {"cross_group_overlap": data[6], "visible_pixels": data[7],
                                "unresolved": data[8]} for sid, data in derived.items()}, ensure_ascii=False, indent=2))
        return
    if OUT.exists():
        raise RuntimeError("派生结果目录已存在，禁止覆盖")
    OUT.mkdir(parents=True)
    records = [build(sid, items[sid], derived[sid]) for sid in ("C18", "C19")]
    summary = {"source_contract_sha256": sha(CONTRACT), "builder_sha256": sha(Path(__file__)),
               "files": [record["sample_id"] for record in records],
               "individual_physical_chairs_per_frame": 3,
               "independent_scene_count": 0, "training_allowed": False,
               "source_group": "campus_C_same_day_01",
               "boundary": "助手按已批准语义region可见归属派生，非用户逐像素实例GT；C18/C19未完成当前细边界专项复核"}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({sid: {"visible_pixels": data[7], "overlap": data[6], "unresolved": data[8]}
                      for sid, data in derived.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
