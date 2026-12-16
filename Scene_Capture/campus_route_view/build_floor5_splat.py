"""从 C 栋实拍恢复走廊机位，用本机 Brush 训练高斯模型。"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "target/scan_refine_runtime"))
import pycolmap as pc

SOURCE = ROOT / "Big_idea/离线地图包/厦软全校底图-v0.1/教学楼素材/实拍视频/C栋五楼C501至C503走廊.mp4"
FLOOR2 = (
    ("a", SOURCE.with_name("C栋二楼卫生间至C202走廊.mp4"), 23, 181.6),
    ("b", SOURCE.with_name("D栋二楼经C202下至一楼.mp4"), 77, 181.4),
)
# 只在原片中可辨的同一地标附近做跨片匹配，避免把形似的门口误合并。
FLOOR2_CUES = [(23,77),(39.5,87.5),(89.8,122),(137,154),(167.6,173),(181,180)]


def export_frames(folder, source=SOURCE, prefix="c5", start=0, end=float("inf"), stride=19):
    folder.mkdir(exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"原片打不开：{source.name}")
    frames = {}
    index = 0
    while capture.grab():
        if index % stride == 0:
            stamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if stamp > end:
                break
            if stamp < start:
                index += 1
                continue
            ok, bgr = capture.retrieve()
            if ok:
                name = f"{prefix}_{index:05d}.jpg"
                jpeg = cv2.imencode(".jpg", cv2.resize(bgr, (768, 436), interpolation=cv2.INTER_AREA),
                                    [cv2.IMWRITE_JPEG_QUALITY, 94])[1]
                jpeg.tofile(folder / name)
                frames[name] = round(stamp, 4)
        index += 1
    capture.release()
    if not frames:
        raise RuntimeError(f"没有取得抽样画面：{source.name}")
    return frames


def frame_pairs(frames, floor2):
    sets = {}
    for name in frames:
        sets.setdefault(name.split("_")[0], []).append(name)
    for names in sets.values():
        for i, name in enumerate(names):
            for gap in (1, 2, 3, 5, 8, 13, 21, 34):
                if i + gap < len(names):
                    yield name, names[i + gap]
    if floor2:
        a_times, b_times = zip(*FLOOR2_CUES)
        for a in sets["a"]:
            estimate = float(np.interp(frames[a], a_times, b_times))
            for b in sets["b"][::2]:
                if abs(estimate - frames[b]) <= 11:
                    yield a, b


def reconstruct(work, images, frames, floor2=False):
    database = work / "sfm.db"
    reader = pc.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    extraction = pc.FeatureExtractionOptions()
    extraction.num_threads = 8
    extraction.sift.max_num_features = 3200
    pc.extract_features(database, images, camera_mode=pc.CameraMode.SINGLE,
                        reader_options=reader, extraction_options=extraction, device=pc.Device.cpu)
    pairs = work / "pairs.txt"
    pairs.write_text("\n".join(f"{a} {b}" for a, b in frame_pairs(frames, floor2)), encoding="ascii")
    matching = pc.FeatureMatchingOptions()
    matching.num_threads = 8
    pairing = pc.ImportedPairingOptions()
    pairing.match_list_path = pairs
    pc.match_image_pairs(database, matching_options=matching, pairing_options=pairing, device=pc.Device.cpu)
    mapping = pc.IncrementalPipelineOptions()
    mapping.num_threads = 8
    mapping.random_seed = 42
    mapping.min_model_size = 15
    maps = work / "maps"
    maps.mkdir()
    models = pc.incremental_mapping(database, images, maps, options=mapping)
    if not models:
        raise RuntimeError("走廊未恢复相机机位")
    if floor2:
        two_clips = [m for m in models.values() if {
            image.name.split("_")[0] for image in m.images.values() if image.has_pose
        } == {"a", "b"}]
        if not two_clips:
            raise RuntimeError("两段视频尚未配准到同一个坐标系")
        model = max(two_clips, key=lambda candidate: candidate.num_reg_images())
    else:
        model = max(models.values(), key=lambda candidate: candidate.num_reg_images())
    print("SFM", [(i, v.num_reg_images(), v.num_points3D()) for i, v in models.items()], flush=True)
    return model


def prepare_training(work, images, frames, model):
    data = work / "brush_data"
    sparse = data / "sparse/0"
    sparse.mkdir(parents=True)
    model.write(sparse)
    (data / "images").mkdir()
    views = []
    for image in sorted(model.images.values(), key=lambda item: item.name):
        if not image.has_pose:
            continue
        shutil.copyfile(images / image.name, data / "images" / image.name)
        rotation = image.cam_from_world().rotation.matrix()
        views.append(dict(name=image.name, time=frames[image.name],
                          center=image.projection_center().tolist(), rotation=rotation.tolist(),
                          points=int(sum(point.has_point3D() for point in image.points2D))))
    camera = next(iter(model.cameras.values()))
    report = {
        "sampled": len(frames), "registered": len(views), "points3d": model.num_points3D(),
        "reprojection_px": model.compute_mean_reprojection_error(),
        "camera": dict(width=camera.width, height=camera.height, params=camera.params.tolist()),
        "frames": frames, "views": views,
    }
    (work / "poses.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("REGISTERED", len(views), len(frames), [v["time"] for v in views[::max(1, len(views)//10)]],
          flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--floor2", action="store_true", help="拼接两段 C 栋二楼走廊原片")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    images = work / "images"
    if args.floor2:
        frames = {}
        for prefix, source, start, end in FLOOR2:
            frames.update(export_frames(images, source, prefix, start, end, stride=29))
    else:
        frames = export_frames(images)
    model = reconstruct(work, images, frames, args.floor2)
    data = prepare_training(work, images, frames, model)
    fit = work / "fit"
    fit.mkdir()
    brush = ROOT / "Scene_Capture/vendor/brush/brush_app.exe"
    steps = str(args.steps)
    subprocess.run(
        [str(brush), str(data), "--seed", "42", "--total-steps", steps, "--refine-every", "125",
         "--growth-select-fraction", "0.24", "--sh-degree", "1", "--max-splats", "240000",
         "--eval-split-every", "10", "--eval-every", steps, "--eval-save-to-disk",
         "--export-every", steps, "--export-path", str(fit)],
        cwd=work, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    print("TRAINED", [p.name for p in fit.glob("*.ply")], flush=True)


if __name__ == "__main__":
    main()
