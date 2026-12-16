"""旧 D435i 标线记录的锚点复认：分开建库、跨次查询和固定侧拍评分。"""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

# 只用第一趟 A → B → C 的停留片段建库，不用同轮回程参考。
REFERENCE_SECONDS = {"A": [0.5, 2, 3.5, 5, 6.5], "B": [13.9, 14.6, 15.3],
                     "C": [20.8, 21.5, 22.2, 23.2]}
# 两组都只用 12 张。替换 A、B 的部分顺向照片为 A 批实际返回时的照片，C 保持原样。
BOTH_DIRECTIONS = {"A": [0.5, 3.5, 6.5, 36.5, 38.5], "B": [14.6, 28.7, 29.1],
                   "C": [20.8, 21.5, 22.2, 23.2]}
MARKERS = {"A": (0.0, 0.0), "B": (3.0, 0.0), "C": (3.0, 2.0)}


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def dump_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


class StereoCapture:
    def __init__(self, path, detector=None):
        self.path = path
        self.detector = detector
        self.tracks = []
        for i in range(2):
            with (path / f"cam{i}.csv").open(encoding="utf-8-sig") as fp:
                entries = list(csv.DictReader(fp))
            self.tracks.append(entries)
        self.times = np.asarray([int(r["sensor_ns"]) for r in self.tracks[0]], np.int64)
        if list(self.times) != [int(r["sensor_ns"]) for r in self.tracks[1]]:
            raise ValueError("双目采样时刻不一致")
        calib = json.loads((path / "calibration.json").read_bytes())
        left, right = calib["left"], calib["right"]
        rotation = calib["left_to_right"]["rotation_column_major"]
        baseline, by, bz = calib["left_to_right"]["translation_m"]
        assert left == right and max(abs(by), abs(bz)) < 1e-6 and baseline < 0
        assert np.allclose(np.reshape(rotation, (3, 3)), np.eye(3)) and np.allclose(left["coeffs"], 0)
        self.fx_baseline = left["focal"][0] * abs(baseline)
        self.calib = {"color": dict(fx=left["focal"][0], fy=left["focal"][1],
                                    ppx=left["center"][0], ppy=left["center"][1])}
        self.stereo = cv2.StereoSGBM_create(0, 96, 5, 8 * 25, 32 * 25, 1, 31, 10, 75, 2,
                                           cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.orb = cv2.ORB_create(nfeatures=1200)

    def sample(self, ns):
        frame = int(np.argmin(np.abs(self.times - ns)))
        if abs(int(self.times[frame]) - ns) > 50_000_000:
            raise ValueError("采样超出文件范围")
        pair = []
        for i, rows in enumerate(self.tracks):
            image = cv2.imread(str(self.path / f"cam{i}" / rows[frame]["file"]), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(rows[frame]["file"])
            pair.append(image)
        # 无原生深度流的标线批次，按实录双目标定估深，遮挡和负视差保留无效。
        disparity = self.stereo.compute(*pair).astype(np.float32) / 16.0
        if self.detector is None:
            points, descriptors = self.orb.detectAndCompute(pair[0], None)
            uv = np.float32([p.pt for p in points]).reshape(-1, 2)
        else:
            uv, descriptors = self.detector(pair[0])
        ij = np.rint(uv).astype(int)
        disp = disparity[ij[:, 1], ij[:, 0]]
        z = np.divide(self.fx_baseline, disp, out=np.zeros_like(disp), where=disp > 0)
        z[(z < .2) | (z > 8)] = 0
        return frame, {"uv": uv, "des": descriptors, "z": z}


def appearance_score(ref, query, matcher):
    a, b = ref["des"], query["des"]
    if a is None or b is None or min(len(a), len(b)) < 20:
        return 0
    first = matcher.knnMatch(a, b, k=2)
    second = matcher.knnMatch(b, a, k=2)
    reverse = {m.queryIdx: m.trainIdx for m, n in second if m.distance < .72 * n.distance}
    return sum(m.distance < .72 * n.distance and reverse.get(m.trainIdx) == m.queryIdx for m, n in first)


def side_reference(path, label, module):
    times, feet, _, _, data = module.get_tracks(path, label["ground_markers_px"], label["ground_vanishing_points_px"])
    feet = gaussian_filter1d(median_filter(feet, size=(3, 1), mode="nearest"), 2.7, axis=0, mode="nearest")
    valid = []
    for row in data:
        count = 0
        inv = np.linalg.inv(row["homography"])
        for key in ("hl", "hr", "fl", "fr"):
            x, y, confidence = row["points"].get(key, [0, 0, 0])
            uvw = inv @ [x, y, 1]
            u, v = uvw[:2] / uvw[2]
            count += confidence > .55 and 1 < u < 1279 and 1 < v < 718
        valid.append(count >= 3)
    return times, feet, np.asarray(valid)


def best_label(candidates, reject_competition):
    if not candidates:
        return ""
    candidates = sorted(candidates, key=lambda v: -v[1])
    anchor, score, *_ = candidates[0]
    if reject_competition and any(c[0] != anchor and c[1] >= score * .7 for c in candidates[1:]):
        return ""
    return anchor


def make_detector(root, name):
    if name == "orb":
        return None
    if name == "rootsift":
        sift = cv2.SIFT_create(nfeatures=1200)
        equalise = cv2.createCLAHE(2, (8, 8))

        def extract(gray):
            points, desc = sift.detectAndCompute(equalise.apply(gray), None)
            uv = np.float32([p.pt for p in points]).reshape(-1, 2)
            if desc is None:
                return uv, None
            desc /= np.maximum(desc.sum(axis=1, keepdims=True), 1e-9)
            return uv, np.sqrt(desc)
        return extract
    sys.path.insert(0, str(root / "Scene_Capture/online_connected"))
    from learned_features import LearnedFeatures
    model = root / "Scene_Capture/vendor/wearable_features/xfeat_640x352.onnx"
    manifest = json.loads(model.with_suffix(".json").read_bytes())
    assert sha(model) == manifest["onnx_sha256"]
    network = LearnedFeatures(model, 1200)
    return lambda gray: network.detect(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))


def record(root, package, name, views):
    """在第一轮进程写参考特征包；测试包不发布到眼镜运行目录。"""
    cv2.setNumThreads(2)
    raw_root = root / "联网链路测试/数据/20261128_111411_029fbccc_运动复验"
    ar = StereoCapture(raw_root / "A_c5570f5f/raw", make_detector(root, name))
    doc = root / "A_Eyes_Online/联网链路测试/盒端复验/佩戴运动估计_20261128/A_侧拍参照.json"
    a = json.loads(doc.read_bytes())
    records, arrays = [], {}
    schedule = REFERENCE_SECONDS if views == "first" else BOTH_DIRECTIONS
    for anchor, times in schedule.items():
        for sec in times:
            frame, features = ar.sample(round(a["sensor_ns_at_side_zero"] + sec * 1e9))
            prefix = str(len(records)) + "_"
            for key in ("uv", "des", "z"):
                arrays[prefix + key] = features[key]
            records.append(dict(marker=anchor, side_s=sec, pair=frame, feature_count=len(features["uv"])))
    artifact = package / (name + ".npz")
    package.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(artifact, **arrays)
    meta = dict(scope="offline_development_only", name=name, views=views, capture="A_c5570f5f", refs=records,
                source_index=sha(ar.path/"cam0.csv"), calibration_sha256=sha(ar.path/"calibration.json"),
                label_sha256=sha(doc), calibration=ar.calib, fx_baseline=ar.fx_baseline,
                bytes=artifact.stat().st_size, sha256=sha(artifact))
    artifact.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),encoding="utf8")


def run(root, output, package, name, views, query_offset=0.0):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(9)
    output.mkdir(exist_ok=True, parents=True)
    raw_root = root / "联网链路测试/数据/20261128_111411_029fbccc_运动复验"
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(raw_root))
    from Main_Control.route_navigation.navigation import VisualMap
    import side_review
    visual = VisualMap(max_features=1200)
    if name != "orb":
        visual.matcher = cv2.BFMatcher(cv2.NORM_L2)
    br = StereoCapture(raw_root / "B_7be29ec9/raw", make_detector(root, name))
    docs = root / "A_Eyes_Online/联网链路测试/盒端复验/佩戴运动估计_20261128"
    ap, bp = docs / "A_侧拍参照.json", docs / "B2_侧拍参照.json"
    b = json.loads(bp.read_bytes())
    artifact = package / (name + ".npz")
    meta = json.loads(artifact.with_suffix(".json").read_bytes())
    if meta["scope"] != "offline_development_only" or meta["name"] != name or sha(artifact) != meta["sha256"]:
        raise ValueError("参考包身份或摘要错误")
    assert meta["views"] == views
    assert meta["calibration"] == br.calib and math.isclose(meta["fx_baseline"], br.fx_baseline)
    refs = []
    ref_records = meta["refs"]
    with np.load(artifact,allow_pickle=False) as archive:
        for index, info in enumerate(ref_records):
            features = {k:archive[str(index) + "_" + k] for k in ("uv", "des", "z")}
            refs.append((info["marker"], info["side_s"], features))
    pair_rows, predictions = [], []
    raw_last = ""
    eval_ref = side_reference(raw_root / "sideB.jsonl", b, side_review)
    for half in range(66):
        seconds = half / 2 + query_offset
        frame_start = time.perf_counter()
        frame, query = br.sample(round(b["sensor_ns_at_side_zero"] + seconds * 1e9))
        stamp = int(br.times[frame])
        appearance, all_poses, near_poses = [], [], []
        started = time.perf_counter()
        geometry_ms = 0.0
        for anchor, ref_s, ref in refs:
            matches = appearance_score(ref, query, visual.matcher)
            if matches >= 18:
                appearance.append((anchor, matches, ref_s))
            geometry_start = time.perf_counter()
            pose, q = visual.estimate(ref, query, br.calib)
            geometry_ms += (time.perf_counter() - geometry_start) * 1000
            if pose is not None:
                entry = (anchor, q["inliers"], ref_s, q["translation_m"])
                all_poses.append(entry)
                if q["translation_m"] <= .75:
                    near_poses.append(entry)
            pair_rows.append(dict(query_pair=frame, query_side_s=seconds, anchor=anchor, ref_side_s=ref_s,
                                  matches=matches, reason=q["reason"], inliers=q.get("inliers", 0),
                                  translation_m=q.get("translation_m", ""), view_deg=q.get("rotation_deg", "")))
        obs = best_label(near_poses, True)
        predicted = dict(appearance=best_label(appearance, False), geometry=best_label(all_poses, False),
                         near_check=obs, twice=obs if obs == raw_last else "")
        raw_last = obs
        # 至此才读评估参照；鞋位、地标米制坐标及侧拍方向从不参与认路打分。
        t = (stamp - b["sensor_ns_at_side_zero"]) / 1e9
        si = int(np.argmin(np.abs(eval_ref[0] - t)))
        pos = eval_ref[1][si]
        dist = {k: float(np.linalg.norm(pos - np.array(v))) for k, v in MARKERS.items()}
        nearest = min(dist, key=dist.get)
        near_truth = nearest if dist[nearest] <= .75 else ""
        phase = next((x["kind"] for x in b["intervals"] if x["start_ns"] <= stamp < x["end_ns"]), "unlabelled")
        predictions.append(dict(side_s=seconds, query_pair=frame, sensor_ns=stamp, labelled_phase=phase,
                                usable_side=int(eval_ref[2][si]), x_m=round(pos[0], 3), y_m=round(pos[1], 3),
                                near_truth=near_truth, **{"d_" + k: round(v, 4) for k, v in dist.items()},
                                **predicted, feature_ms=round((started-frame_start)*1000,1), geometry_ms=round(geometry_ms,1), scoring_ms=round((time.perf_counter()-started)*1000,1)))
    dump_csv(output / "标线复认逐帧.csv", predictions)
    dump_csv(output / "标线帧对证据.csv", pair_rows)
    usable = [r for r in predictions if r["usable_side"]]
    stats = {}
    for method in ("appearance", "geometry", "near_check", "twice"):
        claims = [r for r in usable if r[method]]
        errors = [float(r["d_" + r[method]]) for r in claims]
        stats[method] = dict(claims=len(claims), near_correct=sum(v <= .75 for v in errors),
                             far_wrong=sum(v >= 1.25 for v in errors),
                             middle=sum(.75 < v < 1.25 for v in errors), unknown=len(usable)-len(claims),
                             wrong_start_from_C=sum(r[method] == "A" and r["near_truth"] == "C" for r in usable),
                             labelled_distance_p50_m=round(float(np.median(errors)),3) if errors else None)
    result = dict(version=2, extractor=name, views=views, query_offset_s=query_offset, cold_package_bytes=meta["bytes"], package_sha256=meta["sha256"], opencv=cv2.__version__, references=ref_records, capture_A="A_c5570f5f",
                  capture_B2="B_7be29ec9", query_count=len(predictions), usable_side=len(usable),
                  near_truth_count=sum(bool(r["near_truth"]) for r in usable),
                  near_truth_by_marker={k:sum(r["near_truth"]==k for r in usable) for k in MARKERS},
                  anchor_near_m=.75, far_wrong_m=1.25, stats=stats, file_sha256={})
    for p in (ap, bp, raw_root / "sideB.jsonl", raw_root/"A_c5570f5f/raw/cam0.csv", br.path/"cam0.csv",
              raw_root/"A_c5570f5f/raw/calibration.json", br.path/"calibration.json",
              raw_root/"A_c5570f5f/raw_sha256.json", br.path.parent/"raw_sha256.json",
              root/"Main_Control/route_navigation/navigation.py"):
        result["file_sha256"][str(p.relative_to(root))] = sha(p)
    (output / "标线复认对照.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("references","file_sha256")}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--extractor", choices=("orb","rootsift","xfeat"), default="orb")
    parser.add_argument("--phase", choices=("record","query"), required=True)
    parser.add_argument("--views", choices=("first","both"), default="first")
    parser.add_argument("--query-offset", type=float, default=0.0)
    args = parser.parse_args()
    if not 0 <= args.query_offset < .5:
        parser.error("抽样偏移应在 [0, 0.5) 秒内")
    if args.phase == "record":
        record(args.root, args.package, args.extractor, args.views)
    else:
        run(args.root, args.output, args.package, args.extractor, args.views, args.query_offset)

