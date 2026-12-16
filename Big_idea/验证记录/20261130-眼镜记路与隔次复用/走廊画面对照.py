"""用 C 栋单次走拍作参考，核对其他原片的画面匹配。输出只用于离线开发对照。"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

# 时窗在看原片接触表之后、计算匹配分数之前固定。分组只表示画面类型。
WINDOWS = [
    ("V002", 0, 48, "day_chairs"), ("V003", 0, 44, "day_chairs"),
    ("V006", 0, 34, "day_chairs"), ("V008", 0, 30, "dim_forward"),
    ("V002", 60, 70, "reverse_view"), ("V003", 56, 64, "reverse_view"),
    ("V005", 0, 8, "reverse_view"), ("V005", 24, 32, "reverse_view"),
    ("V001", 64, 84, "stairs"), ("V009", 0, 16, "classroom"),
    ("V006", 54, 68, "close_view"), ("V010", 0, 22, "unlabelled_passage"),
]


def read_frames(path, seconds):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    requested = {round(s * fps): s for s in seconds}
    result = {}
    for i in range(max(requested) + 1):
        if not cap.grab():
            break
        if i not in requested:
            continue
        ok, frame = cap.retrieve()
        if ok:
            scale = 480 / max(frame.shape[:2])
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            result[requested[i]] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cap.release()
    if set(result) != set(seconds):
        raise ValueError(f"{path.name} 缺少指定帧")
    return result


def describe(image, sift, clahe):
    working = clahe.apply(image) if clahe is not None else image
    points, descriptors = sift.detectAndCompute(working, None)
    if descriptors is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    descriptors /= np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-9)
    return np.float32([p.pt for p in points]), np.sqrt(descriptors)


def pair_score(reference, query, shape, matcher):
    rp, rd = reference
    qp, qd = query
    if min(len(rd), len(qd)) < 12:
        return 0
    fwd = matcher.knnMatch(rd, qd, k=2)
    rev = matcher.knnMatch(qd, rd, k=2)
    mutual = {m.queryIdx: m.trainIdx for m, n in rev if m.distance < 0.75 * n.distance}
    pairs = [m for m, n in fwd if m.distance < 0.75 * n.distance and mutual.get(m.trainIdx) == m.queryIdx]
    if len(pairs) < 12:
        return 0
    a = rp[[m.queryIdx for m in pairs]]
    b = qp[[m.trainIdx for m in pairs]]
    _, mask = cv2.findHomography(a, b, cv2.RANSAC, 3.0, maxIters=750, confidence=0.995)
    if mask is None:
        return 0
    good = mask.ravel().astype(bool)
    if good.sum() < 12 or good.mean() < 0.40:
        return 0
    size = np.array([shape[1], shape[0]])
    for pts in (a[good], b[good]):
        spread = np.ptp(pts, axis=0) / size
        grid = np.minimum(2, np.int32(3 * pts / size))
        if spread[0] < 0.16 or spread[1] < 0.12 or len(np.unique(3 * grid[:, 1] + grid[:, 0])) < 3:
            return 0
    return int(good.sum())


def run(root, output):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(9)
    lab = root / "Moxing/perception_lab"
    table = json.loads((lab / "data/xiamen_capture_v1/phone_source_registry.json").read_bytes())
    items = {v["id"]: v for v in table["recording_families"]}
    ref_seconds = list(range(0, 41, 4))
    requests = {"V004": set(ref_seconds)}
    for vid, begin, end, _ in WINDOWS:
        requests.setdefault(vid, set()).update(range(begin, end + 1, 2))
    frames, hashes = {}, {}
    for vid, seconds in requests.items():
        path = lab / items[vid]["preferred_path"]
        with path.open("rb") as fp:
            digest = hashlib.file_digest(fp, "sha256").hexdigest()
        if digest != items[vid]["preferred_sha256"]:
            raise ValueError("原片校验不符：" + vid)
        hashes[vid] = digest
        frames[vid] = read_frames(path, seconds)
    sift = cv2.SIFT_create(nfeatures=700)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    records = []
    for mode, clahe in (("raw", None), ("clahe", cv2.createCLAHE(2, (8, 8)))):
        refs = {sec: describe(frames["V004"][sec], sift, clahe) for sec in ref_seconds}
        for vid, begin, end, group in WINDOWS:
            previous = None
            for sec in range(begin, end + 1, 2):
                image = frames[vid][sec]
                query = describe(image, sift, clahe)
                scores = {t: pair_score(ref, query, image.shape, matcher) for t, ref in refs.items()}
                top = max(scores, key=scores.get)
                match = top if scores[top] > 0 else None
                consistent = match is not None and previous is not None and abs(match - previous) <= 8
                records.append(dict(mode=mode, clip=vid, sec=sec, scene=group,
                                    single=int(scores[0] > 0), bank=int(match is not None),
                                    consecutive=int(consistent), top_ref=match, inliers=scores[top]))
                previous = match
    output.mkdir(exist_ok=True, parents=True)
    with (output / "走廊画面逐帧.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    summary = {"opencv": cv2.__version__, "reference": "V004", "reference_seconds": ref_seconds,
               "clip_sha256": hashes, "groups": {}}
    for mode in ("raw", "clahe"):
        for group in sorted({r["scene"] for r in records}):
            subset = [r for r in records if r["mode"] == mode and r["scene"] == group]
            summary["groups"][mode + "/" + group] = {
                "query": len(subset), **{key: sum(r[key] for r in subset) for key in ("single", "bank", "consecutive")}}
    (output / "走廊画面对照.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["groups"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)

