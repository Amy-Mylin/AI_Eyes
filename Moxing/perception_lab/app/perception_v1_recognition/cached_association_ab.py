"""只重放已缓存物体框，比较短时漏帧的局部编号；不运行视觉模型。"""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/object_feed_video_v1/observations.jsonl"
OUT = ROOT / "results/perception_v1_recognition"
MAX_GAP_S = 0.45
MIN_IOU = 0.30


def iou(left, right):
    x1, y1, x2, y2 = left
    a1, b1, a2, b2 = right
    overlap = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    return overlap / ((x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - overlap)


def replay(rows):
    tracks = {}
    next_id = 1
    records = []
    for row in rows:
        tick, pts = row["tick"], row["source_pts_s"]
        current = row["candidates"]
        # 只保留上一采样点或跨过一次空帧的观测；不复活旧几何。
        tracks = {key: value for key, value in tracks.items()
                  if 0 < tick - value["tick"] <= 2 and 0 < pts - value["pts"] <= MAX_GAP_S}
        edges = [[key for key, old in tracks.items()
                  if candidate["class_id"] == old["class_id"]
                  and iou(candidate["xyxy"], old["xyxy"]) >= MIN_IOU]
                 for candidate in current]
        degrees = {key: sum(key in choices for choices in edges) for key in tracks}
        assigned = []
        for candidate, choices in zip(current, edges):
            if len(choices) == 1 and degrees[choices[0]] == 1:
                track_id = choices[0]
                relation = "unique_overlap"
            else:
                track_id = next_id
                next_id += 1
                relation = "ambiguous_new" if choices else "new"
            assigned.append(track_id)
            tracks[track_id] = {"tick": tick, "pts": pts, "xyxy": candidate["xyxy"],
                                "class_id": candidate["class_id"]}
            records.append({"tick": tick, "pts_s": pts, "candidate_index": len(assigned) - 1,
                            "class_id": candidate["class_id"], "xyxy": candidate["xyxy"],
                            "baseline_id": candidate["track_id"], "B_id": track_id,
                            "relation": relation})
        if len(assigned) != len(set(assigned)):
            raise AssertionError(f"同帧编号碰撞: {tick}")
    return records


def target(record):
    return 34 <= record["tick"] <= 83 and record["class_id"] == 821 and record["xyxy"][0] > 850


def main():
    # 合同先于本脚本的质量结果冻结；重放只处理缓存，不读取原片或权重。
    contract = OUT / "contract.json"
    if not contract.is_file():
        raise FileNotFoundError("缺少预冻结合同")
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 64 and [r["tick"] for r in rows] == list(range(25, 89))
    records = replay(rows)
    targets = [r for r in records if target(r)]
    background = [r for r in records if r["tick"] == 88 and r["class_id"] == 821]
    baseline_ids = list(dict.fromkeys(r["baseline_id"] for r in targets))
    B_ids = list(dict.fromkeys(r["B_id"] for r in targets))
    checks = {
        "target_unique_ids_max_3": len(B_ids) <= 3,
        "raw_candidate_count_unchanged": len(records) == sum(len(r["candidates"]) for r in rows),
        "same_frame_id_collision_0": all(len({r["B_id"] for r in records if r["tick"] == tick})
                                          == sum(r["tick"] == tick for r in records) for tick in range(25, 89)),
        "tick88_false_positive_kept_distinct_from_target": all(r["B_id"] not in B_ids for r in background),
        "first_target_candidate_tick_unchanged_34": min(r["tick"] for r in targets) == 34,
    }
    result = {
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "contract_sha256": hashlib.sha256(contract.read_bytes()).hexdigest(),
        "frames": len(rows), "raw_candidates": len(records),
        "target_rule": "既有人工位置复核规则：tick34-83，chair，原图x1>850",
        "target_observations": len(targets),
        "A_target_ids": baseline_ids, "B_target_ids": B_ids,
        "A_unique_target_ids": len(baseline_ids), "B_unique_target_ids": len(B_ids),
        "tick88_background": [{"A_id": r["baseline_id"], "B_id": r["B_id"]} for r in background],
        "checks": checks, "passed": all(checks.values()),
        "boundary": "同组开发缓存的局部编号对照；未新增推理、训练或独立测试",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ab_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "candidate_trace.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
