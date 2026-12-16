"""对已缓存观测仅做一次整帧漏检后的保守编号接回。"""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/perception_v1_recognition"
SOURCE = ROOT / "results/object_feed_video_v1/observations.jsonl"
TARGET_BASELINE_IDS = {1, 2, 3, 5, 7}  # 已有人工作图复核；不是x1坐标自动真值。
AMBIGUOUS_TICKS = {51, 52, 63, 80, 81, 82}


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap)


def main():
    contract = OUT / "contract_v2.json"
    if not contract.is_file():
        raise FileNotFoundError("先冻结v2合同")
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 64 and [r["tick"] for r in rows] == list(range(25, 89))
    mapping = {}
    trace = []
    for index, row in enumerate(rows):
        candidates = row["candidates"]
        bridge = False
        if index >= 2 and len(rows[index - 1]["candidates"]) == 0 \
                and len(rows[index - 2]["candidates"]) == len(candidates) == 1:
            old = rows[index - 2]["candidates"][0]
            current = candidates[0]
            gap = row["source_pts_s"] - rows[index - 2]["source_pts_s"]
            if old["class_id"] == current["class_id"] and 0 < gap <= 0.45 \
                    and iou(old["xyxy"], current["xyxy"]) >= 0.30:
                mapping[current["track_id"]] = mapping.get(old["track_id"], old["track_id"])
                bridge = True
        for candidate_index, candidate in enumerate(candidates):
            baseline_id = candidate["track_id"]
            trace.append({"tick": row["tick"], "candidate_index": candidate_index,
                          "A_id": baseline_id, "B_id": mapping.get(baseline_id, baseline_id),
                          "bridge_started_here": bridge})
    targets = [r for r in trace if r["A_id"] in TARGET_BASELINE_IDS and 34 <= r["tick"] <= 83]
    A_ids = sorted({r["A_id"] for r in targets})
    B_ids = sorted({r["B_id"] for r in targets})
    background = [r for r in trace if r["tick"] == 88 and r["A_id"] == 10]
    collision = any(len({r["B_id"] for r in trace if r["tick"] == row["tick"]})
                    != len(row["candidates"]) for row in rows)
    ambiguous_unchanged = all(r["A_id"] == r["B_id"] for r in trace if r["tick"] in AMBIGUOUS_TICKS)
    checks = {
        "target_unique_ids_max_4": len(B_ids) <= 4,
        "all_54_candidates_preserved": len(trace) == sum(len(row["candidates"]) for row in rows) == 54,
        "ambiguous_multi_candidate_ticks_unchanged": ambiguous_unchanged,
        "same_frame_id_collision_0": not collision,
        "tick88_false_positive_distinct_and_preserved": len(background) == 1 and background[0]["B_id"] not in B_ids,
        "first_target_candidate_tick_34": min(r["tick"] for r in targets) == 34,
    }
    result = {"source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "contract_sha256": hashlib.sha256(contract.read_bytes()).hexdigest(),
              "frames": len(rows), "candidates": len(trace),
              "A_target_ids": A_ids, "B_target_ids": B_ids,
              "bridges": [{"tick": r["tick"], "A_id": r["A_id"], "B_id": r["B_id"]}
                          for r in trace if r["bridge_started_here"]],
              "tick88_background": background, "checks": checks, "passed": all(checks.values()),
              "boundary": "同组开发缓存上的保守编号接回；其他失效、误报、盒端及空间结果未通过本实验验证"}
    (OUT / "ab_result_v2.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "candidate_trace_v2.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in trace), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
