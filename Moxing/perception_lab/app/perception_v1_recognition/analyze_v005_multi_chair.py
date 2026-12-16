"""只读21帧缓存，对三把实物椅的观测与旧A/B编号规则计数。"""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/perception_v1_recognition/V005_multi_chair_replay"
OBS = OUT / "observations.jsonl"
CONTRACT = ROOT / "results/perception_v1_recognition/V005_multi_chair_replay_contract.json"
IDENTITIES = ("left_wall_chair", "middle_path_chair", "right_railing_chair")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap)


def map_three(candidates, tick):
    # 逐帧源联系表和带轮廓回放复核后，前三候选各对应一把可见椅；17/18的第四候选落在右侧栏杆。
    expected_count = 4 if tick in (17, 18) else 3
    if len(candidates) != expected_count or any(c["class_id"] != 821 for c in candidates[:3]):
        raise RuntimeError(f"人工对应表不适用于tick{tick}")
    first_three = sorted(range(3), key=lambda i: (candidates[i]["xyxy"][0] + candidates[i]["xyxy"][2]) / 2)
    return dict(zip(IDENTITIES, first_three))


def main():
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in OBS.read_text(encoding="utf-8").splitlines()]
    if len(rows) != 21 or [r["tick"] for r in rows] != list(range(21)):
        raise RuntimeError("缓存窗长不符")
    timeline = json.loads((ROOT / contract["timeline"]).read_text(encoding="utf-8"))["frames"]
    if any(row["source_frame"] != source["source_frame"] or abs(row["pts_s"] - source["pts_s"]) > .003
           for row, source in zip(rows, timeline)):
        raise RuntimeError("缓存与冻结源PTS不符")
    review = []
    for row in rows:
        tick = row["tick"]
        producer = row["producer_candidates"]
        producer_map = map_three(producer, tick)
        consumer = row["consumer_candidates"]
        consumer_map = map_three(consumer, tick) if row["consumer_available"] else {}
        extra = [{"candidate_index": i, "track_id": consumer[i]["track_id"],
                  "xyxy": consumer[i]["xyxy"], "confidence": consumer[i]["confidence"],
                  "review": "最右边缘含栏杆且与右椅截断边邻接；不是第四把实物椅，背景错类或右椅局部重复的归属未决"}
                 for i in range(3, len(consumer))]
        review.append({"tick": tick, "pts_s": row["pts_s"], "source_visible": list(IDENTITIES),
                       "producer_candidate_index_by_identity": producer_map,
                       "consumer_candidate_index_by_identity": consumer_map,
                       "A_track_id_by_identity": {name: consumer[index]["track_id"] for name, index in consumer_map.items()},
                       "extra_candidates": extra, "consumer_state": row["consumer_state"]})
    # 完全复用旧v2字面条件；无触发时B保持A原编号，不产生第二条模型结果。
    bridges = []
    B_map = {}
    for index, row in enumerate(rows):
        current = row["consumer_candidates"]
        if (index < 2 or len(rows[index - 1]["consumer_candidates"]) != 0
                or len(rows[index - 2]["consumer_candidates"]) != 1 or len(current) != 1):
            continue
        old = rows[index - 2]["consumer_candidates"][0]
        new = current[0]
        gap = row["pts_s"] - rows[index - 2]["pts_s"]
        if old["class_id"] == new["class_id"] and 0 < gap <= .45 and iou(old["xyxy"], new["xyxy"]) >= .30:
            B_map[new["track_id"]] = B_map.get(old["track_id"], old["track_id"])
            bridges.append({"tick": row["tick"], "A_id": new["track_id"], "B_id": B_map[new["track_id"]]})
    for item in review:
        item["B_track_id_by_identity"] = {name: B_map.get(track_id, track_id)
                                         for name, track_id in item["A_track_id_by_identity"].items()}
    summary = {}
    for name in IDENTITIES:
        producer_ticks = [item["tick"] for item in review if name in item["producer_candidate_index_by_identity"]]
        consumer_ticks = [item["tick"] for item in review if name in item["consumer_candidate_index_by_identity"]]
        a_ids = [item["A_track_id_by_identity"][name] for item in review if name in item["A_track_id_by_identity"]]
        b_ids = [item["B_track_id_by_identity"][name] for item in review if name in item["B_track_id_by_identity"]]
        summary[name] = {"source_visible": 21, "producer_match": len(producer_ticks),
                         "consumer_match": len(consumer_ticks), "consumer_missing_ticks": sorted(set(range(21)) - set(consumer_ticks)),
                         "producer_first_tick": min(producer_ticks), "consumer_first_tick": min(consumer_ticks),
                         "consumer_first_delay_s_from_window": rows[min(consumer_ticks)]["pts_s"] - rows[0]["pts_s"],
                         "A_unique_ids": sorted(set(a_ids)), "B_unique_ids": sorted(set(b_ids)),
                         "A_id_change_ticks": [consumer_ticks[i] for i in range(1, len(a_ids)) if a_ids[i] != a_ids[i - 1]],
                         "B_id_change_ticks": [consumer_ticks[i] for i in range(1, len(b_ids)) if b_ids[i] != b_ids[i - 1]]}
    cross_transfer = []
    for item in review:
        mapping = item["A_track_id_by_identity"]
        if len(mapping) != len(set(mapping.values())):
            cross_transfer.append({"tick": item["tick"], "mapping": mapping})
    for index, name in enumerate(IDENTITIES):
        for other in IDENTITIES[index + 1:]:
            shared = sorted(set(summary[name]["A_unique_ids"]) & set(summary[other]["A_unique_ids"]))
            if shared:
                cross_transfer.append({"across_time_identity_pair": [name, other], "shared_A_ids": shared})
    edge = [dict(tick=item["tick"], pts_s=item["pts_s"], **candidate)
          for item in review for candidate in item["extra_candidates"]]
    execution = json.loads((OUT / "execution.json").read_text(encoding="utf-8"))
    checks = {"first_match_by_tick_2": all(value["consumer_first_tick"] <= 2 for value in summary.values()),
              "per_chair_consumer_match_min_19_of_21": all(value["consumer_match"] >= 19 for value in summary.values()),
              "cross_physical_id_transfer_0": not cross_transfer,
              "duplicate_candidates_per_physical_chair_0": None,
              "feed_terminal_clears": execution["terminal"]["available"] is False,
              "all_model_forwards_within_budget": execution["counters"]["image_forwards"] == 21}
    result = {"contract_sha256": sha(CONTRACT), "observations_sha256": sha(OBS),
              "review_kind": "assistant_source_and_rendered_frame_visual_review",
              "source_visible_denominator": 63, "frames": 21,
              "summary_by_physical_chair": summary,
              "B_bridge_events": bridges, "B_applicability": "not_triggered_no_empty_middle_frame_or_singleton_surrounds" if not bridges else "triggered",
              "A_B_same_current_candidates_and_ids": not bridges,
              "A_cross_physical_id_transfer": cross_transfer,
              "extra_edge_candidates_unresolved": edge,
              "physical_chair_duplicate_candidates": "unresolved_at_right_edge_ticks_17_18",
              "consumer_stale_ticks": [row["tick"] for row in rows if row["consumer_state"] == "stale"],
              "checks": checks, "development_checks_met": all(value is True for value in checks.values()),
              "boundary": "三椅早已入画，首检只从短窗首算；图像变化是镜头转向/接近，椅子实体未观察到移动；背景误报只记录本窗，不给整图误报率；同组PC文件回放非独立/盒端/通行验收"}
    (OUT / "physical_identity_review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "B_bridge_events": bridges, "edge_ambiguous": edge,
                      "stale": result["consumer_stale_ticks"], "checks": checks}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
