"""按已归档侧拍标注复核佩戴行进方向的发布窗口，不启动传感器、语音或运动估计。"""
import argparse
from bisect import bisect_left
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tarfile


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "联网链路测试/数据"
CAPTURES = DATA / "20261201_交叉归档核对"
D_REF = DATA / "20261201_HINNet实验工作树/联网链路测试/盒端复验/HINNet与ORB对照_20261201/D分段参照.json"
V_REF = ROOT / "A_Eyes_Online/联网链路测试/盒端复验/20261201_补采归档/V侧拍冻结参照.json"
BATCHES = {"D_physical": "20261201_162948_e45f6ae4/V_ebf34a1b",
           "V_physical": "20261201_163903_45b394eb/D_0ec437da"}
sys.path.insert(0, str(ROOT / "A_Eyes_Online/Main_Control/motion"))
from score import publication_stats, published_directions


def load_source(take, path):
    """核对现场批次、运行来源与发布/位姿散列，原始压缩包只读。"""
    names = ("travel.jsonl", "poses.csv", "run.json")
    if path.is_dir():
        files = {name: (path / name).read_bytes() for name in names}
    else:
        prefix = BATCHES[take] + "/raw/live/"
        targets = {prefix + name: name for name in names}
        files = {}
        with tarfile.open(path, mode="r|gz") as tar:
            for member in tar:
                if member.name in targets:
                    files[targets[member.name]] = tar.extractfile(member).read()
                    if len(files) == len(targets):
                        break
    manifest = json.loads(files["run.json"])
    for filename, key in [("travel.jsonl", "travel_sha256"), ("poses.csv", "poses_sha256")]:
        if hashlib.sha256(files[filename]).hexdigest() != manifest[key]:
            raise ValueError(f"{take} 的 {filename} 与 run.json 不符")
    records = [json.loads(line) for line in files["travel.jsonl"].splitlines()]
    return records, manifest


def audit(records, intervals, manifest, boundary_margin_s=None):
    windows = published_directions(records)
    timed = [(r["sensor_ns"] + round(r["latency_ms"] * 1.e6), r["observed_path_m"])
             for r in records if r["latency_ms"] is not None]
    stamps = [t for t, _ in timed]
    if sorted(stamps) != stamps:
        raise ValueError("实际发布的传感器映射时间有倒序，不能据此计算里程内增量")
    def distance(lo, hi):
        i, j = bisect_left(stamps, lo)-1, bisect_left(stamps, hi)-1
        return round(timed[j][1]-timed[i][1], 6) if i >= 0 and j >= i and hi <= stamps[-1] else None

    summary = []
    for part in intervals:
        lo, hi = part["start_ns"], part["end_ns"]
        span = [r for r in records if lo <= r["sensor_ns"] < hi]
        stats = publication_stats(windows, lo, hi)
        # 进入遮挡前已有方向，才有条件检查那条旧方向的退出。
        before = publication_stats(windows, lo - 1_000_000_000, lo)
        entry = {
            "name": part.get("name", str(part.get("side_s", part.get("sensor_s")))),
            "kind": part["kind"], "duration_s": round((hi-lo)/1.e9, 6),
            "samples": len(span), "pose_status_counts": dict(Counter(r["pose_status"] for r in span)),
            "valid_updates": stats["published_heading_updates"],
            "visible_s": round(stats["visible_direction_s"], 6),
            "visible_in_preceding_second_s": round(before["visible_direction_s"], 6),
            "path_added_m": distance(lo, hi),
        }
        if boundary_margin_s is not None and part["kind"] in {"head_turn", "still"}:
            margin = round(boundary_margin_s * 1.e9)
            core = publication_stats(windows, lo+margin, hi-margin)
            entry.update(interior_margin_each_side_s=boundary_margin_s,
                         interior_updates=core["published_heading_updates"],
                         interior_visible_s=round(core["visible_direction_s"], 6))
        summary.append(entry)
    walking = [p for p in summary if p["kind"] in {"walk", "turn", "walk_head_turn"}]
    invalid = [i for i,r in enumerate(records) if r["pose_status"]!="tracked"]
    recovered = [i for i in range(1,len(records)) if records[i-1]["pose_status"]!="tracked"
                 and records[i]["pose_status"]=="tracked"]
    # 自然失跟未必由遮挡引起。只选首次失跟曝光前已有方向且仍有效的片段。
    loss_tails = []
    for i in invalid:
        if i == 0 or records[i-1]["pose_status"] != "tracked":
            continue
        onset = records[i]["sensor_ns"]
        start = i
        while start and records[start-1]["sensor_ns"] >= onset - 300_000_000:
            start -= 1
        prior_windows = published_directions(records[start:i+1])
        if any(lo <= onset < hi for lo, hi in prior_windows):
            last_end = max(hi for lo, hi in prior_windows if hi > onset)
            loss_tails.append({"sensor_ns":onset, "pose_status":records[i]["pose_status"],
                               "old_direction_ends_after_ms":round((last_end-onset)/1.e6, 3)})
    def increment(i):
        return records[i]["observed_path_m"] - (records[i-1]["observed_path_m"] if i else 0)
    return {
        "timing_source": manifest["timing_source"], "travel_sha256": manifest["travel_sha256"],
        "travel_code_sha256": manifest["travel_code_sha256"], "estimator_sha256":manifest["estimator_sha256"],
        "poses_sha256": manifest["poses_sha256"], "records":len(records),
        "walking_window_direction_coverage":round(sum(s["visible_s"] for s in walking) /
                                                   sum(s["duration_s"] for s in walking), 6),
        "untracked_samples":len(invalid), "untracked_with_direction":sum(records[i]["direction_xy"] is not None for i in invalid),
        "untracked_distance_changes":sum(abs(increment(i))>1.e-7 for i in invalid),
        "returned_to_tracking":len(recovered), "resumption_distance_changes":sum(abs(increment(i))>1.e-7 for i in recovered),
        "natural_tracking_loss_with_preexisting_direction":loss_tails,
        "windows":summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("结果.json"))
    args = parser.parse_args()
    d_labels = json.loads(D_REF.read_bytes())[0]["intervals"]
    v_labels = json.loads(V_REF.read_bytes())
    report = {"scope": "两份 physical 使用 12 月 1 日采集时正式程序的原始输出。D 是开发段，V 仅复核旧正式程序。"
              "冻结候选 4f1a3e8 只分析 D 原始回调回放。新候选独立验收仍缺全新的佩戴批次、同步侧拍与现场参照。"
              "D 侧拍对时不足以验收停步时限。方向可用率量化发布覆盖；耳机、提示撤回和盲人行走须另行核验。"}
    sources = [
        ("D_physical", CAPTURES/"D_20261201_162948_e45f6ae4.tar.gz"),
        ("D_candidate_replay", CAPTURES/"dev_tracks/hin_frozen_D"),
        ("V_physical", CAPTURES/"V_20261201_163903_45b394eb.tar.gz"),
    ]
    d_times = None
    for key,path in sources:
        records, manifest = load_source(key,path)
        expected = "physical_capture" if key.endswith("physical") else "recorded_arrivals"
        if manifest["timing_source"] != expected:
            raise ValueError(f"{key} 来源不符")
        if key.startswith("D"):
            times = [r["sensor_ns"] for r in records]
            if d_times is not None and times != d_times:
                raise ValueError("D 现场与回放帧不一致")
            d_times = times
            intervals = d_labels
            reference = D_REF
            if key == "D_candidate_replay":
                published = json.loads(D_REF.with_name("D盒端改前改后.json").read_bytes())
                if manifest["travel_sha256"] != published["after"]["run"]["travel_sha256"]:
                    raise ValueError("D 复算日志与已发布候选记录不符")
        else:
            intervals = list(v_labels["intervals"])
            # V 标注的遮挡按该采集首帧起算，是双目多次遮住又松开的一整个区间。
            for part in v_labels["extra_scenarios"]:
                if part["kind"] == "lost":
                    lo,hi = [records[0]["sensor_ns"]+round(t*1.e9) for t in part["sensor_s"]]
                    intervals.append({**part,"start_ns":lo,"end_ns":hi,"name":"intermittent_binocular_cover"})
            reference = V_REF
        margin = v_labels["side_to_sensor"]["boundary_sensitivity_s"] if key == "V_physical" else None
        report[key] = {**audit(records, intervals, manifest, margin), "source":path.relative_to(ROOT).as_posix(),
                       "reference":reference.relative_to(ROOT).as_posix(),
                       "reference_sha256":hashlib.sha256(reference.read_bytes()).hexdigest()}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
