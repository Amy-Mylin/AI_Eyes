"""真实掩膜轮廓与大点列核读取克隆等价、隔离、时效和耗时。"""

import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
import cv2
from object_feed_v1 import ObjectFeed
from fast_object_feed_v1 import FastObjectFeed

MASK = ROOT / "results/nx_v1_trace_20261110/pc_same_png_mask/mask_0.png"


class Clock:
    now = 1_000_000_000

    def __call__(self):
        return self.now


def candidate(contours):
    return {"class_id": 821, "name": "chair", "confidence": 0.5009059906005859,
            "xyxy": [1056.53, 217.81, 1179.36, 425.53], "contours": contours}


def check_case(label, contours):
    clock = Clock()
    feeds = [ObjectFeed(clock_ns=clock), FastObjectFeed(clock_ns=clock)]
    for feed in feeds:
        feed.begin_run(label)
        feed.publish(label, 217, 7.2313666667, (1080, 1920), clock.now,
                     [candidate(contours)], selection={"nested": {"labels": [821, 741]}})
    base, fast = (feed.read() for feed in feeds)
    assert base == fast and base.frame.candidates[0]["contours"] == fast.frame.candidates[0]["contours"]
    ring_count = len(base.frame.candidates[0]["contours"])
    point_count = sum(len(ring) for ring in base.frame.candidates[0]["contours"])
    fast.frame.candidates[0]["track_id"] = -1
    fast.frame.selection["nested"]["labels"].append(-1)
    try:
        fast.frame.candidates[0]["contours"][0][0][0] = -1
    except TypeError:
        pass
    else:
        raise AssertionError("轮廓点可被消费者改写")
    assert feeds[1].read().frame.candidates[0]["track_id"] != -1
    assert feeds[1].read().frame.selection["nested"]["labels"] == [821, 741]
    times = []
    for feed in feeds:
        samples = []
        for _ in range(20):
            started = time.perf_counter_ns()
            feed.read()
            samples.append((time.perf_counter_ns() - started) / 1e6)
        times.append(statistics.median(samples))
    clock.now += 301_000_000
    stale = [feed.read() for feed in feeds]
    assert stale[0] == stale[1] and not stale[0].available and stale[0].frame is None
    for feed in feeds:
        feed.finish(label, "completed", "source_end")
    terminal = [feed.read() for feed in feeds]
    assert terminal[0] == terminal[1] and terminal[0].frame is None
    return {"label": label, "rings": ring_count, "points": point_count,
            "base_read_median_ms": times[0], "fast_read_median_ms": times[1],
            "snapshot_equal": True, "consumer_mutation_isolated": True,
            "stale_equal": True, "terminal_equal": True}


def main():
    mask = cv2.imread(str(MASK), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError("固定真实掩膜缺失")
    rings, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    true_contours = [ring[:, 0, :].astype(int).tolist() for ring in rings if len(ring) >= 3]
    if not true_contours:
        raise RuntimeError("真实掩膜无轮廓")
    real = check_case("real_mask", true_contours)
    many = [ring for _ in range(13) for ring in true_contours]
    stress = check_case("repeated_real_rings_stress_only", many)
    print(json.dumps({"status": "passed", "real": real, "stress": stress,
                      "stress_boundary": "点列重复仅作复制开销压力测试，不是新视觉数据"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
