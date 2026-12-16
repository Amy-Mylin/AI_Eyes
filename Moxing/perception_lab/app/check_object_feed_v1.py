"""重放已有候选框并定向验证物体接口的关联、时效与终态。"""
from pathlib import Path
import json

from object_feed_v1 import ObjectFeed

ROOT = Path(__file__).resolve().parents[1]
HW = (1080, 1920)


class Clock:
    now = 1_000_000_000

    def __call__(self):
        return self.now


def chair(box, contours=()):
    return dict(class_id=821, name="chair", confidence=.8, xyxy=box, contours=contours)


def publish(feed, clock, frame, pts, candidates, run="test"):
    feed.publish(run, frame, pts, HW, clock.now, candidates, selection={"source": "check"})
    view = feed.read()
    assert view.available and view.frame.frame_id == frame
    assert len(view.frame.candidates) == len(candidates)
    return view.frame.candidates


def check_cached_video():
    source = ROOT / "results/obstacle_event_replay_v1/observations.jsonl"
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    clock = Clock()
    feed = ObjectFeed(clock_ns=clock)
    feed.begin_run("test")
    multiple_frames = 0
    identities = {}
    for row in rows:
        clock.now = 1_000_000_000 + round(row["pts"] * 1e9)
        candidates = [
            dict(class_id=item["class_id"], name="chair", confidence=item["confidence"],
                 xyxy=[value * scale for value, scale in zip(item["xyxy_norm"], (1920, 1080, 1920, 1080))],
                 contours=[])
            for item in row["detections"]
        ]
        result = publish(feed, clock, row["source_frame"], row["pts"], candidates)
        assert len(set(item["track_id"] for item in result)) == len(result)
        assert all(item["geometry_status"] == "box_only" for item in result)
        multiple_frames += len(result) > 1
        if row["tick"] in (108, 119):
            selected = result[row["chosen"]]
            identities[row["tick"]] = selected["track_id"]
            if row["tick"] == 119:
                assert selected["association"] == "new" and selected["confirmation"] == "tentative"
    assert identities[108] != identities[119] and multiple_frames == 14
    feed.finish("test", "completed", "source_end")
    assert feed.read().frame is None and feed.read().state == "completed"
    return {"frames": len(rows), "multi_candidate_frames": multiple_frames,
            "last_chair_id": identities[108], "background_candidate_id": identities[119]}


def check_interface():
    clock = Clock()
    feed = ObjectFeed(clock_ns=clock)
    feed.begin_run("test")
    left = chair((100, 200, 150, 280), [[(101, 201), (149, 201), (149, 279)]])
    right = chair((180, 200, 230, 280))
    first = publish(feed, clock, 0, 0., [left, right])
    assert first[0]["confirmation"] == "tentative" and first[0]["contours"][0][0] == (101, 201)
    first[0]["track_id"] = -1
    assert feed.read().frame.candidates[0]["track_id"] == 1
    clock.now += 200_000_000
    swapped = publish(feed, clock, 1, .2, [right, left])
    assert [item["track_id"] for item in swapped] == [2, 1]
    clock.now += 200_000_000
    third = publish(feed, clock, 2, .4, [right, left])
    assert all(item["confirmation"] == "confirmed" for item in third)
    clock.now += 200_000_000
    bridge = publish(feed, clock, 3, .6, [chair((105, 200, 225, 280))])
    assert bridge[0]["association"] == "ambiguous" and bridge[0]["track_id"] not in (1, 2)
    clock.now += 300_000_000
    assert feed.read().available
    clock.now += 1
    stale = feed.read()
    assert stale.state == "stale" and stale.frame is None and not stale.available
    assert publish(feed, clock, 4, .8, []) == ()
    assert feed.read().available
    assert publish(feed, clock, 5, 1., [left])[0]["association"] == "new"
    assert publish(feed, clock, 6, .9, [left])[0]["association"] == "new"
    assert publish(feed, clock, 7, 2., [left])[0]["association"] == "new"

    for terminal in ("completed", "stopped", "error"):
        feed.begin_run(terminal)
        publish(feed, clock, 0, 0., [left], run=terminal)
        feed.finish(terminal, terminal, "test_terminal")
        assert feed.read().state == terminal and feed.read().frame is None
        try:
            publish(feed, clock, 1, .2, [left], run=terminal)
        except ValueError:
            pass
        else:
            raise AssertionError("终态后接受了迟到结果")
    feed.begin_run("next")
    publish(feed, clock, 0, 0., [left], run="next")
    feed.finish("completed", "completed", "late_terminal")
    assert feed.read().available
    try:
        feed.publish("next", 1, .2, HW, clock.now,
                     [chair((1, 1, 9, 9), [[(-1, 3)]])], selection={})
    except ValueError:
        assert feed.read().state == "error" and feed.read().frame is None
    else:
        raise AssertionError("越界轮廓被接受")


if __name__ == "__main__":
    check_interface()
    print(json.dumps({"cached": check_cached_video(), "deterministic_interface_checks": "passed"},
                     ensure_ascii=False, indent=2))
