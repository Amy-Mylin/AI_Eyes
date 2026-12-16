"""N06V02 真模型缓存及同源原图，离线生成大屏 v1 负载并调用实际 TS 校验。"""

import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import sys
import time

import cv2

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
PROJECT = ROOT.parents[1]
OUT = ROOT / "results/perception_v1_transport"
VIEW = PROJECT / "AI_Visualization/View_Code"
sys.path.insert(0, str(APP))

from object_feed_v1 import ObjectFeed
from perception_v1_transport.display_v1 import SourceImage, build_display_v1
from perception_v1_transport.transport import SnapshotReader, SnapshotServer


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rejected(snapshot, source, **kwargs):
    try:
        build_display_v1(snapshot, source, **kwargs)
    except ValueError as exc:
        return str(exc)
    raise AssertionError("本应拒绝的展示负载被生成")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    contract = json.loads((ROOT / "results/object_feed_video_v1/contract.json").read_text(encoding="utf-8"))
    observations = ROOT / "results/object_feed_video_v1/observations.jsonl"
    source_path = ROOT / contract["source"]
    if sha256(source_path) != contract["source_sha256"]:
        raise RuntimeError("源录像 SHA 不符")
    row = next(json.loads(line) for line in observations.read_text(encoding="utf-8").splitlines()
               if json.loads(line)["tick"] == 34)
    capture = cv2.VideoCapture(str(source_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, row["source_frame"])
    ok, pixels = capture.read()
    source_pts_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
    actual_source_frame = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
    capture.release()
    if (not ok or actual_source_frame != row["source_frame"]
            or pixels.shape[:2] != (1080, 1920)
            or abs(source_pts_s - row["source_pts_s"]) > 0.001):
        raise RuntimeError("同源原图帧号、PTS 或尺寸不符")
    encoded, jpeg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not encoded:
        raise RuntimeError("同源原图无法编码为 JPEG")
    run_id = "N06V02-display-" + secrets.token_hex(5)
    feed = ObjectFeed()
    server = SnapshotServer(feed)
    try:
        server.begin_run(run_id)
        candidates = [{key: item[key] for key in ("class_id", "name", "confidence", "xyxy", "contours")}
                      for item in row["candidates"]]
        feed.publish(run_id, row["source_frame"], row["source_pts_s"], (1080, 1920),
                     time.monotonic_ns(), candidates, selection=row["selection"])
        reader = SnapshotReader(server.address)
        snapshot = reader.read()
        if not snapshot["available"]:
            raise RuntimeError(f"感知快照不可用：{snapshot['state']}/{snapshot['reason']}")
        image = SourceImage(run_id, actual_source_frame, source_pts_s,
                            pixels.shape[:2], jpeg.tobytes())
        session_id = "N06V02_display_test_" + secrets.token_hex(5)
        task_id = "vision_replay_" + secrets.token_hex(5)
        params = dict(session_id=session_id, task_id=task_id, source_id="perception_test",
                      frame_seq=1, event_seq=2, display_allowed=True)
        payloads = build_display_v1(snapshot, image, **params)
        mismatch = SourceImage(run_id, actual_source_frame + 1, source_pts_s,
                               pixels.shape[:2], jpeg.tobytes())
        mismatch_reason = rejected(snapshot, mismatch, **params)
        missing_image_reason = rejected(snapshot, None, **params)
        expired = dict(snapshot, valid_until_monotonic_ns=0)
        expired_reason = rejected(expired, image, **params)
        feed.finish(run_id, "completed", "fixture_done")
        unavailable_reason = rejected(reader.read(), image, **params)
    finally:
        server.close()
    bundle = dict(session=dict(sessionId=session_id, label="N06V02 local replay", mode="test"),
                  task=dict(version=1, sessionId=session_id, sourceId="perception_test", seq=1,
                            at=payloads["frame"]["at"], type="task",
                            data=dict(taskId=task_id, mode="vision", status="active",
                                      executor="PC fixture replay", title="N06V02 视觉候选校验")),
                  **payloads)
    payload_path = OUT / "display_v1_payloads.json"
    payload_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    validator = Path(__file__).with_name("verify_display_v1.ts")
    tsx = VIEW / "node_modules/.bin/tsx.cmd"
    checked = subprocess.run([str(tsx), str(validator), str(payload_path)], cwd=VIEW,
                             capture_output=True, text=True, encoding="utf-8", timeout=20)
    if checked.returncode:
        raise RuntimeError(f"实际 TS 校验失败：{checked.stdout}\n{checked.stderr}")
    ts_result = json.loads(checked.stdout)
    result = dict(status="passed", source_id="N06V02", source_sha256=contract["source_sha256"],
                  observations_sha256=sha256(observations), source_frame=actual_source_frame,
                  source_pts_s=source_pts_s, image_hw=list(pixels.shape[:2]),
                  run_id=run_id, frame_id=payloads["frame"]["frameId"],
                  original_contour_points=sum(len(ring) for c in snapshot["frame"]["candidates"]
                                              for ring in c["contours"]),
                  display_polygon_points=[len(o.get("polygon", [])) for o in payloads["perception"]["data"]["objects"]],
                  jpeg_bytes=len(image.jpeg), payload_file=str(payload_path),
                  rejected_mismatched_frame=mismatch_reason,
                  rejected_missing_image=missing_image_reason,
                  rejected_expired=expired_reason,
                  rejected_terminal=unavailable_reason, ts_validation=ts_result,
                  model_rerun=False, dashboard_service_started=False)
    (OUT / "display_v1_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                                       encoding="utf-8")
    print(json.dumps(dict(status="passed", output=str(OUT / "display_v1_verification.json")),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
