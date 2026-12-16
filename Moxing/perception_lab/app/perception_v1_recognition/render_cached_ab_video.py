"""用原片和已缓存候选制作编号A/B短片；不调用模型。"""
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/perception_v1_recognition"
VIDEO = ROOT / "data/xiamen_capture_incoming/development_next/phone_originals_20261106/VID_20261106_151210.mp4"
CACHE = ROOT / "results/object_feed_video_v1/observations.jsonl"
TRACE = OUT / "candidate_trace_v2.jsonl"
FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 24)
SMALL_FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 19)
SIZE = (1920, 600)
TARGET_IDS = {1, 2, 3, 5, 7}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_half(image, row, trace_by_key, mode):
    canvas = cv2.resize(image, (960, 540))
    for index, candidate in enumerate(row["candidates"]):
        old_id = candidate["track_id"]
        shown_id = old_id if mode == "A" else trace_by_key[(row["tick"], index)]["B_id"]
        color = (15, 205, 80) if old_id in TARGET_IDS else (30, 170, 250)
        if row["tick"] == 88:
            color = (40, 65, 255)
        for polygon in candidate["contours"]:
            points = np.array([[round(x * .5), round(y * .5)] for x, y in polygon], dtype=np.int32)
            if len(points) >= 3:
                cv2.polylines(canvas, [points], True, color, 2)
        x1, y1, x2, y2 = candidate["xyxy"]
        cv2.rectangle(canvas, (round(x1 * .5), round(y1 * .5)), (round(x2 * .5), round(y2 * .5)), color, 1)
        cv2.putText(canvas, f'chair #{shown_id}', (round(x1 * .5), max(20, round(y1 * .5) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, f'chair #{shown_id}', (round(x1 * .5), max(20, round(y1 * .5) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2, cv2.LINE_AA)
    return canvas


def render_frame(image, row, trace_by_key):
    left = draw_half(image, row, trace_by_key, "A")
    right = draw_half(image, row, trace_by_key, "B")
    canvas = np.zeros((600, 1920, 3), dtype=np.uint8)
    canvas[:60] = (32, 39, 43)
    canvas[60:, :960] = left
    canvas[60:, 960:] = right
    canvas[60:, 959:961] = (240, 240, 240)
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    pen = ImageDraw.Draw(pil)
    pen.text((16, 11), "A 原缓存编号", font=FONT, fill=(255, 255, 255))
    pen.text((976, 11), "B 单次漏帧接回（开发候选，未采用）", font=FONT, fill=(255, 255, 255))
    pen.text((480, 17), f'tick {row["tick"]}   {row["source_pts_s"]:.3f}s', font=SMALL_FONT, fill=(210, 220, 225))
    if row["tick"] == 41:
        pen.text((985, 73), "唯一接回：原ID3 → ID2", font=SMALL_FONT, fill=(255, 245, 80), stroke_width=2, stroke_fill=(0, 0, 0))
    elif row["tick"] == 88:
        pen.text((985, 73), "空调误报仍在：ID10", font=SMALL_FONT, fill=(255, 245, 80), stroke_width=2, stroke_fill=(0, 0, 0))
    elif len(row["candidates"]) == 0:
        pen.text((985, 73), "本帧无候选，不显示旧框", font=SMALL_FONT, fill=(255, 245, 80), stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def main():
    contract = OUT / "ab_video_contract.json"
    if not contract.is_file():
        raise FileNotFoundError("先冻结A/B视频合同")
    rows = [json.loads(line) for line in CACHE.read_text(encoding="utf-8").splitlines()]
    traces = [json.loads(line) for line in TRACE.read_text(encoding="utf-8").splitlines()]
    trace_by_key = {(r["tick"], r["candidate_index"]): r for r in traces}
    assert len(rows) == 64 and len(traces) == 54
    assert all((row["tick"], index) in trace_by_key for row in rows for index in range(len(row["candidates"])))
    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise RuntimeError("无法读取原片")
    output = OUT / "N06V02_cached_ID_AB.mp4"
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", "5", "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    encoder = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    next_source_index = 0
    snapshots = []
    alignments = []
    try:
        for row in rows:
            while next_source_index <= row["source_frame"]:
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f'源片在帧 {next_source_index} 提前结束')
                pts_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                next_source_index += 1
            if abs(pts_s - row["source_pts_s"]) > .003:
                raise RuntimeError(f'缓存与原片时间不符 tick {row["tick"]}: {pts_s}')
            rendered = render_frame(image, row, trace_by_key)
            assert rendered.shape == (SIZE[1], SIZE[0], 3)
            encoder.stdin.write(rendered.tobytes())
            if row["tick"] in {39, 40, 41, 63, 79, 80, 88}:
                snapshots.append((row["tick"], rendered.copy()))
            alignments.append({"tick": row["tick"], "source_frame": row["source_frame"],
                               "pts_s": pts_s, "A_candidates": len(row["candidates"]),
                               "B_candidates": sum((row["tick"], i) in trace_by_key for i in range(len(row["candidates"])))})
    finally:
        capture.release()
        if encoder.stdin:
            encoder.stdin.close()
        stderr = encoder.stderr.read().decode(errors="replace") if encoder.stderr else ""
        code = encoder.wait()
        if code != 0:
            raise RuntimeError(f'ffmpeg失败 {code}: {stderr[-1000:]}')
    sheet = np.concatenate([cv2.resize(frame, (960, 300)) for _, frame in snapshots], axis=0)
    cv2.imwrite(str(OUT / "N06V02_cached_ID_AB_keyframes.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 93])
    result = {"contract_sha256": sha(contract), "video_source_sha256": sha(VIDEO),
              "cache_sha256": sha(CACHE), "trace_sha256": sha(TRACE), "output_sha256": sha(output),
              "output": str(output.relative_to(ROOT)).replace("\\", "/"),
              "frames": len(alignments), "fps": 5, "duration_s": len(alignments) / 5,
              "all_candidate_counts_identical": all(r["A_candidates"] == r["B_candidates"] for r in alignments),
              "geometry": "同一缓存对象、框、轮廓在左右重复绘制；仅编号文本不同",
              "model_forwards": 0, "adoption": "未采用开发候选", "alignments": alignments}
    (OUT / "ab_video_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: value for k, value in result.items() if k != "alignments"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
