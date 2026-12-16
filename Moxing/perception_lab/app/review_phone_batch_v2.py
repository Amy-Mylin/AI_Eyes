"""接收质检：完整解码、少量缩略图与元数据；不抽训练帧、不运行模型。"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess

import cv2
from PIL import Image, ImageDraw, ImageOps

from annotation_pilot_v1 import font

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def inspect(record, index, out, prefix="N04V", capture_round="unconfirmed"):
    path = ROOT / record["destination"]
    video = next(s for s in record["container_metadata"]["streams"] if s["codec_type"] == "video")
    duration = float(record["container_metadata"]["format"]["duration"])
    ident = f"{prefix}{index:02}"
    command = [shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode",
               "-threads", "2", "-i", str(path), "-map", "0:v:0", "-an", "-progress", "pipe:1",
               "-nostats", "-f", "null", "-"]
    check = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    (out / f"{ident}_decode.log").write_text(check.stderr + "\n" + check.stdout, encoding="utf-8")
    progress = dict(line.split("=", 1) for line in check.stdout.splitlines() if "=" in line)
    if check.returncode or progress.get("progress") != "end":
        raise RuntimeError(f"{ident}完整解码失败，见日志")
    cap = cv2.VideoCapture(str(path))
    samples = []
    sheet = Image.new("RGB", (1280, 804), "#f0f3f7")
    draw = ImageDraw.Draw(sheet)
    try:
        assert cap.isOpened()
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        for j, fraction in enumerate([.08, .35, .65, .92]):
            seconds = min(max(.1, duration * fraction), max(.1, duration - .15))
            cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
            ok, image = cap.read()
            if not ok:
                raise RuntimeError(f"{ident}缩略图解码失败：{seconds}")
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            thumbnail = ImageOps.contain(rgb, (624, 350))
            x, y = (j % 2) * 640, (j // 2) * 402
            draw.text((x + 10, y + 8), f"{ident}  请求{seconds:.1f}s / 解码{pts:.2f}s", font=font(17), fill="#172033")
            sheet.paste(thumbnail, (x + (640 - thumbnail.width) // 2, y + 42))
            samples.append({"requested_seconds": seconds, "opencv_reported_pts_seconds": pts,
                            "decoded_wh": [image.shape[1], image.shape[0]],
                            "timestamp_scope": "接收缩略图定位，不作为严格帧同步或事件时刻依据"})
    finally:
        cap.release()
    sheet.save(out / f"{ident}_contact.jpg", quality=90)
    return {"id": ident, "name": record["name"], "path": record["destination"],
            "sha256": record["sha256"], "bytes": record["source_bytes"],
            "duration_seconds": duration, "encoded_wh": [video["width"], video["height"]],
            "codec": video["codec_name"], "avg_frame_rate": video["avg_frame_rate"],
            "declared_frames": video.get("nb_frames"), "decoded_frames": int(progress["frame"]),
            "full_decode_passed": True, "samples": samples,
            "scene_review": "pending", "split": "intake_only_unassigned",
            "capture_round": capture_round, "training_allowed": False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--date", required=True)
    args = p.parse_args()
    manifest = json.loads((ROOT / "results" / f"phone_import_{args.date}" / "transfer_manifest.json").read_text(encoding="utf-8"))
    if not manifest["complete"]:
        raise RuntimeError("先完成全部传输和摘要检查")
    out = ROOT / "results" / f"capture_intake_{args.date}"
    out.mkdir(exist_ok=True)
    if (out / "intake.json").exists():
        raise FileExistsError("已质检过，不重复完整解码")
    cv2.setNumThreads(1)
    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(inspect, r, i, out, f"N{args.date[-2:]}V", "unconfirmed") for i, r in enumerate(manifest["records"], 1)]
        for job in as_completed(jobs):
            row = job.result()
            rows.append(row)
            print(json.dumps({"checked": len(rows), "of": len(jobs), "id": row["id"],
                              "duration_seconds": round(row["duration_seconds"], 2), "decode_passed": True}), flush=True)
    rows.sort(key=lambda r: r["id"])
    save(out / "intake.json", {"items": rows, "source_video_count": len(rows),
         "total_bytes": sum(r["bytes"] for r in rows), "total_duration_seconds": sum(r["duration_seconds"] for r in rows),
         "same_capture_round_user_confirmed": manifest.get("same_capture_round_user_confirmed"), "model_forwards": 0, "training_steps": 0,
         "preview_scope": "接收质检，不是训练抽帧或模型挑选", "all_splits_unassigned": True})
    cards = []
    for row in rows:
        url = "../../" + row["path"]
        cards.append(f"<section id='{row['id']}'><h2>{row['id']} · {html.escape(row['name'])}</h2>"
                     f"<p>{row['duration_seconds']:.1f}秒 · {row['encoded_wh'][0]}×{row['encoded_wh'][1]} · "
                     f"{row['avg_frame_rate']}fps · 完整解码{row['decoded_frames']}帧通过 · <a href='{url}'>原视频</a></p>"
                     f"<img loading='lazy' src='{row['id']}_contact.jpg'></section>")
    page = """<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>手机原片接收质检</title>
<style>body{max-width:1320px;margin:24px auto;padding:0 18px;font:17px/1.7 system-ui;color:#172033;background:#f4f6f9}section{padding:18px;background:white;margin:20px 0}img{max-width:100%}.note{background:#fff0cc;padding:16px}</style>
<h1>手机原片接收质检</h1><p class='note'>手机原件保留，电脑副本逐文件SHA-256一致。拍摄场地和完整批次待确认。下面是接收缩略图，尚未分配训练/评估用途；没有模型推理或训练。</p>""" + f"<p>文件日期：{html.escape(args.date)}；共{len(rows)}段。</p>" + "".join(cards) + "<p><a href='intake.json'>原始元数据与解码结果</a></p></html>"
    (out / "index.html").write_text(page, encoding="utf-8")
    save(out / "generation.json", {"script": str(Path(__file__).relative_to(ROOT)),
         "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "new_model_forwards": 0, "new_training_steps": 0})


if __name__ == "__main__":
    main()
