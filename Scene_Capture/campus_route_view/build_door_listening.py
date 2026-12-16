"""把门牌回放的真实观察结果制成可离线、坐着试听的单页。构建时只向文件合成声音。"""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from door_sign_observer import feedback, read_video_frame
from door_voice import prepare_bank, read_bank
from verify_door_sign_observer import VIDEOS, apply_frame_condition


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORT = HERE.parent / "evidence/campus_door_sign_20261202/门牌观察复验.json"
OUTPUT = ROOT / "Big_idea/离线地图包/厦软全校底图-v0.1/C102门牌原地试听.html"
INTRO = "门牌回放，目标 C102。"
# 原音自带起音与收尾余量，再留半秒，让相邻两次观察听得出分界。
BETWEEN_CASES_MS = 500


def listening_cases(samples):
    # 固定取样场景，房号和语音均由该帧的实际输出决定。
    clip = "C栋一楼经楼梯至D栋二楼.mp4"
    for time, condition in [(36.5, "original"), (36.5, "masked_plate"),
                            (61.5, "original"), (24.0, "original")]:
        sample = next((s for s in samples if (s["clip"], s["time_s"], s["condition"]) == (clip, time, condition)), None)
        if sample is None:
            raise ValueError(f"缺少试听素材：{clip} {time} 秒 {condition}")
        yield sample


def paced_audio(bank):
    """只裁首尾低能量余量，原声里的房号、声调和句内停顿逐采样保留。"""
    audio = {}
    for phrase, url in bank.items():
        with wave.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as source:
            rate = source.getframerate()
            raw = source.readframes(source.getnframes())
        samples = np.frombuffer(raw, dtype="<i2")
        window = rate // 100
        padded = np.pad(samples, (0, (-len(samples)) % window)).astype(np.float64)
        rms = np.sqrt(np.mean(padded.reshape(-1, window) ** 2, axis=1))
        active = np.flatnonzero(rms > 32768 * 10 ** (-60 / 20))
        if not active.size:
            raise ValueError(f"短句缺少可听语音：{phrase}")
        start = max(0, active[0] * window - rate * 40 // 1000)
        end = min(len(samples), (active[-1] + 1) * window + rate * 100 // 1000)
        stream = io.BytesIO()
        with wave.open(stream, "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(samples[start:end].tobytes())
        audio[phrase] = "data:audio/wav;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
    return audio


def write_listening_track(audio, playlist, output):
    """保留同样的语句和先后顺序，另供手机自带播放器坐着试听。"""
    stream = io.BytesIO()
    with wave.open(stream, "wb") as target:
        format_used = None
        for index, phrase in enumerate(playlist):
            data = base64.b64decode(audio[phrase].split(",", 1)[1])
            with wave.open(io.BytesIO(data)) as source:
                fmt = source.getnchannels(), source.getsampwidth(), source.getframerate()
                if format_used is None:
                    target.setparams((*fmt, 0, "NONE", "not compressed"))
                    format_used = fmt
                if format_used != fmt:
                    raise ValueError("语音采样格式不一致")
                if index:
                    target.writeframes(bytes((fmt[2] * BETWEEN_CASES_MS // 1000) * fmt[0] * fmt[1]))
                target.writeframes(source.readframes(source.getnframes()))
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        pending = Path(folder) / output.name
        subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "wav",
                        "-i", "pipe:0", "-c:a", "libmp3lame", "-b:a", "64k", str(pending)],
                       input=stream.getvalue(), check=True)
        pending.replace(output)


def write_frame_review(selected, cases, audio, hashes, output):
    """原测试帧配上离线生成的识读语音；帧时刻来自原片，停留时长仅用于试听。"""
    font = ImageFont.truetype("msyh.ttc", 24)
    caption_font = ImageFont.truetype("msyh.ttc", 19)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        work = Path(folder)
        clips = []
        for name in dict.fromkeys(s["clip"] for s in selected):
            if hashlib.sha256((VIDEOS / name).read_bytes()).hexdigest() != hashes[name]:
                raise ValueError("原片和识读报告的文件指纹不同")
        for idx, (sample, case) in enumerate(zip(selected, cases)):
            cap = cv2.VideoCapture(str(VIDEOS / sample["clip"]))
            try:
                frame = read_video_frame(cap, sample["time_s"])
            finally:
                cap.release()
            apply_frame_condition(frame, sample["condition"])
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            page = Image.new("RGB", (image.width, image.height + 96), "#18291f")
            page.paste(image)
            draw = ImageDraw.Draw(page)
            condition = "人工遮挡门牌" if sample["condition"] == "masked_plate" else "原始画面"
            caption = f"{idx + 1}/{len(cases)}　原片 {case['time']:g} 秒 · {condition} · 离线取帧与合成语音"
            draw.text((16, image.height + 8), caption, font=caption_font, fill="#c6dbcb")
            draw.text((16, image.height + 46), case["phrase"], font=font, fill="white")
            page.save(work / "frame.png")
            (work / "prompt.wav").write_bytes(base64.b64decode(audio[case["phrase"]].split(",", 1)[1]))
            part = f"part{idx}.mp4"
            pad = ["-af", f"apad=pad_dur={BETWEEN_CASES_MS / 1000}"] if idx + 1 < len(cases) else []
            subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                            "-loop", "1", "-framerate", "10", "-i", "frame.png", "-i", "prompt.wav",
                            "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
                            *pad, "-c:a", "aac", "-shortest", part], cwd=work, check=True)
            clips.append(f"file '{part}'")
        (work / "parts.txt").write_text("\n".join(clips) + "\n", encoding="ascii")
        subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "concat",
                        "-i", "parts.txt", "-c", "copy", "-movflags", "+faststart", "review.mp4"],
                       cwd=work, check=True)
        (work / "review.mp4").replace(output)


def build(report, output, prepare_voice=False):
    result = json.loads(report.read_text(encoding="utf-8"))
    selected = list(listening_cases(result["samples"]))
    cases = []
    for sample in selected:
        phrase = feedback(sample["observation"], "C102")
        note = "同一实拍帧人工遮住门牌，检查旧读数是否撤回。" if sample["condition"] == "masked_plate" else "原始实拍画面。"
        cases.append({"phrase": phrase, "source": Path(sample["clip"]).stem,
                      "time": sample["time_s"], "note": note})
    phrases = [case["phrase"] for case in cases]
    playlist = [INTRO, *phrases]
    if prepare_voice:
        prepare_bank(playlist)
    bank, profile = read_bank(playlist)
    audio = paced_audio(bank)
    payload = {"voice_profile": profile, "cases": cases, "audio": {phrase: audio[phrase] for phrase in phrases}}
    template = HERE.joinpath("door_listening.html").read_text(encoding="utf-8")
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        work = Path(folder)
        mp3 = work / output.with_suffix(".mp3").name
        video = work / "C102门牌取帧回放.mp4"
        page = work / output.name
        write_listening_track(audio, playlist, mp3)
        write_frame_review(selected, cases, audio, result["source_sha256"], video)
        page.write_text(template.replace("__DOOR_LISTENING_DATA__", encoded), encoding="utf-8")
        for asset in (mp3, video, page):
            asset.replace(output.parent / asset.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--prepare-voice", action="store_true", help="用当前小鹿配置在线预生成并核对固定短句")
    args = parser.parse_args()
    build(args.report, args.output, prepare_voice=args.prepare_voice)


if __name__ == "__main__":
    main()
