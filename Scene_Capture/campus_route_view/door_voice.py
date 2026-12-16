"""C102 试听复用小鹿正式读字音色。发布时只读校验通过的本地缓存。"""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import unicodedata
import wave


ROOT = Path(__file__).resolve().parents[2]
ONLINE = ROOT / "A_Eyes_Online"
sys.path.insert(0, str(ONLINE / "Main_Control/a_eyes_online"))
from config import MODEL, session_config
from voice_prompts import RATE, VOICE

CACHE = ROOT / "Scene_Capture/evidence/campus_door_sign_20261202/龙安灵心语音"
REFERENCE = ONLINE / "runtime-assets/models/local_voice/manifest.json"
DIGITS = str.maketrans("0123456789", "零一二三四五六七八九")


def signature(data):
    return hashlib.sha256(data).hexdigest()


def check_profile():
    official = json.loads(REFERENCE.read_bytes())
    required = (MODEL, VOICE, RATE, "pcm_s16le_mono")
    if tuple(official[k] for k in ("model", "voice", "sample_rate", "format")) != required:
        raise ValueError("小鹿声库与当前会话配置不一致")
    return dict(model=MODEL, voice=VOICE, sample_rate=RATE, format=required[-1])


def spoken_form(text):
    return re.sub(r"([A-Z])([0-9]{3})", lambda m: m[1] + " " + m[2].translate(DIGITS), text)


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold().translate(DIGITS).replace("〇", "零")
    return "".join(c for c in text if c.isalnum())


def checked_pcm(item, phrase, pcm):
    if (item.get("model") != MODEL or item.get("voice") != VOICE
            or item["text"] != phrase or normalized(item["transcript"]) != normalized(spoken_form(phrase))
            or item["sha256"] != signature(pcm) or len(pcm) % 2 or len(pcm) < RATE // 2 or not any(pcm)):
        raise ValueError("门牌短句的转写或音频指纹未通过核对")
    return pcm


def read_bank(phrases, folder=CACHE):
    profile = check_profile()
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if any(manifest.get(k) != v for k, v in profile.items()):
        raise ValueError("试听缓存与小鹿读字音色不一致")
    by_text = {entry["text"]: entry for entry in manifest["clips"].values()}
    audio = {}
    for phrase in dict.fromkeys(phrases):
        item = by_text[phrase]
        pcm = checked_pcm(item, phrase, (folder / (item["sha256"] + ".pcm")).read_bytes())
        stream = io.BytesIO()
        with wave.open(stream, "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        audio[phrase] = "data:audio/wav;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
    return audio, profile


def render_one(endpoint, key, text):
    import websocket

    spoken = spoken_form(text)
    cfg = session_config()
    cfg.update(temperature=.1, turn_detection=None,
               instructions="你是播音员。请逐字朗读以下文字，保持自然普通话，不加称呼、说明或引号：" + spoken)
    cfg.pop("input_audio_transcription", None)
    try:
        ws = websocket.create_connection(endpoint, header=["Authorization: Bearer " + key],
                                         timeout=12, redirect_limit=0)
    except (OSError, websocket.WebSocketException) as error:
        raise ConnectionError("千问合成连接失败：" + type(error).__name__) from None
    deadline = time.monotonic() + 45

    def receive():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("合成响应超时")
        ws.settimeout(min(remaining, 15))
        event = json.loads(ws.recv())
        if event.get("type") == "error":
            raise RuntimeError("千问拒绝合成：" + str(event.get("error", {}).get("code", "unknown")))
        return event

    def wait(kind):
        while True:
            event = receive()
            if event["type"] == kind:
                return event

    try:
        created = wait("session.created")["session"]
        ws.send(json.dumps({"type": "session.update", "session": cfg}, ensure_ascii=False))
        applied = wait("session.updated")["session"]
        effective = applied.get("audio", {}).get("output", {})
        actual_voice = effective.get("voice") or applied.get("voice")
        actual_model = applied.get("model") or created.get("model")
        if actual_voice != VOICE or actual_model != MODEL:
            raise ValueError(f"服务回执未确认指定模型和音色：{actual_model}, {actual_voice}")
        ws.send(json.dumps({"type": "conversation.item.create", "item": {"type": "message", "role": "user",
                           "content": [{"type": "input_text", "text": "请念：" + spoken}]}}, ensure_ascii=False))
        ws.send(json.dumps({"type": "response.create"}))
        pcm = bytearray()
        transcript = ""
        while True:
            event = receive()
            if event["type"] == "response.audio.delta":
                pcm.extend(base64.b64decode(event["delta"], validate=True))
            elif event["type"] == "response.audio_transcript.done":
                transcript = event["transcript"]
            elif event["type"] == "response.done":
                response = event["response"]
                if response.get("status") != "completed":
                    raise RuntimeError("语音生成未完整结束")
                break
        item = dict(text=text, spoken_text=spoken, transcript=transcript, model=actual_model,
                    voice=actual_voice, response_id=response["id"], sha256=signature(pcm),
                    ms=round(1000 * len(pcm) / (RATE * 2)))
        if normalized(transcript) != normalized(spoken):
            raise ValueError(f"朗读文本不一致：{transcript!r}")
        return item, checked_pcm(item, text, bytes(pcm))
    finally:
        ws.close()


def prepare_bank(phrases, folder=CACHE):
    profile = check_profile()
    unique = list(dict.fromkeys(phrases))
    existing = folder / "manifest.json"
    saved = json.loads(existing.read_bytes()) if existing.is_file() else {}
    by_text = {e["text"]: e for e in saved.get("clips", {}).values()}
    replies = {}
    if all(saved.get(k) == v for k,v in profile.items()):
        for phrase in unique:
            if phrase in by_text:
                item = by_text[phrase]
                pcm = (folder / (item["sha256"] + ".pcm")).read_bytes()
                replies[phrase] = (item, checked_pcm(item, phrase, pcm))
    missing = [phrase for phrase in unique if phrase not in replies]
    if missing:
        space = os.environ.get("DASHSCOPE_WORKSPACE_ID", "")
        key = os.environ.get("DASHSCOPE_API_KEY", "")
        if not re.fullmatch(r"[A-Za-z0-9-]{1,100}", space) or not key.strip():
            raise ValueError("缺少项目现有的百炼语音配置")
        endpoint = f"wss://{space}.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?model={MODEL}"
        with ThreadPoolExecutor(max_workers=2) as pool:
            replies.update(zip(missing, pool.map(lambda text: render_one(endpoint, key, text), missing)))
    folder.mkdir(parents=True, exist_ok=True)
    clips = {}
    for i, phrase in enumerate(unique, 1):
        item, raw = replies[phrase]
        path = folder / (item["sha256"] + ".pcm")
        path.write_bytes(raw)
        clips[f"phrase_{i}"] = item
    manifest = dict(**profile, reference_manifest_sha256=signature(REFERENCE.read_bytes()), clips=clips)
    pending = folder / "manifest.json.tmp"
    pending.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(folder / "manifest.json")
