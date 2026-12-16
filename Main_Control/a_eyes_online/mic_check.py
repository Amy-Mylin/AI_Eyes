"""用户点试麦后在盒内核对收音，可选择关麦后在同一副耳机回听。"""
import asyncio
import json
import math
import time
from datetime import datetime
from uuid import uuid4

import numpy as np

from config import WORK
from conversation import ASR_MODEL, ASR_MODELS, resources
from local_speech import LocalSpeech
from media import MediaError, Player
from guidance_priority import listen_emergencies
from input_audio import MicrophoneFilter, listening_slice


def dbfs(amplitude):
    return round(20 * math.log10(max(1.0, amplitude) / 32768), 1)


async def play_comparison(media, notify, clips):
    stop = asyncio.Event()
    async def give_way(*_):
        stop.set()
    priority = asyncio.create_task(listen_emergencies(give_way))
    receipts = []
    try:
        await asyncio.sleep(0)
        for index, (name, pcm, rate) in enumerate(clips):
            if priority.done():
                priority.result()
            await media.guard()
            if stop.is_set():
                raise MediaError('回听已让出声音给紧急提示。')
            await notify(dict(type='mic_playing',part=name))
            player = Player(media.routes['Audio/Sink'],input_rate=rate)
            try:
                for offset in range(0,len(pcm),rate//5*2):
                    player.push(name,bytes(pcm[offset:offset+rate//5*2]))
                player.finish(name)
                async with asyncio.timeout(len(pcm)/(rate*2)+4):
                    while not (receipt:=player.poll()):
                        if priority.done():
                            priority.result()
                        if stop.is_set():
                            raise MediaError('回听已让出声音给紧急提示。')
                        await asyncio.sleep(.02)
                receipts.append(dict(part=name,bytes=receipt['bytes'],rate=rate,sink=receipt['sink']))
            finally:
                player.clear()
            if index + 1 < len(clips):
                await asyncio.sleep(.35)
    finally:
        priority.cancel()
        await asyncio.gather(priority,return_exceptions=True)
    return receipts


async def check_microphone(media, notify, *, playback=False, compare_input=False):
    recognizer, prompts = await asyncio.to_thread(resources)
    decoder = await asyncio.to_thread(LocalSpeech, recognizer, ASR_MODEL, ASR_MODELS/'silero_vad.onnx')
    levels, phrases, transcriptions = [], [], []
    recording = bytearray()
    cleaned_recording = bytearray()
    cleaner = MicrophoneFilter()
    seconds = 8 if playback else 10
    peak = samples = clipped = 0
    async def transcribe(block):
        for kind, value in await asyncio.to_thread(decoder.accept, block):
            if kind == 'final':
                phrases.append(value.text)
                transcriptions.append(dict(streaming=value.first_pass or value.text,final=value.text,
                                           finalization_ms=value.finalization_ms))
                await notify(dict(type='mic_words', text=value.text))
    try:
        await asyncio.wait_for(media.start(False), 8)
        stream = media.chunks(hold_output=playback)
        try:
            block = await asyncio.wait_for(anext(stream), 4)
            capture_started = datetime.now().astimezone().isoformat(timespec='milliseconds')
            start = time.monotonic()
            await notify(dict(type='mic_ready',playback=playback,compare_input=playback and compare_input))
            while time.monotonic() < start+seconds:
                x = np.frombuffer(block, '<i2').astype(np.float32)
                rms = dbfs(float(np.sqrt(np.mean(x*x))))
                levels.append(rms)
                peak = max(peak, float(np.max(np.abs(x))))
                clipped += int(np.count_nonzero(np.abs(x) >= 32760))
                samples += len(x)
                recording.extend(block)
                cleaned = cleaner.process(block)
                if playback and compare_input:
                    cleaned_recording.extend(cleaned)
                await notify(dict(type='mic_level', rms=rms, seconds=max(0,math.ceil(seconds-time.monotonic()+start))))
                await transcribe(cleaned)
                try:
                    block = await asyncio.wait_for(anext(stream),max(.001,start+seconds-time.monotonic()))
                except TimeoutError:
                    break
        finally:
            await stream.aclose()
            media.close_microphone()
        capture_ended = datetime.now().astimezone().isoformat(timespec='milliseconds')
        tail = cleaner.finish()
        if playback and compare_input:
            cleaned_recording.extend(tail)
        await transcribe(tail + bytes(32000))
        # 在同一次收音上核对处理前后，才有办法判断误字是否由语音预处理引入。
        def transcribe_original():
            original = LocalSpeech(recognizer, ASR_MODEL, ASR_MODELS/'silero_vad.onnx')
            pcm = bytes(recording) + bytes(32000)
            return [value.text for i in range(0,len(pcm),3200)
                    for kind,value in original.accept(pcm[i:i+3200]) if kind=='final']
        original_phrases = await asyncio.to_thread(transcribe_original)
        result = dict(type='mic_result', phrases=phrases, samples=samples,
                      original_phrases=original_phrases,
                      transcriptions=transcriptions,
                      rms_p90_dbfs=round(float(np.percentile(levels,90)),1), peak_dbfs=dbfs(peak),
                      clipped_percent=round(100*clipped/samples,3),
                      consumer_busy_max_ms=media.capture_busy_max_ms, repaired_transients=cleaner.repaired,
                      capture_started=capture_started, capture_ended=capture_ended,
                      raw_saved=False, cloud_calls=0)
        if playback:
            clips = [('reference', prompts['target_carton'], 24000)]
            if compare_input:
                keep = listening_slice(recording)
                clips.extend([('own', memoryview(recording)[keep], 16000),
                              ('cleaned', memoryview(cleaned_recording)[keep], 16000)])
                result['listen_window_ms'] = [keep.start // 32, keep.stop // 32]
                # 同一时间范围的最大相邻采样跳变，供核对瞬间爆音，只存幅度数值。
                result['max_step_s16'] = {
                    name: int(np.max(np.abs(np.diff(np.frombuffer(data, '<i2').astype(np.int32))), initial=0))
                    for name, data, _rate in clips[1:]}
            else:
                clips.append(('own', recording, 16000))
            try:
                result['comparison'] = await play_comparison(media, notify, clips)
            finally:
                for _, data, _rate in clips:
                    if isinstance(data, memoryview):
                        data.release()
                clips.clear()
    finally:
        recording.clear()
        cleaned_recording.clear()
        media.close()
    folder = WORK/'results'/('mic_check_'+datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid4().hex[:6])
    folder.mkdir(mode=0o700)
    (folder/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
    await notify(result)
