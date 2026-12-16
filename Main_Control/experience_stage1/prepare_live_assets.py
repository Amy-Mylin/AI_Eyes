"""在临时存储目录准备兼容现有播放器的固定离线音频包。"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import shutil
import wave

import av
import edge_tts


async def prepare(root):
    base=root/'live_assets_base'
    out=root/'live_assets'
    shutil.copytree(base,out)
    phrases=json.loads((out/'phrases.json').read_text(encoding='utf8'))
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf8'))
    existing=json.loads((root/'assets/manifest.json').read_text(encoding='utf8'))
    extra=list(existing)+['看起来像纸箱。','看起来像椅子。','看起来像办公椅。',
        '看起来像垃圾桶。','看起来像黄色垃圾桶。','看起来像灭火器。','当前看不清是什么。']
    for number,text in enumerate(extra):
        if text in phrases.values():continue
        key=f'stage1_{number:02}'
        wav=out/f'{key}.wav'
        if text in existing:
            shutil.copy2(root/'assets'/existing[text]['file'],wav)
        else:
            mp3=out/f'{key}.mp3'
            await edge_tts.Communicate(text,'zh-CN-XiaoxiaoNeural').save(str(mp3))
            resampler=av.AudioResampler(format='s16',layout='mono',rate=22050)
            with av.open(str(mp3)) as container,wave.open(str(wav),'wb') as sound:
                sound.setparams((1,2,22050,0,'NONE','not compressed'))
                for frame in container.decode(audio=0):
                    for output in resampler.resample(frame):sound.writeframes(output.to_ndarray().tobytes())
                for output in resampler.resample(None):sound.writeframes(output.to_ndarray().tobytes())
        phrases[key]=text
        with wave.open(str(wav)) as sound:
            manifest['phrases'][key]=dict(text=text,sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),
                seconds=sound.getnframes()/sound.getframerate(),channels=sound.getnchannels(),
                sample_width_bytes=sound.getsampwidth(),sample_rate_hz=sound.getframerate())
    (out/'phrases.json').write_text(json.dumps(phrases,ensure_ascii=False,indent=2),encoding='utf8')
    manifest['phrases_sha256']=hashlib.sha256((out/'phrases.json').read_bytes()).hexdigest()
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(dict(phrases=len(phrases),manifest_sha256=hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest())))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    asyncio.run(prepare(args.root))
