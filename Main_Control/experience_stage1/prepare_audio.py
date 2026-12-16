"""按已有晓晓设置在线预生成固定句，保存供离线读取，不实际播声。"""
import asyncio
import hashlib
import json
from pathlib import Path
import wave

import av
import edge_tts


async def main():
    folder=Path(__file__).parent/'assets'
    folder.mkdir(exist_ok=False)
    manifest={}
    for key,text in [('obstacle','前方有障碍物。'),('chair','前方有椅子。'),
                     ('box','前方有箱子。'),('unknown','当前看不清前方。')]:
        mp3=folder/f'{key}.mp3'
        await edge_tts.Communicate(text, 'zh-CN-XiaoxiaoNeural').save(str(mp3))
        wav=folder/f'{key}.wav'
        resampler=av.AudioResampler(format='s16',layout='mono',rate=22050)
        with av.open(str(mp3)) as container, wave.open(str(wav),'wb') as output:
            output.setparams((1,2,22050,0,'NONE','not compressed'))
            for frame in container.decode(audio=0):
                for converted in resampler.resample(frame):
                    output.writeframes(converted.to_ndarray().tobytes())
            for converted in resampler.resample(None):
                output.writeframes(converted.to_ndarray().tobytes())
        manifest[text]=dict(file=wav.name, sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),
            voice_id='zh-CN-XiaoxiaoNeural', generation_online=True, runtime_network_required=False)
    (folder/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    asyncio.run(main())
