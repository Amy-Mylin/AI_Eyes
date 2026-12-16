"""预生成正式固定晓晓提示；运行时只读本地PCM，不需要联网合成。"""
import argparse
import asyncio
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import wave

import edge_tts
import numpy as np


async def build(root, selected):
    phrases=json.loads((root/'source_phrases.json').read_text(encoding='utf8'))
    phrases['stop_immediate']='停下。'
    raw=root/'source_audio'
    raw.mkdir(exist_ok=True)
    gate=asyncio.Semaphore(1)
    async def create(key,text):
        target=root/(key+'.wav')
        if key=='stop_immediate':
            shutil.copy2(selected,target)
        else:
            source=raw/(key+'.mp3')
            complete=raw/(key+'.complete')
            if not complete.exists():
                async with gate:
                    for attempt in range(2):
                        try:
                            await edge_tts.Communicate(text,'zh-CN-XiaoxiaoNeural',
                                rate='+0%',pitch='+0Hz',volume='+0%',
                                connect_timeout=10,receive_timeout=15).save(str(source))
                            complete.write_text('complete',encoding='ascii')
                            break
                        except edge_tts.exceptions.NoAudioReceived:
                            if attempt==1: raise
                            await asyncio.sleep(1)
            pcm_path=raw/(key+'.wav')
            subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(source),
                '-ar','22050','-ac','1','-c:a','pcm_s16le',str(pcm_path)],check=True)
            with wave.open(str(pcm_path),'rb') as f:
                x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(float)/32768
            peak=float(np.max(np.abs(x)))
            active=np.flatnonzero(np.abs(x)>max(.0005,peak*.01))
            if len(active)<1000: raise ValueError('合成接近静音：'+key)
            pad=round(.04*22050)
            x=x[max(0,int(active[0])-pad):min(len(x),int(active[-1])+pad+1)]
            voiced=x[np.abs(x)>max(.0005,peak*.01)]
            gain=min(.14/float(np.sqrt(np.mean(voiced**2))),.8/float(np.max(np.abs(x))))
            with wave.open(str(target),'wb') as f:
                f.setparams((1,2,22050,0,'NONE','not compressed'))
                f.writeframes(np.round(x*gain*32767).astype('<i2').tobytes())
        with wave.open(str(target),'rb') as f:
            meta={'text':text,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
                'seconds':f.getnframes()/f.getframerate(),'channels':f.getnchannels(),
                'sample_width_bytes':f.getsampwidth(),'sample_rate_hz':f.getframerate()}
        return key,meta
    completed=await asyncio.gather(*(create(k,t) for k,t in phrases.items()),return_exceptions=True)
    failed=[str(value) for value in completed if isinstance(value,Exception)]
    if failed:
        (root/'generation_failures.json').write_text(json.dumps(failed,ensure_ascii=False),encoding='utf8')
        raise RuntimeError('固定句生成未齐：'+repr(failed))
    records=dict(completed)
    (root/'phrases.json').write_text(json.dumps(phrases,ensure_ascii=False,indent=2),encoding='utf8')
    manifest={'schema':'eyes-fixed-guidance-audio.v1','voice_id':'zh-CN-XiaoxiaoNeural',
        'renderer':'edge-tts '+importlib.metadata.version('edge-tts'),
        'generation_online':True,'runtime_network_required':False,
        'settings':{'rate':'+0%','pitch':'+0Hz','volume':'+0%'},
        'postprocessing':'仅裁边缘静音、统一近似音量；停下字节复用用户已选音频',
        'selected_stop_sha256':hashlib.sha256(selected.read_bytes()).hexdigest(),
        'phrases_sha256':hashlib.sha256((root/'phrases.json').read_bytes()).hexdigest(),
        'phrases':records}
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({'phrases':len(records),'voice_id':manifest['voice_id'],
        'manifest_sha256':hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
        'key_durations':{k:records[k]['seconds'] for k in ('stop_immediate','bypass_right','bypass_completed','paused','resumed','ended')}},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('selected_stop',type=Path)
    a=p.parse_args();asyncio.run(build(a.root,a.selected_stop))
