"""生成第二批神经语音试听；在线预生成固定文件，正式播报与聊天声库不变。"""

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import wave

import edge_tts
import numpy as np


VOICES = [
    ('01_晓晓女声', 'zh-CN-XiaoxiaoNeural', 'Female'),
    ('02_晓伊女声', 'zh-CN-XiaoyiNeural', 'Female'),
    ('03_云希男声', 'zh-CN-YunxiNeural', 'Male'),
    ('04_云扬男声', 'zh-CN-YunyangNeural', 'Male'),
]


def pcm(root, raw, stem):
    path = root/(stem+'_pcm.wav')
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(raw),
                    '-ar','22050','-ac','1','-c:a','pcm_s16le',str(path)],check=True)
    with wave.open(str(path),'rb') as f:
        values = np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(float)/32768
    peak = float(np.max(np.abs(values)))
    active = np.flatnonzero(np.abs(values)>max(.0005,peak*.01))
    if peak < .001 or len(active)<1000:
        raise ValueError('音频接近静音：'+stem)
    pad = round(.04*22050)
    return values[max(0,int(active[0])-pad):min(len(values),int(active[-1])+pad+1)]


def write(path, data):
    with wave.open(str(path),'wb') as f:
        f.setparams((1,2,22050,0,'NONE','not compressed'))
        f.writeframes(np.round(data*32767).astype('<i2').tobytes())


async def main(root):
    root.mkdir(parents=True,exist_ok=True)
    gate = asyncio.Semaphore(2)
    available = {v['ShortName']:v for v in await edge_tts.list_voices()}
    async def create(label, voice, gender):
        if voice not in available:
            raise ValueError('当前服务没有该音色：'+voice)
        raw_files = []
        for kind, text in [('停下','停下。'),('场景','前方有障碍，请停下。')]:
            raw = root/(label+'_'+kind+'_raw.mp3')
            if not raw.exists() or raw.stat().st_size==0:
                async with gate:
                    await edge_tts.Communicate(text,voice,rate='+0%',volume='+0%',
                        pitch='+0Hz',connect_timeout=10,receive_timeout=30).save(str(raw))
            raw_files.append(raw)
        stop, context = [pcm(root,p,label+'_'+str(i)) for i,p in enumerate(raw_files)]
        joined = np.concatenate((stop,np.zeros(round(.35*22050)),context))
        active = joined[np.abs(joined)>max(.0005,float(np.max(np.abs(joined)))*.01)]
        gain = min(.14/float(np.sqrt(np.mean(active**2))),.8/float(np.max(np.abs(joined))))
        stop_path = root/(label+'_停下.wav')
        sample_path = root/(label+'_试听.wav')
        write(stop_path,stop*gain)
        write(sample_path,joined*gain)
        return {'label':label,'voice':voice,'gender':gender,
            'source_metadata':available[voice], 'stop_file':stop_path.name,
            'sample_file':sample_path.name,'stop_seconds':len(stop)/22050,
            'sample_seconds':len(joined)/22050,
            'stop_sha256':hashlib.sha256(stop_path.read_bytes()).hexdigest(),
            'sample_sha256':hashlib.sha256(sample_path.read_bytes()).hexdigest()}
    rows = await asyncio.gather(*(create(*voice) for voice in VOICES))
    if len({v['sample_sha256'] for v in rows})!=4:
        raise ValueError('试听音频重复')
    result={'round':2,'text':'停下。','comparison_text':'前方有障碍，请停下。',
        'generated_online':True,'tool':'edge-tts '+importlib.metadata.version('edge-tts'),
        'fixed_files_can_play_offline':True,'official_assets_modified':False,
        'offline_realtime_chat_model_changed':False,'selected_voice':None,
        'processing':'保留原说话人/语速/音调，仅裁前后静音并统一近似音量',
        'voices':rows}
    (root/'第二批试听清单.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({'voices':[{k:r[k] for k in ('label','voice','stop_seconds','sample_seconds')}
                               for r in rows],'official_assets_modified':False},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    asyncio.run(main(p.parse_args().directory))
