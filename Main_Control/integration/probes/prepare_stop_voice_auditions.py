"""把四种真实声库的‘停下’试听统一格式和近似音量；不修改正式提示资产。"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import wave

import numpy as np


def prepare(root):
    choices = [
        ('A_现有花言_停下', 'huayan_raw.wav', 'Piper zh_CN-huayan-medium'),
        ('B_惠惠女声_停下', 'windows_1_raw.wav', 'Microsoft Huihui'),
        ('C_康康男声_停下', 'windows_3_raw.wav', 'Microsoft Kangkang'),
        ('D_瑶瑶女声_停下', 'windows_2_raw.wav', 'Microsoft Yaoyao'),
    ]
    rows = []
    for name, source, voice in choices:
        original = root/source
        converted = root/(name+'_pcm.wav')
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(original),
                        '-ar','22050','-ac','1','-c:a','pcm_s16le',str(converted)],check=True)
        with wave.open(str(converted),'rb') as f:
            rate = f.getframerate()
            pcm = np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(float)/32768
        peak = float(np.max(np.abs(pcm)))
        if peak <= .001:
            raise ValueError('合成音频接近静音：'+voice)
        active = np.flatnonzero(np.abs(pcm) > max(.0005, peak*.01))
        padding = round(.04*rate)
        pcm = pcm[max(0,int(active[0])-padding):min(len(pcm),int(active[-1])+padding+1)]
        voiced = pcm[np.abs(pcm) > peak*.01]
        rms = float(np.sqrt(np.mean(voiced**2)))
        gain = min(.14/rms, .80/float(np.max(np.abs(pcm))))
        output = root/(name+'.wav')
        data = np.round(pcm*gain*32767).astype('<i2')
        with wave.open(str(output),'wb') as f:
            f.setparams((1,2,rate,0,'NONE','not compressed'))
            f.writeframes(data.tobytes())
        rows.append({'label':name,'voice':voice,'text':'停下。','file':output.name,
                     'seconds':len(data)/rate,'sample_rate':rate,'gain':gain,
                     'source_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),
                     'sha256':hashlib.sha256(output.read_bytes()).hexdigest()})
    if len({r['sha256'] for r in rows}) != len(rows):
        raise ValueError('不同声库生成了相同音频，拒绝作为不同音色交付')
    result={'test_only':True,'official_assets_modified':False,'selected_voice':None,
            'text':'停下。','processing':'只裁前后静音并统一近似音量，不变调、不改变说话人',
            'voices':rows}
    (root/'试听清单.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    prepare(parser.parse_args().directory)
