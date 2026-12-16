"""盒端用既有离线声模型制作人工测试话音，不打开录音或播放设备。"""
import json
from pathlib import Path
import sys
import wave
import audioop
import hashlib

ROOT=Path(__file__).resolve().parent
TEXTS=['你好，我今天有点累，想和你聊聊天。','请看看这张图，画面中央是什么？','它是什么颜色，有什么特征？']

def main():
    cfg=json.loads(Path('/home/mylin/Downloads/peizhi/experience_stage1/output.json').read_text())
    sys.path.insert(0,cfg['receiver_src'])
    from aieyes.speech.tts import PiperTts
    from aieyes.config import TtsConfig
    import numpy as np
    tts=PiperTts(TtsConfig(),model_dir=Path(cfg['tts_model']).parent,voice_path=cfg['tts_model'])
    dest=ROOT/'数据/realtime_inputs';dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,text in enumerate(TEXTS,1):
        audio=tts.synth(text)
        raw=(np.clip(audio.pcm,-1,1)*32767).astype('<i2').tobytes()
        raw=audioop.ratecv(raw,2,1,audio.sample_rate,16000,None)[0]
        path=dest/f'{i}.wav'
        with wave.open(str(path),'wb') as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(raw)
        rows.append(dict(file=path.name,text=text,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         kind='synthetic_Piper_speech_not_human_recording',cloud_upload_authorized=True))
    (dest/'manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    print(json.dumps({'prepared':len(rows),'physical_audio':False}))

if __name__=='__main__':main()
