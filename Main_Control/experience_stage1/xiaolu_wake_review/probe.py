"""用合成语音文件检查小鹿关键词配置，不连接音频设备。"""
import hashlib
import json
from pathlib import Path
import sys
import wave
from types import SimpleNamespace

import numpy as np

root = Path(__file__).resolve().parent
nuo = Path('/home/mylin/Desktop/Nuo')
sys.path.insert(0, str(nuo/'src'))
from aieyes.speech.tts import PiperTts
from aieyes.speech.kws import SherpaKws, load_tokens, phrase_to_tokens

model = nuo/'models/kws/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01'
tokens = load_tokens(model/'tokens.txt')
short = phrase_to_tokens('x iǎo l ù', tokens)
keywords = root/'xiaolu_keywords.txt'
keywords.write_text(' '.join(short)+' @小鹿\n'+' '.join(short+short)+' @小鹿小鹿\n',encoding='utf8')
spotter = SherpaKws(model_dir=model,keywords_file=keywords)
voice = nuo/'models/tts/piper-zh_CN-huayan-medium/zh_CN-huayan-medium.onnx'
tts = PiperTts(model_dir=voice.parent,voice_path=voice)
cases = {'welcome_proposed':'你好，欢迎使用智能眼镜。','ack':'我在。','welcome':'欢迎使用，我是小鹿。','short':'小鹿。','double':'小鹿小鹿。','look':'前方有什么？','road':'这条小路怎么走？','combined':'小鹿，前方有什么？'}
evidence=[]
try:
 for name,text in cases.items():
  sound=tts.synth(text)
  pcm=np.asarray(sound.pcm,dtype=np.float32).reshape(-1)
  assert len(pcm) and float(abs(pcm).max())>.005
  samples=np.interp(np.arange(0,len(pcm),sound.sample_rate/16000),np.arange(len(pcm)),pcm).astype(np.float32)
  path=root/(name+'.wav')
  with wave.open(str(path),'wb') as out:
   out.setparams((1,2,16000,0,'NONE','not compressed'))
   out.writeframes((np.clip(samples,-1,1)*32767).astype('<i2').tobytes())
  signal=np.concatenate((np.zeros(3200,dtype=np.float32),samples,np.zeros(16000,dtype=np.float32)))
  spotter.reset()
  hits=[]
  for i in range(0,len(signal),320):
   hit=spotter.accept(SimpleNamespace(samples=signal[i:i+320]))
   if hit:hits.append(dict(word=hit,at_audio_ms=round((i+320)/16)))
  evidence.append(dict(text=text,hits=hits,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
finally:
 spotter.close()
 tts.close()
report=dict(mode='盒端离线Piper合成样音文件回放，无麦克风、无实际播放，无VLM',kws_model=model.name,terms=keywords.read_text(),cases=evidence)
(root/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(report,ensure_ascii=False))
