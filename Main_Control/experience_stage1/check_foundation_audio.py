"""盒端真实Sherpa KWS、完整VAD和Paraformer文件回放，不连接音频设备。"""
import json
from pathlib import Path
import sys
import time
import wave

import numpy as np

APP=Path('/home/mylin/Desktop/A_Eyes')
BOX=Path('/home/mylin/Desktop/Eyes/experience_stage1')
sys.path[:0]=[str(APP),str(BOX)]
from dialogue import Dialogue
from voice_input import Tap,prepare


def main():
    config,mic=prepare()
    from aieyes.interfaces import AudioFrame
    from aieyes.audio.vad import EnergyVad
    from aieyes.config import VadConfig
    from aieyes.speech.kws import SherpaKws
    class Source:
        def start(self,callback):self.callback=callback
        def stop(self):pass
    folder=Path('/home/mylin/Desktop/Eyes/foundation_tests')
    state=folder/'audio_output_state.json'
    state.write_text(json.dumps(dict(speaking=False)))
    source=Source()
    kws=SherpaKws(model_dir=Path('/home/mylin/Desktop/Nuo/models/kws/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01'),
                 keywords_file=BOX/'xiaolu_keywords.txt')
    tap=Tap(source,kws,state)
    frontend=mic.make_complete_frontend_class()(tap,kws=None,vad=EnergyVad(VadConfig()),
                asr=mic.make_final_asr_class()(model_dir=config['asr_model_dir']))
    utterances=[]
    frontend.on_utterance=lambda u:utterances.append((u,tap.evidence(u)))
    frontend.start();frontend.set_listening(True)
    evidence=[]
    gate=Dialogue();gate.completed('welcome')
    try:
        for number,name in enumerate(['welcome_proposed','road','look','short','look','double','look','combined']):
            frontend.flush();tap.kws.reset();tap.hits.clear();tap.own_audio.clear();utterances.clear()
            own=name=='welcome_proposed'
            state.write_text(json.dumps(dict(speaking=own)))
            with wave.open(str(BOX/'xiaolu_wake_review'/f'{name}.wav')) as wav:
                samples=np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').astype(np.float32)/32768
            signal=np.concatenate((np.zeros(3200,np.float32),samples,np.zeros(32000,np.float32)))
            for i in range(0,len(signal),320):
                source.callback(AudioFrame(signal[i:i+320],number*10000+i//16,i//320))
            decisions=[]
            for u,flags in utterances:
                decision=gate.accept(u.text,**flags)
                decisions.append(dict(text=u.text,**flags,decision=decision))
                if decision and decision['action']=='wake_ack':gate.completed('ack')
                elif decision and decision['action']=='ask':gate.completed('answer')
            evidence.append(dict(case=name,synthetic_voice=True,utterances=decisions,kws_hits=list(tap.hits)))
            # 每个明确唤醒前的反例处于真实门控的waiting状态。
            if name in ('road','look') and number<3:gate.phase='waiting'
    finally:frontend.stop()
    result=dict(mode='real_KWS_and_ASR_Piper_audio_file_replay',physical_audio=False,cases=evidence)
    (folder/'audio_decode_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
