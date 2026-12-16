"""核对同模型句末复核、截图现场的最终文字与本地测距分流。"""
import argparse
import base64
import json
import sys
from pathlib import Path


def verify(runtime, samples):
    sys.path.insert(0,str(runtime))
    import server
    import numpy as np
    from config import WORK
    from input_audio import MicrophoneFilter
    from intent import Intent, classify, fragment
    from local_speech import LocalSpeech, load_recognizer
    weights=WORK/'models/asr'
    recognizer=load_recognizer(weights/'paraformer','paraformer')
    cases=[]
    for item in json.loads(samples.read_text()):
        raw=bytes(6400)+base64.b64decode(item['pcm'])+bytes(32000)
        speech=LocalSpeech(recognizer,'paraformer',weights/'silero_vad.onnx')
        cleaner=MicrophoneFilter()
        phrases=[v for i in range(0,len(raw),3200) for k,v in speech.accept(cleaner.process(raw[i:i+3200])) if k=='final']
        first=''.join(v.first_pass or v.text for v in phrases)
        final=''.join(v.text for v in phrases)
        if first==item['text']:
            assert final==first,(item['text'],first,final)
        if '不要' in item['text']:
            assert '不要' in final
        assert all(len(v.pcm)>=v.speech_ms*32-64 for v in phrases)
        cases.append(dict(reference=item['text'],voice=item['voice'],streaming=first,final=final,
                          finalization_ms=sum(v.finalization_ms for v in phrases)))
    corrections=[v for v in cases if v['streaming']!=v['final']]
    assert any(v['streaming']=='请先帮我晾一' and v['final']=='请先帮我晾一下' for v in corrections)
    assert any(v['streaming']=='不要调高音' and v['final']=='不要调高音量' for v in corrections)
    rows=[]
    for text,expected in [('眼睛有什么',Intent.CLOUD_VISION),
                          ('这两个纸项离我都远',Intent.LOCAL_DISTANCE),
                          ('先生帮我量一下',Intent.LOCAL_DISTANCE),
                          ('请先帮我晾一下',Intent.CLARIFY_DISTANCE),
                          ('帮我量一下桌子的宽度',Intent.CLOUD_CHAT),
                          ('如果纸箱离我很远',Intent.CLOUD_CHAT),
                          ('不要帮我量一下',Intent.CLOUD_CHAT),
                          ('他说这两个箱子离我都远',Intent.CLOUD_CHAT),
                          ('翻译这两个纸箱离我多远',Intent.CLOUD_CHAT)]:
        actual=classify(text,target_context=True).intent
        assert actual==expected,(text,expected,actual)
        rows.append(dict(text=text,route=str(actual)))
    assert fragment('现在这两一')
    pcm=bytes(32000)
    speech=LocalSpeech(recognizer,'paraformer',weights/'silero_vad.onnx')
    assert not any(kind=='final' for i in range(0,len(pcm),3200) for kind,_ in speech.accept(pcm[i:i+3200]))
    return dict(pass_all=True,physical_devices=False,model='Paraformer INT8',
                cases=cases,changed=corrections,routes=rows,
                finalization_ms=dict(median=float(np.median([c['finalization_ms'] for c in cases])),
                                     maximum=max(c['finalization_ms'] for c in cases)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('runtime','samples','report'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    result=verify(args.runtime,args.samples)
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(dict(pass_all=result['pass_all'],cases=len(result['cases']),changes=result['changed'],
                         finalization_ms=result['finalization_ms']),ensure_ascii=False))
