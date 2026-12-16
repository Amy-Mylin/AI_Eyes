"""盒端语音分流选型。合成样本和已有口令回放；真实千问只收人工编写的比较文本。"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
import wave
from collections import Counter

HERE = Path(__file__).resolve().parent
RUN = Path('/home/mylin/Desktop/A_Eyes_Online')
sys.path.insert(0, str(RUN))
sys.path.insert(0, str(HERE))
from config import MODEL, WORK, credentials, session_config
sys.path.insert(0, str(WORK/'deps'))
from aiohttp import ClientSession, ClientTimeout
import numpy as np
from intent import Intent, classify, normalized
from voice_prompts import PROMPTS, VOICE, RATE

ASR_MODELS = WORK/'models'/'asr'
CORPUS = HERE/'samples'
RESULTS = WORK/'results'/'intent_selection_20261119'
DATA = json.loads((HERE/'intent_cases.json').read_text('utf-8'))
LABELS = [str(x) for x in Intent]


def metrics(samples):
    values = sorted(samples)
    if not values:
        return {}
    return {'n': len(values), 'p50': round(statistics.median(values), 4),
            'p95': round(values[max(0, (len(values)*95+99)//100-1)], 4)}


def save(name, obj):
    RESULTS.mkdir(parents=True, exist_ok=True)
    dest = RESULTS/name
    dest.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', 'utf-8')
    return dest


def tokens(text):
    return ''.join(re.findall(r'[\w\u3400-\u9fff]', text.lower())).replace('_','')


def distance(a,b):
    row = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt = [i]
        for j,y in enumerate(b,1):
            nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]


def originals():
    # 11月15日真实佩戴验收的三条明确口令，独立标注，音频只用于盒内比较。
    original = Path('/home/mylin/Desktop/Eyes/control_stack/results')
    for folder in sorted(original.glob('**/mic-*/utterances')):
        if '86e124289e' in str(folder):
            for idx,ref in ((5,'暂停'),(7,'继续'),(11,'结束')):
                p = folder/f'vad-{idx:04}.wav'
                if p.is_file():
                    yield p,ref
            return


def make_audio():
    import audioop
    config=json.loads(Path('/home/mylin/Downloads/peizhi/experience_stage1/output.json').read_text())
    sys.path.insert(0, config['receiver_src'])
    from aieyes.speech.tts import PiperTts
    from aieyes.config import TtsConfig
    tts=PiperTts(TtsConfig(),model_dir=Path(config['tts_model']).parent,voice_path=config['tts_model'])
    CORPUS.mkdir(exist_ok=True)
    want = {'d1','u1','d2','u2','v1','d3','u3','d4','u4','q1','q3','q5','q7','n1','f1','f4','v4'}
    items=[]
    for ident,text,expected,context in DATA['test']:
        if ident not in want:
            continue
        sample=tts.synth(text+'。')
        raw=(np.clip(sample.pcm,-1,1)*32767).astype('<i2').tobytes()
        raw=audioop.ratecv(raw,2,1,sample.sample_rate,16000,None)[0]
        path=CORPUS/(ident+'.wav')
        with wave.open(str(path),'wb') as f:
            f.setparams((1,2,16000,0,'NONE','not compressed'));f.writeframes(raw)
        items.append(dict(id=ident,text=text,label=expected,volume_context=context,wav=str(path),kind='synthetic_piper'))
    for path,text in originals():
        items.append(dict(id=path.stem,text=text,wav=str(path),kind='saved_20261115_live'))
    (CORPUS/'manifest.json').write_text(json.dumps(items,ensure_ascii=False,indent=2),'utf8')
    print('audio corpus',len(items),'historic',sum(r['kind']!='synthetic_piper' for r in items),flush=True)


def pcm(path):
    with wave.open(str(path),'rb') as f:
        assert (f.getframerate(),f.getsampwidth(),f.getnchannels())==(16000,2,1)
        return f.readframes(f.getnframes())


def benchmark_asr(model):
    from local_speech import load_recognizer, StreamingDecoder, LocalSpeech
    start=time.perf_counter()
    model_folder = ASR_MODELS/model
    recognizer=load_recognizer(model_folder,model)
    load_ms=(time.perf_counter()-start)*1000
    rows=[]
    for item in json.loads((CORPUS/'manifest.json').read_text('utf8')):
        raw=pcm(item['wav'])
        first_ms=None
        dec=StreamingDecoder(recognizer,model)
        start=time.perf_counter()
        for offset in range(0,len(raw),3200):
            t=dec.accept(raw[offset:offset+3200])
            if t and first_ms is None:
                first_ms=round(min(offset+3200,len(raw))/32)
        t0=time.perf_counter()
        result=dec.finish()
        stop=time.perf_counter()
        local=LocalSpeech(recognizer,model,ASR_MODELS/'silero_vad.onnx')
        joined=bytes(9600)+raw+bytes(32000)
        pipeline=[]
        for offset in range(0,len(joined),3200):
            pipeline.extend(x.text for kind,x in local.accept(joined[offset:offset+3200]) if kind=='final')
        text=tokens(item['text']); expect=item.get('label')
        rows.append(dict(id=item['id'],kind=item['kind'],reference=item['text'],result=result,
            pcm_sha256=hashlib.sha256(raw).hexdigest(),spoken_ms=len(raw)/32,wall_ms=(stop-start)*1000,
            partial_at_audio_ms=first_ms,finish_ms=(stop-t0)*1000,edit=distance(text,tokens(result)),chars=len(text),
            vad_finals=pipeline,expected_route=expect,
            vad_classified=[str(classify(x,item.get('volume_context',False)).intent) for x in pipeline] if expect else None))
    info={'model':model,'threads':2,'chunk_ms':100,'load_ms':round(load_ms,2),
          'model_bytes':sum(p.stat().st_size for p in model_folder.iterdir() if p.is_file()),
          'wall_ms':metrics([r['wall_ms'] for r in rows]),'finish_ms':metrics([r['finish_ms'] for r in rows]),
          'partial_at_audio_ms':metrics([r['partial_at_audio_ms'] for r in rows if r['partial_at_audio_ms'] is not None]),
          'rtf':round(sum(r['wall_ms'] for r in rows)/sum(r['spoken_ms'] for r in rows),4),
          'cer':round(sum(r['edit'] for r in rows)/sum(r['chars'] for r in rows),4),
          'end_to_end_routes':[sum(r['vad_classified']==[r['expected_route']] for r in rows if r['expected_route']),
                                sum(bool(r['expected_route']) for r in rows)],'rows':rows}
    print(model,{k:v for k,v in info.items() if k!='rows'},flush=True)
    save(f'asr_{model}.json',info)


def features(text, context):
    chars='^'+normalized(text)+'$'
    keys=[chars[i:i+k] for k in (1,2,3) for i in range(len(chars)-k+1)]
    if context:
        keys += ['<context>'] + ['@'+s for s in keys]
    return Counter(keys)


class Classifier:
    """小型字符 n-gram 多项式朴素贝叶斯。训练和留出的测试句分别存档。"""
    def __init__(self):
        counts={label:Counter() for label in LABELS}
        for key,ctx in [('train',False),('context_train',True)]:
            for label,items in DATA[key].items():
                for phrase in items:counts[label].update(features(phrase,ctx))
        vocab=set().union(*(v.keys() for v in counts.values()))
        self.vocab={name:i for i,name in enumerate(sorted(vocab))}
        mat=np.full((len(LABELS),len(vocab)),.6)
        for l,label in enumerate(LABELS):
            for name,count in counts[label].items():mat[l,self.vocab[name]]+=count
        self.weights=np.log(mat/mat.sum(axis=1,keepdims=True))

    def __call__(self,text,context):
        seen=[(self.vocab[k],v) for k,v in features(text,context).items() if k in self.vocab]
        if not seen:return str(Intent.CLOUD_CHAT)
        ids,counts=zip(*seen)
        return LABELS[int(np.argmax(self.weights[:,ids]@np.asarray(counts)))]


async def ask(http, user, *, classify_tool=False, prompt=None):
    url,key=credentials()
    sent=time.perf_counter()
    audio=bytearray()
    async with asyncio.timeout(14):
        async with http.ws_connect(url,headers={'Authorization':'Bearer '+key}) as ws:
            while (await ws.receive_json())['type']!='session.created':
                pass
            cfg=session_config()
            cfg['turn_detection']=None
            cfg.pop('input_audio_transcription',None)
            cfg['temperature']=.1
            if classify_tool:
                cfg['modalities']=['text']
                cfg['instructions']=('你是设备的意图路由器。必须调用 route，且只能调用一次。'
                    '相对音量清楚时分下降或上升，省略对象仅在上下文有音量时执行。明确不调则 keep_volume。'
                    '方向或幅度不清楚、条件或相互矛盾时请澄清。只说停一下、关一下、走动等非支持动作要澄清。'
                    '讨论、转述、问怎么调、假设、其他物体调高低是聊天。'
                    '问眼前对象或图像才走看景，不把其他普通问答当成设备指令。只分类，绝不执行。')
                cfg['tools']=[{'type':'function','function':{'name':'route','description':'按实际用户意图填写一种路径',
                    'parameters':{'type':'object','properties':{'intent':{'type':'string','enum':LABELS}},'required':['intent']}}}]
            else:
                cfg['instructions']=f'你是播音员。请逐字朗读以下一句，保持自然普通话，不加称呼、引号或任何字：{prompt}'
            await ws.send_json({'type':'session.update','session':cfg})
            while True:
                evt=await ws.receive_json()
                if evt['type']=='error':raise RuntimeError(evt.get('error',{}).get('code','setup_error'))
                if evt['type']=='session.updated':break
            start=time.perf_counter()
            await ws.send_json({'type':'conversation.item.create','item':{'type':'message','role':'user',
                        'content':[{'type':'input_text','text':user}]}})
            await ws.send_json({'type':'response.create'})
            result={}
            while True:
                evt=await ws.receive_json()
                kind=evt['type']
                if kind=='error':raise RuntimeError(evt.get('error',{}).get('code','request_error'))
                if kind=='response.function_call_arguments.done' and evt.get('name','route')=='route':
                    result.update(value=json.loads(evt['arguments']).get('intent'),ms=(time.perf_counter()-start)*1000)
                if kind=='response.audio.delta':
                    import base64
                    audio.extend(base64.b64decode(evt['delta']))
                if kind=='response.audio_transcript.done':
                    result['transcript']=evt.get('transcript','')
                if kind=='response.done':
                    result.update(status=evt.get('response',{}).get('status'),setup_ms=(start-sent)*1000)
                    return result,bytes(audio)


async def compare_intents():
    classifier=Classifier()
    rows=[]
    local={k:[] for k in ('rule','classifier')}
    for ident,text,label,context in DATA['test']:
        row=dict(id=ident,text=text,expected=label,volume_context=context)
        for name,method in [('rule',lambda t,c:str(classify(t,c).intent)),('classifier',classifier)]:
            row[name]=method(text,context)
            for _ in range(75):
                ts=time.perf_counter_ns()
                method(text,context)
                local[name].append((time.perf_counter_ns()-ts)/1e6)
        rows.append(row)
    def tally(name):
        return sum(r.get(name)==r['expected'] for r in rows), sum(
            r.get(name) in ('volume_up','volume_down') and r['expected']!=r[name] for r in rows)
    print('local',len(rows), {k:(tally(k),metrics(local[k])) for k in local},flush=True)
    async with ClientSession(timeout=ClientTimeout(total=None,sock_connect=7)) as http:
        gate=asyncio.Semaphore(3)
        async def cloud(row):
            prefix='刚执行过音量操作。' if row['volume_context'] else '没有正在调整的对象。'
            try:
                async with gate:
                    result,_=await ask(http,prefix+' 用户的话：'+row['text'],classify_tool=True)
                row['qwen']=result.get('value')
                row['qwen_ms']=result.get('ms')
                row['qwen_setup_ms']=result.get('setup_ms')
                row['qwen_state']=result.get('status')
            except (TimeoutError,RuntimeError,ValueError,OSError) as e:
                row['qwen_error']=type(e).__name__
        await asyncio.gather(*(cloud(row) for row in rows))
    results={k:dict(correct=tally(k)[0],wrong_tool_routes=tally(k)[1]) for k in (*local,'qwen')}
    for k,v in local.items():results[k]['decision_ms']=metrics(v)
    results['qwen']['decision_ms']=metrics([r['qwen_ms'] for r in rows if r.get('qwen_ms') is not None])
    results['qwen']['setup_ms']=metrics([r['qwen_setup_ms'] for r in rows if r.get('qwen_setup_ms') is not None])
    save('intent_benchmark.json',dict(n=len(rows),classifier_weight_bytes=classifier.weights.nbytes,results=results,rows=rows))
    print('compared',len(rows),results,flush=True)


async def render_prompts():
    draft=HERE/'prompts'
    draft.mkdir(exist_ok=True)
    clips={}
    async with ClientSession(timeout=ClientTimeout(total=None,sock_connect=7)) as http:
        gate=asyncio.Semaphore(3)
        async def render(name,text):
            async with gate:
                for _ in range(2):
                    reply,pcm_bytes=await ask(http,'请念：'+text,prompt=text)
                    if (reply.get('status')=='completed' and
                       tokens(reply.get('transcript',''))==tokens(text) and len(pcm_bytes)>RATE//2 and not len(pcm_bytes)%2):
                        (draft/f'{name}.pcm').write_bytes(pcm_bytes)
                        clips[name]=dict(text=text,transcript=reply['transcript'],
                                         ms=round(len(pcm_bytes)*1000/(RATE*2)),sha256=hashlib.sha256(pcm_bytes).hexdigest())
                        print(name,clips[name]['ms'],flush=True)
                        return
                raise RuntimeError('千问对固定短句未逐字读出：'+name)
        await asyncio.gather(*(render(n,t) for n,t in PROMPTS.items()))
    manifest=dict(model=MODEL,voice=VOICE,sample_rate=RATE,format='pcm_s16le_mono',clips=clips)
    (draft/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),'utf8')
    save('prompt_manifest.json',manifest)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('task',choices=['sample','paraformer','zipformer14m','zipformer25','intent','prompts'])
    task=args.parse_args().task
    if task=='sample':make_audio()
    elif task in ('paraformer','zipformer14m','zipformer25'):benchmark_asr(task)
    elif task=='intent':asyncio.run(compare_intents())
    elif task=='prompts':asyncio.run(render_prompts())
