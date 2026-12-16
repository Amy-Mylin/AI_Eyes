"""通过服务原句时间边界补齐固定音频，避免逐短句请求的偶发无返回。"""
import argparse,asyncio,hashlib,importlib.metadata,json,re,shutil,subprocess,wave
from pathlib import Path
import edge_tts
import numpy as np

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canonical(s):return re.sub(r'[\s。！!？?，,；;、]','',s)

async def main(root,selected):
    phrases=json.loads((root/'source_phrases.json').read_text(encoding='utf8'))
    phrases['stop_immediate']='停下。'
    shutil.copy2(selected,root/'stop_immediate.wav')
    missing={k:t for k,t in phrases.items() if not (root/(k+'.wav')).exists()}
    raw=root/'source_audio'
    media=raw/'remaining_batch.mp3'
    boundaries=[]
    if missing:
        communicate=edge_tts.Communicate('\n'.join(missing.values()),'zh-CN-XiaoxiaoNeural',
            rate='+0%',pitch='+0Hz',volume='+0%',connect_timeout=10,receive_timeout=30)
        with media.open('wb') as f:
            async for message in communicate.stream():
                if message['type']=='audio':f.write(message['data'])
                elif message['type']=='SentenceBoundary':boundaries.append(message)
        (raw/'remaining_batch_boundaries.json').write_text(json.dumps(boundaries,ensure_ascii=False,indent=2),encoding='utf8')
        whole=raw/'remaining_batch_pcm.wav'
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(media),
                        '-ar','22050','-ac','1','-c:a','pcm_s16le',str(whole)],check=True)
        with wave.open(str(whole),'rb') as f:
            samples=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(float)/32768
        by_text={canonical(b['text']):b for b in boundaries}
        for key,text in missing.items():
            b=by_text.get(canonical(text))
            if b is None:raise ValueError('句时间边界缺失，不能切音频：'+key)
            start=max(0,round((b['offset']/1e7-.04)*22050))
            end=min(len(samples),round(((b['offset']+b['duration'])/1e7+.06)*22050))
            x=samples[start:end].copy()
            peak=float(np.max(np.abs(x)))
            active=np.flatnonzero(np.abs(x)>max(.0005,peak*.01))
            if len(active)<1000:raise ValueError('时间段静音：'+key)
            pad=round(.04*22050)
            x=x[max(0,int(active[0])-pad):min(len(x),int(active[-1])+pad+1)]
            voiced=x[np.abs(x)>max(.0005,peak*.01)]
            gain=min(.14/float(np.sqrt(np.mean(voiced**2))),.8/float(np.max(np.abs(x))))
            with wave.open(str(root/(key+'.wav')),'wb') as f:
                f.setparams((1,2,22050,0,'NONE','not compressed'))
                f.writeframes(np.round(x*gain*32767).astype('<i2').tobytes())
    records={}
    for key,text in phrases.items():
        p=root/(key+'.wav')
        with wave.open(str(p),'rb') as f:
            records[key]={'text':text,'sha256':digest(p),'seconds':f.getnframes()/f.getframerate(),
                'channels':f.getnchannels(),'sample_width_bytes':f.getsampwidth(),'sample_rate_hz':f.getframerate()}
    (root/'phrases.json').write_text(json.dumps(phrases,ensure_ascii=False,indent=2),encoding='utf8')
    manifest={'schema':'eyes-fixed-guidance-audio.v1','voice_id':'zh-CN-XiaoxiaoNeural',
        'renderer':'edge-tts '+importlib.metadata.version('edge-tts'),
        'generation_online':True,'runtime_network_required':False,
        'settings':{'rate':'+0%','pitch':'+0Hz','volume':'+0%'},
        'postprocessing':'仅裁边缘静音、统一近似音量；停下复用用户已选文件；缺句按服务SentenceBoundary切分',
        'selected_stop_sha256':digest(selected),'phrases_sha256':digest(root/'phrases.json'),'phrases':records}
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({'phrases':len(records),'new_batch_phrases':len(missing),'manifest_sha256':digest(root/'manifest.json'),
        'durations':{k:records[k]['seconds'] for k in ('stop_immediate','bypass_right','bypass_completed','paused','resumed','ended')}},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('selected',type=Path)
    a=p.parse_args();asyncio.run(main(a.root,a.selected))
