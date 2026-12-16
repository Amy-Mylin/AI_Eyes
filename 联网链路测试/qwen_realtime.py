"""独立千问实时API实验：保存话音+自制图，直接流式PCM到计时静音出口。"""
import argparse
import base64
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
import uuid
import wave

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.deps'))
import websocket

MODEL='qwen3.8-omni-flash-realtime'
clock=time.perf_counter

def config():
    result={n:os.environ.get(n,'') for n in ['DASHSCOPE_API_KEY','DASHSCOPE_WORKSPACE_ID']}
    if os.name=='nt':
        import winreg
        for n in result:
            if not result[n]:
                try:
                    with winreg.OpenKey(winreg.HKEY_CURRENT_USER,'Environment') as h:result[n]=winreg.QueryValueEx(h,n)[0]
                except OSError:pass
    return result

class TimedNullSink:
    """连续PCM排队并按真实时长消费；无声卡、无物理音频线程。"""
    def __init__(self):
        self.q=queue.Queue();self.events=[];self.cancelled=False;self.stop=threading.Event()
        self.underruns=[]
        self.thread=threading.Thread(target=self._consume,daemon=True);self.thread.start()
    def push(self,raw):
        if not self.cancelled:self.q.put(raw)
    def _consume(self):
        started=False;deadline=None
        while True:
            raw=self.q.get()
            try:
                if raw is None:return
                if self.stop.is_set():continue
                if not started:
                    self.events.append(dict(state='started',mono=clock()));started=True
                now=clock()
                if deadline is not None and now-deadline>.04:self.underruns.append(round((now-deadline)*1000,3))
                deadline=max(deadline or now,now)+len(raw)/48000
                # 以20毫秒小块消费，取消不会等整段读完。
                while clock()<deadline:
                    if self.stop.wait(min(.02,deadline-clock())):break
            finally:self.q.task_done()
    def finish(self,timeout=20):
        end=clock()+timeout
        while self.q.unfinished_tasks:
            if clock()>end:raise TimeoutError('sink_drain_timeout')
            time.sleep(.01)
        self.events.append(dict(state='completed',mono=clock()))
    def cancel(self):
        self.cancelled=True;self.stop.set();self.events.append(dict(state='cancelled',mono=clock()))
    def close(self):
        self.stop.set();self.q.put(None);self.thread.join(2)

def session_config(vad=False):
    return dict(modalities=['text','audio'],turn_detection=(dict(type='server_vad',threshold=.5,silence_duration_ms=800) if vad else None),
        instructions='请用自然简短的中文交流，每次一到两句。看图时只描述图片证据，不猜距离或通行安全。保留对话上下文，指代不清时澄清。',
        audio=dict(input=dict(format=dict(type='pcm',sample_rate=16000,sample_format='s16le',channels=1,
                                         packing='interleaved',channel_layout='mono')),
                   output=dict(voice='longanlingxin',format=dict(type='pcm',sample_rate=24000))))

class Session:
    def __init__(self,ws,key,folder):
        self.ws=ws;self.key=key;self.folder=folder
        self.events=queue.Queue();self.end=threading.Event();self.error=None
        self.speech_active=False
        self.client_log=(folder/'client_events.jsonl').open('w',encoding='utf-8')
        self.thread=threading.Thread(target=self._receive,daemon=True);self.thread.start()
    def _receive(self):
        try:
            with (self.folder/'server_events.jsonl').open('w',encoding='utf-8') as log:
                while not self.end.is_set():
                    try:raw=self.ws.recv()
                    except websocket.WebSocketTimeoutException:continue
                    if not raw:raise ConnectionError('connection_closed')
                    event=json.loads(raw);when=clock()
                    if event['type']=='input_audio_buffer.speech_started':self.speech_active=True
                    elif event['type']=='input_audio_buffer.speech_stopped':self.speech_active=False
                    saved=json.loads(json.dumps(event))
                    if saved.get('type')=='response.audio.delta':
                        pcm=base64.b64decode(saved.pop('delta'),validate=True)
                        saved.update(pcm_bytes=len(pcm),sha256=hashlib.sha256(pcm).hexdigest())
                    safe=json.dumps(dict(received_mono=when,event=saved),ensure_ascii=False).replace(self.key,'[REDACTED]')
                    log.write(safe+'\n');log.flush()
                    self.events.put((event,when))
        except Exception as exc:
            if not self.end.is_set():self.error=type(exc).__name__
    def send(self,kind,**data):
        saved=dict(data)
        for field in ('audio','image'):
            if field in saved:
                binary=base64.b64decode(saved.pop(field))
                saved[field+'_bytes']=len(binary);saved[field+'_sha256']=hashlib.sha256(binary).hexdigest()
        self.client_log.write(json.dumps(dict(type=kind,sent_mono=clock(),data=saved),ensure_ascii=False)+'\n')
        self.client_log.flush()
        self.ws.send(json.dumps(dict(type=kind,event_id='trial_'+uuid.uuid4().hex,**data)))
    def wait(self,kind,timeout=15):
        end=clock()+timeout
        while clock()<end:
            event,when=self.next(end)
            if event['type']==kind:return event,when
    def next(self,deadline):
        while clock()<deadline:
            if self.error:raise ConnectionError(self.error)
            try:
                event,when=self.events.get(timeout=min(.1,max(.001,deadline-clock())))
            except queue.Empty:continue
            if event['type']=='error':
                err=event.get('error',{})
                # 错误正文可能回显内容，异常只携带字段与代码；完整脱敏事件另存。
                raise RuntimeError('server_error:'+str(err.get('code'))+':'+str(err.get('param')))
            return event,when
        raise TimeoutError('server_event_timeout')
    def close(self):
        self.end.set();self.ws.close();self.thread.join(2);self.client_log.close()

def run_turn(session,index,raw,image,folder,vad=False,cancel_probe=False):
    sent_start=clock()
    image_sent=False
    for offset in range(0,len(raw),3200):
        session.send('input_audio_buffer.append',audio=base64.b64encode(raw[offset:offset+3200]).decode())
        # VAD开口事件可能重置本轮缓冲；等确认进入本轮后再加图，且必须早于停声。
        if image and not image_sent and (not vad or session.speech_active):
            session.send('input_image_buffer.append',image=base64.b64encode(image).decode())
            image_sent=True
        target=sent_start+min(offset+3200,len(raw))/32000
        time.sleep(max(0,target-clock()))
    input_end=clock()
    if image and not image_sent:raise RuntimeError('image_not_sent_during_active_speech')
    if vad:
        # 送入明确标注的合成尾静音，由云端VAD提交及回复，不人工commit。
        for i in range(12):
            session.send('input_audio_buffer.append',audio=base64.b64encode(bytes(3200)).decode())
            time.sleep(max(0,input_end+(i+1)*.1-clock()))
    else:
        session.send('input_audio_buffer.commit')
        session.wait('input_audio_buffer.committed')
        session.send('response.create')
    sink=TimedNullSink();audio=bytearray();text='';first=None;response=None;rid=None
    deadline=clock()+25;cancel_at=None;late_bytes=0
    try:
        while True:
            event,when=session.next(deadline)
            typ=event['type']
            if typ=='response.created':rid=event['response']['id']
            if event.get('response_id') and rid and event['response_id']!=rid:continue
            if typ=='response.audio.delta':
                pcm=base64.b64decode(event['delta'],validate=True)
                if len(pcm)%2:raise ValueError('unaligned_pcm')
                if cancel_at is not None:
                    late_bytes+=len(pcm);continue
                if pcm and first is None:first=when
                audio.extend(pcm);sink.push(pcm)
                if cancel_probe and pcm:
                    cancel_at=clock();sink.cancel();session.send('response.cancel')
            elif typ=='response.audio_transcript.delta':text+=event.get('delta','')
            elif typ=='response.audio_transcript.done':text=event.get('transcript',text)
            elif typ=='response.done':response=event['response'];break
        if cancel_probe:
            if cancel_at is None or response.get('status')!='cancelled':raise RuntimeError('cancel_not_acknowledged')
            return dict(turn=index,status='cancelled',source='real_cloud_client_cancel_not_voice_interrupt',
                cancel_to_done_ms=round((clock()-cancel_at)*1000,3),late_audio_rejected_bytes=late_bytes,
                sink_events=sink.events,physical_audio=False)
        if image and (response.get('usage',{}).get('input_tokens_details',{}).get('video_tokens',0)<=0):
            raise RuntimeError('visual_input_not_confirmed')
        if response.get('status')!='completed' or not audio:raise RuntimeError('response_not_completed_with_audio')
        sink.finish()
        result=dict(turn=index,status='completed',text=text,response_id=rid,input_seconds=len(raw)/32000,
            input_end_to_first_pcm_ms=round((first-input_end)*1000,3),
            input_end_to_null_sink_start_ms=round((sink.events[0]['mono']-input_end)*1000,3),
            pcm_seconds=len(audio)/48000,pcm_bytes=len(audio),usage=response.get('usage'),sink_events=sink.events,
            null_sink_underrun_gaps_ms=sink.underruns,
            source='real_cloud_audio',physical_audio=False)
        return result
    except Exception:
        sink.cancel();raise
    finally:
        sink.close()
        if audio:
            (folder/f'{index}_reply.pcm').write_bytes(audio)
            with wave.open(str(folder/f'{index}_reply.wav'),'wb') as w:
                w.setnchannels(1);w.setsampwidth(2);w.setframerate(24000);w.writeframes(audio)

def main(vad=False,cancel_probe=False):
    cfg=config();run_id='qwen_rt_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:5]
    folder=ROOT/'数据'/run_id;folder.mkdir(parents=True)
    result=dict(run_id=run_id,model=MODEL,region='cn-beijing',mode=('saved_synthetic_audio_server_vad' if vad else 'saved_synthetic_audio_manual_turns'),
                physical_audio=False,turns=[],config_present={k:bool(v) for k,v in cfg.items()})
    session=None;ws=None
    try:
        if not all(cfg.values()):raise ValueError('missing_configuration')
        space=cfg['DASHSCOPE_WORKSPACE_ID']
        if not re.fullmatch('[A-Za-z0-9-]{1,100}',space):raise ValueError('invalid_workspace_id')
        manifest=json.loads((ROOT/'数据/realtime_inputs/manifest.json').read_text(encoding='utf-8'))
        sample_manifest=json.loads((ROOT/'数据/样本清单.json').read_text(encoding='utf-8'))
        source=ROOT/'数据/自制场景.png'
        if not sample_manifest.get('cloud_upload_authorized') or not any(
            x['sha256']==hashlib.sha256(source.read_bytes()).hexdigest() for x in sample_manifest['samples']):
            raise ValueError('image_not_authorized')
        # 官方实时图片接口要求JPEG；派生图保留PNG来源与摘要。
        from PIL import Image
        import io
        buf=io.BytesIO();Image.open(source).convert('RGB').save(buf,format='JPEG',quality=90)
        image=buf.getvalue()
        if len(base64.b64encode(image))>256*1024:raise ValueError('image_too_large')
        (folder/'input.jpg').write_bytes(image)
        inputs=[]
        for row in manifest:
            path=ROOT/'数据/realtime_inputs'/row['file']
            if not row.get('cloud_upload_authorized') or hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
                raise ValueError('audio_not_authorized')
            with wave.open(str(path)) as w:
                if (w.getframerate(),w.getsampwidth(),w.getnchannels())!=(16000,2,1):raise ValueError('invalid_audio_format')
                inputs.append(w.readframes(w.getnframes()))
        configuration=session_config(vad)
        (folder/'request.json').write_text(json.dumps(dict(model=MODEL,session=configuration,inputs=manifest,
            parent_image_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            jpeg_sha256=hashlib.sha256(image).hexdigest()),ensure_ascii=False,indent=2),encoding='utf-8')
        started=clock()
        ws=websocket.create_connection(f'wss://{space}.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?model={MODEL}',
                header=['Authorization: Bearer '+cfg['DASHSCOPE_API_KEY']],timeout=10,redirect_limit=0)
        ws.settimeout(1)
        session=Session(ws,cfg['DASHSCOPE_API_KEY'],folder)
        session.wait('session.created');session.send('session.update',session=configuration);session.wait('session.updated')
        result['connect_and_config_ms']=round((clock()-started)*1000,3)
        for i,raw in enumerate(inputs,1):
            result['turns'].append(run_turn(session,i,raw,image if i==2 else None,folder,vad,cancel_probe))
            if cancel_probe:break
        result['status']='completed'
    except Exception as exc:
        result.update(status='failed',error_type=type(exc).__name__)
        if isinstance(exc,RuntimeError):result['error_code']=str(exc).replace(cfg['DASHSCOPE_API_KEY'],'[REDACTED]')
        if isinstance(exc,websocket.WebSocketBadStatusException):result['http_status']=exc.status_code
        if isinstance(exc,ValueError):result['error_code']=str(exc)
    finally:
        if session:session.close()
        elif ws:ws.close()
        (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--vad',action='store_true')
    parser.add_argument('--cancel-probe',action='store_true',help='首块语音时主动取消；不等同真人插话')
    args=parser.parse_args();outcome=main(args.vad,args.cancel_probe)
    raise SystemExit(0 if outcome['status']=='completed' else 2)
