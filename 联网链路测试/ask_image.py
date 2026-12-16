"""独立单图问答试验。默认只接受清单批准的图片，不接正式入口或物理音频。"""
import argparse
import base64
from datetime import datetime
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import subprocess
import time
import uuid

import requests

ROOT = Path(__file__).resolve().parent
ENDPOINT = 'https://ark.cn-beijing.volces.com/api/v3/chat/completions'
PROMPT = ('只描述这张保存图片中清楚可见的一至三种主要物体，中央优先，用一句简短中文回答。'
          '看不清或空白就明确说看不清。不要推测距离、通行安全或给出行动指令。')

def env_config():
    result = {k: os.environ.get(k, '') for k in ('ARK_API_KEY', 'ARK_MODEL')}
    # 桌面应用启动后新设的用户环境变量不会自动进入旧进程，只读取这两个约定项。
    if os.name == 'nt':
        import winreg
        for hive, key in [(winreg.HKEY_CURRENT_USER, 'Environment'),
                          (winreg.HKEY_LOCAL_MACHINE, r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment')]:
            try:
                with winreg.OpenKey(hive, key) as handle:
                    for name in result:
                        if not result[name]:
                            try: result[name] = winreg.QueryValueEx(handle, name)[0]
                            except OSError: pass
            except OSError: pass
    return result

def build_payload(image, question, model):
    return dict(model=model, stream=True, max_tokens=160, temperature=0, thinking={'type': 'disabled'},
        messages=[dict(role='system', content=PROMPT), dict(role='user', content=[
            dict(type='image_url', image_url=dict(url='data:image/png;base64,'+base64.b64encode(image).decode())),
            dict(type='text', text=question)])])

def _worker(endpoint, key, payload, timeout, events):
    """子进程隔离网络调用；父进程实施包含持续滴流的总截止。"""
    try:
        # 禁止重定向，避免把鉴权头转发给其他地址。
        with requests.post(endpoint, json=payload, headers={'Authorization': 'Bearer '+key},
                           stream=True, timeout=(min(5, timeout), timeout), allow_redirects=False) as response:
            events.put(('http', response.status_code, time.monotonic()))
            if response.status_code != 200:
                # 只记录状态码，服务端任意报错正文可能回显密钥或图片。
                events.put(('error', 'http_'+str(response.status_code), time.monotonic()))
                return
            response.encoding = 'utf-8'
            for line in response.iter_lines(chunk_size=1, decode_unicode=True):
                if line.startswith('data:'):
                    value=line[5:].strip()
                    if key: value=value.replace(key, '[REDACTED]')
                    events.put(('sse', value, time.monotonic()))
                    if value == '[DONE]': return
            events.put(('error', 'stream_closed_without_done', time.monotonic()))
    except requests.Timeout:
        events.put(('error', 'network_timeout', time.monotonic()))
    except requests.RequestException:
        events.put(('error', 'network_unavailable', time.monotonic()))

def request_image(payload, key, folder, *, timeout=20, endpoint=ENDPOINT):
    saved=json.loads(json.dumps(payload))
    image=saved['messages'][1]['content'][0]['image_url']
    image['url']='[图片Base64省略；原始PNG及SHA256见样本清单]'
    (folder/'request.json').write_text(json.dumps(dict(endpoint=endpoint,payload=saved,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),ensure_ascii=False,indent=2),encoding='utf-8')
    started=time.monotonic()
    context=mp.get_context('spawn'); events=context.Queue()
    worker=context.Process(target=_worker, args=(endpoint,key,payload,timeout,events))
    worker.start()
    text=''; first_token=None; first_sentence=None; status='total_timeout'; finish=None
    raw=[]; usage=None; http=None
    try:
        while time.monotonic()-started < timeout:
            try: kind, value, when=events.get(timeout=min(.1,max(.001,timeout-(time.monotonic()-started))))
            except queue.Empty:
                if not worker.is_alive():
                    status='worker_exited'; break
                continue
            elapsed=round((when-started)*1000,3)
            if kind=='http': http=value; continue
            if kind=='error': status=value; break
            raw.append(dict(received_ms=elapsed, data=value))
            if value=='[DONE]':
                status='ok' if text.strip() and finish=='stop' else 'incomplete_answer'
                break
            try:
                data=json.loads(value)
                usage=data.get('usage') or usage
                choices=data.get('choices') or []
                if choices:
                    chunk=choices[0].get('delta',{}).get('content') or ''
                    if not isinstance(chunk,str): raise ValueError()
                    text+=chunk
                    if chunk.strip() and first_token is None: first_token=elapsed
                    if first_sentence is None and re.search(r'[。！？!?]',text) and re.search(r'[\u4e00-\u9fff]',text):
                        first_sentence=elapsed
                    finish=choices[0].get('finish_reason') or finish
            except (ValueError,TypeError,KeyError): status='invalid_stream'; break
    finally:
        if worker.is_alive(): worker.terminate()
        worker.join(3)
        events.close()
    (folder/'response_sse.jsonl').write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in raw),encoding='utf-8')
    completed=time.monotonic()
    # 必须收到完整结束标记；半句、截断和错误均不交给播报。
    if status=='ok' and (not re.search(r'[\u4e00-\u9fff]',text) or len(text)>300): status='invalid_answer'
    return dict(status=status, text=text, http_status=http, finish_reason=finish, usage=usage,
        request_to_first_content_ms=first_token, request_to_first_sentence_ms=first_sentence,
        request_to_complete_ms=round((completed-started)*1000,3),
        answer_accepted_mono=completed, timeout_s=timeout, automatic_retry=False)

def run(image, question, *, timeout=20, silent=False):
    run_id=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
    folder=ROOT/'数据'/run_id; folder.mkdir(parents=True)
    config=env_config()
    result=dict(run_id=run_id, evidence='real_cloud_attempt', physical_audio=False,
                image=str(image.resolve()), question=question, endpoint=ENDPOINT)
    try:
        raw=image.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
        manifest=json.loads((ROOT/'数据/样本清单.json').read_text(encoding='utf-8'))
        if not manifest.get('cloud_upload_authorized') or not any(x['sha256']==digest for x in manifest['samples']):
            raise ValueError('image_not_authorized_in_manifest')
        if not raw.startswith(b'\x89PNG\r\n\x1a\n') or len(raw)>5*1024*1024: raise ValueError('invalid_png')
        result['image_sha256']=digest
        missing=[k for k,v in config.items() if not v]
        result['config_present']={k:bool(v) for k,v in config.items()}
        if missing:
            result.update(status='missing_configuration', missing=missing, evidence='not_called')
        else:
            payload=build_payload(raw,question,config['ARK_MODEL'])
            result['model']=config['ARK_MODEL']
            result.update(request_image(payload,config['ARK_API_KEY'],folder,timeout=timeout))
            if result['status']=='ok' and silent:
                accepted=result['answer_accepted_mono']
                reply=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5','ai-eyes',
                    '/home/mylin/Desktop/Nuo/.venv/bin/python',
                    '/home/mylin/Desktop/Eyes/cloud_image_trial/silent_bridge.py'],
                    input=json.dumps(dict(text='这张图片里，'+result['text'],run_id=run_id)),
                    capture_output=True,text=True,encoding='utf-8',timeout=50)
                if reply.returncode: result['playback']={'status':'bridge_failed'}
                else:
                    result['playback']=json.loads(reply.stdout)
                    result['answer_to_bridge_return_ms']=round((time.monotonic()-accepted)*1000,3)
                    # 含SSH返回传输误差；不能命名为耳机首声或精确跨机起播延迟。
                    result['estimated_answer_to_null_sink_start_ms']=round(result['answer_to_bridge_return_ms']-result['playback']['start_to_return_ms'],3)
    except (OSError,ValueError,subprocess.TimeoutExpired) as error:
        result.update(status='local_failure', failure_type=type(error).__name__)
        if str(error) in ('image_not_authorized_in_manifest','invalid_png'):
            result['failure_code']=str(error)
    result.pop('answer_accepted_mono',None)
    (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path,default=ROOT/'数据/自制场景.png')
    parser.add_argument('--question',default='前方有什么？',choices=['前方有什么？','这是什么？'])
    parser.add_argument('--timeout',type=float,default=20)
    parser.add_argument('--silent',action='store_true',help='完整云端回答转盒端独立静音出口')
    args=parser.parse_args()
    if not 1<=args.timeout<=60: parser.error('timeout 必须在1至60秒之间')
    outcome=run(args.image,args.question,timeout=args.timeout,silent=args.silent)
    success=outcome['status']=='ok' and (not args.silent or outcome.get('playback',{}).get('status')=='completed')
    raise SystemExit(0 if success else 2)
