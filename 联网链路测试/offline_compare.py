"""盒端自有临时模型子进程，只读取自制图；完成后释放，不触碰日常服务。"""
import asyncio
import json
from pathlib import Path
import socket
import subprocess
import time
import os
import requests

import ask_image
import silent_bridge

ROOT=Path(__file__).resolve().parent

def main():
    config=json.loads(Path('/home/mylin/Downloads/peizhi/experience_stage1/model.json').read_text())
    with socket.socket() as check:
        check.bind(('127.0.0.1',0));port=check.getsockname()[1]
    command=config['command'];command[command.index('--port')+1]=str(port)
    run_id='offline_'+time.strftime('%Y%m%d_%H%M%S')
    folder=ROOT/'数据'/run_id;folder.mkdir(parents=True)
    result=dict(evidence='real_offline_model_synthetic_image',run_id=run_id,command=command)
    with (folder/'model.log').open('w') as log:
        start=time.monotonic()
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,**config['environment']))
        try:
            for _ in range(90):
                if proc.poll() is not None:raise RuntimeError('model_exited')
                try:
                    if requests.get(f'http://127.0.0.1:{port}/health',timeout=.5).status_code==200:break
                except requests.RequestException:pass
                time.sleep(.5)
            else:raise TimeoutError('model_start_timeout')
            result['cold_load_ms']=round((time.monotonic()-start)*1000,3)
            raw=(ROOT/'数据/自制场景.png').read_bytes()
            payload=ask_image.build_payload(raw,'前方有什么？','qwen35')
            result.update(ask_image.request_image(payload,'',folder,timeout=25,
                endpoint=f'http://127.0.0.1:{port}/v1/chat/completions'))
            accepted=result.pop('answer_accepted_mono',None)
            if result['status']=='ok':
                spoken=asyncio.run(silent_bridge.main(dict(text='这张图片里，'+result['text'],run_id=run_id+'_speech')))
                result['answer_to_null_sink_start_ms']=round((spoken['operations'][0]['started_mono']-accepted)*1000,3)
            blank=folder/'blank';blank.mkdir()
            blank_payload=ask_image.build_payload((ROOT/'数据/空白对照.png').read_bytes(),'前方有什么？','qwen35')
            result['blank_control']=ask_image.request_image(blank_payload,'',blank,timeout=25,
                endpoint=f'http://127.0.0.1:{port}/v1/chat/completions')
            result['blank_control'].pop('answer_accepted_mono',None)
        finally:
            proc.terminate()
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
            result['own_model_stopped']=proc.poll() is not None
            (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
