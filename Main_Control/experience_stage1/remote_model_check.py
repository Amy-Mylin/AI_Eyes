"""只管理本轮自有模型子进程。限时文件回放后恢复无模型服务状态。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--run-id',default='01',choices=['01','02','03'])
    args=parser.parse_args();root=args.root
    nuo=Path('/home/mylin/Desktop/Nuo')
    for process in Path('/proc').glob('[0-9]*/cmdline'):
        try:first=process.read_bytes().split(b'\0')[0]
        except OSError:continue
        if Path(os.fsdecode(first)).name=='llama-server':
            raise RuntimeError('已有模型服务，需复用其已核端点后再运行')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',8086))
    run=root/'results'/f'nx_async_{args.run_id}'
    run.parent.mkdir(exist_ok=True)
    if run.exists():raise FileExistsError(run)
    logpath=root/'results'/f'model_{args.run_id}.log'
    command=[str(nuo/'third_party/llama.cpp/build/bin/llama-server'),
        '--model',str(nuo/'models/vlm/Qwen3.5-2B-Q4_K_M.gguf'),
        '--mmproj',str(nuo/'testbench/data/models/mmproj-Q8_0.gguf'),
        '--host','127.0.0.1','--port','8086','--ctx-size','4096','--n-gpu-layers','99',
        '--threads','4','--jinja','--alias','qwen35','--parallel','1',
        '--batch-size','256','--ubatch-size','128']
    environment=dict(os.environ,LLAMA_ARG_CACHE_RAM='0',LLAMA_ARG_CTX_CHECKPOINTS='0',
                     LLAMA_ARG_IMAGE_MIN_TOKENS='8')
    started=time.monotonic()
    status=dict(command=command,live_camera=False,real_sound=False)
    with logpath.open('x') as log:
        server=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,env=environment)
        status['pid']=server.pid
        try:
            for _ in range(120):
                if server.poll() is not None:raise RuntimeError('模型子进程退出，请查日志')
                try:
                    with urllib.request.urlopen('http://127.0.0.1:8086/health',timeout=.5) as response:
                        if response.status==200:break
                except OSError:time.sleep(.5)
            else:raise TimeoutError('模型启动超时')
            status['load_seconds']=time.monotonic()-started
            result=subprocess.run([sys.executable,'-B',str(root/'run_async_probe.py'),
                '--data',str(root/'data'),'--module-root',str(root/'modules'),
                '--assets',str(root/'assets'),'--nuo-root',str(nuo),'--out',str(run)],
                cwd=root,capture_output=True,text=True,timeout=100)
            (root/f'results/async_stdout_{args.run_id}.txt').write_text(result.stdout)
            (root/f'results/async_stderr_{args.run_id}.txt').write_text(result.stderr)
            status['returncode']=result.returncode
        finally:
            if server.poll() is None:
                server.terminate()
                try:server.wait(timeout=10)
                except subprocess.TimeoutExpired:server.kill();server.wait(timeout=5)
            status['server_stopped']=server.poll() is not None
            status['elapsed_seconds']=time.monotonic()-started
            status['code_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.py')}
            (root/f'results/model_run_{args.run_id}.json').write_text(json.dumps(status,ensure_ascii=False,indent=2))
    if status.get('returncode')!=0:raise RuntimeError('回放未通过，查看async_stderr.txt')
    print(json.dumps(status))


if __name__=='__main__':main()
