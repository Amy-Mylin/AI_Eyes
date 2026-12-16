"""启动或复用阶段一待机页，保持所有感知与声学设备关闭。"""
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request


def state():
    try:
        with urllib.request.urlopen('http://127.0.0.1:18861/state',timeout=1) as response:
            data=json.load(response)
        if data.get('schema')!='eyes-stage1-panel.v1':raise RuntimeError('18861已被其他程序占用')
        return data
    except OSError:return None


def main():
    existing=state()
    if existing is not None:
        print(json.dumps(existing,ensure_ascii=False));return
    root=Path(__file__).resolve().parent
    log=(root/'results/panel.log').open('a')
    entry=Path('/home/mylin/Desktop/A_Eyes/app.py')
    if not entry.is_file():raise FileNotFoundError('小鹿项目入口尚未部署')
    process=subprocess.Popen([sys.executable,'-B',str(entry),'--serve'],
        cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (root/'results/panel_process.json').write_text(json.dumps(dict(pid=process.pid,script=str(entry))))
    for _ in range(30):
        if process.poll() is not None:raise RuntimeError('待机页退出，请查看panel.log')
        current=state()
        if current is not None:
            print(json.dumps(current,ensure_ascii=False));return
        time.sleep(.1)
    raise TimeoutError('待机页未就绪')


if __name__=='__main__':main()
