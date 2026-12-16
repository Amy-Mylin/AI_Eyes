"""仅绑定盒端loopback的阶段一验收页。服务待机不打开相机、声卡或麦克风。"""
import argparse
import asyncio
import hmac
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading
import time

from acceptance_runtime import AcceptanceRun


HTML=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>小鹿智能眼镜</title>
<style>body{font:18px sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#19212d;background:#f5f7fa}button{font:inherit;padding:12px 18px;margin:6px;border-radius:8px;border:1px solid #8995a7;background:white}button:first-child{background:#17623f;color:white}img{max-width:100%;background:#ddd}pre{white-space:pre-wrap;font-size:15px}</style>
<h1>小鹿语音与观察</h1><p>点“开始”后播放欢迎句，随后叫“小鹿”或“小鹿小鹿”提问。当前原地测试请站定并有人保护，每轮最多3分钟。</p>
<div id="buttons"><button data-action="start">开始</button><button data-action="pause">暂停</button><button data-action="resume">继续</button><button data-action="query">这是什么</button><button data-action="scene">前方有什么</button><button data-action="end">结束</button></div>
<p id="status">等待状态</p><img id="frame" alt="开始后显示本轮画面"><pre id="detail"></pre>
<p>听到“我在”后说“前方有什么”，也可以连说“小鹿，前方有什么”。回答后可短时直接追问。可随时说“暂停”“继续”“结束”。</p>
<script>
const token='__TOKEN__';
for(const button of document.querySelectorAll('button')) {
  button.onclick=async()=> {
    const status=document.getElementById('status');
    status.textContent='正在发送操作，请等待计算盒确认';
    try {
      const response=await fetch('/action',{
        method:'POST',
        headers:{'Content-Type':'application/json','X-Stage1-Token':token},
        body:JSON.stringify({action:button.dataset.action}),
        signal:AbortSignal.timeout(4000)
      });
      if(!response.ok) throw new Error(await response.text());
    } catch(error) {
      status.textContent='连接中断，无法确认操作是否送达。请双击桌面的“小鹿智能眼镜”恢复连接；正在验收时可说“结束”。';
      button.disabled=true;
    }
  };
}
setInterval(async()=> {
  try {
    const state=await(await fetch('/state')).json();
    const dialogue={waiting:'正在观察，叫“小鹿”与我对话',listening:'我在听，请说',
      acknowledging:'正在回应唤醒',answering:'正在处理你的问题'}[state.dialogue];
    document.getElementById('status').textContent=state.phase==='observing'&&!state.speaking?
      (dialogue||state.text):state.text;
    document.getElementById('detail').textContent=[
      '相机：'+(state.camera?'已开启':'未开启'),
      '麦克风：'+(state.microphone?'已就绪':'未开启或等待检查'),
      '观察状态：'+(state.observation||'正在准备'),
      '本轮画面：'+(state.seq||0),
      '中央有效深度：'+(state.frame_fresh&&typeof state.depth_valid_fraction==='number'?
        Math.round(state.depth_valid_fraction*100)+'%':'等待新画面'),
      '当前辨认：'+(state.naming?.name||'尚无有效名称'),
      '最近追问：'+(state.query||'无'),
      state.control_warning||''
    ].filter(Boolean).join('\n');
    for(const button of document.querySelectorAll('button')) {
      const action=button.dataset.action;
      button.disabled=action==='start'?!state.can_start:
        !['starting','observing','paused','ending'].includes(state.phase);
    }
    if(state.frame_fresh) document.getElementById('frame').src='/frame?t='+Date.now();
    else document.getElementById('frame').removeAttribute('src');
  } catch(error) {
    document.getElementById('status').textContent='与计算盒连接中断，请双击桌面的“小鹿智能眼镜”。正在验收时可说“结束”，本轮最多3分钟。';
    for(const button of document.querySelectorAll('button')) button.disabled=true;
  }
},700);
</script></html>'''


def serve(port,run=None):
    run=run or AcceptanceRun()
    loop=asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever,daemon=True).start()
    token=secrets.token_urlsafe(24)
    task=None
    command_lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def response(self,data,content_type='application/json; charset=utf-8',status=200):
            self.send_response(status);self.send_header('Content-Type',content_type)
            self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)))
            self.end_headers();self.wfile.write(data)
        def do_GET(self):
            path=self.path.split('?')[0]
            if path=='/':return self.response(HTML.replace('__TOKEN__',token).encode(),'text/html; charset=utf-8')
            fresh=bool(run.state.get('camera') and run.preview and
                       time.monotonic_ns()-run.state.get('last_frame_mono_ns',0)<500_000_000)
            if path=='/state':
                with command_lock:
                    idle = not run.running and (task is None or task.done())
                    state = dict(schema='eyes-stage1-panel.v1',can_start=idle,frame_fresh=fresh,**run.state)
                return self.response(json.dumps(state,ensure_ascii=False).encode())
            if path=='/frame' and fresh:return self.response(run.preview,'image/jpeg')
            self.response(b'not available','text/plain',404)
        def do_POST(self):
            nonlocal task
            host=self.headers.get('Host','')
            if (self.path!='/action' or host.split(':')[0] not in ('localhost','127.0.0.1')
                    or self.headers.get('Origin')!='http://'+host
                    or not hmac.compare_digest(self.headers.get('X-Stage1-Token',''),token)):
                return self.response(b'request rejected','text/plain',403)
            try:
                size=int(self.headers.get('Content-Length',0))
                if not 0<size<=256:raise ValueError('invalid request size')
                action=json.loads(self.rfile.read(size)).get('action')
                with command_lock:
                    if action=='start':
                        if not run.running and (task is None or task.done()):
                            run.stop_requested=False
                            task=asyncio.run_coroutine_threadsafe(run.start(),loop)
                    elif action=='end':
                        if task is not None and not task.done():
                            run.stop_requested=True
                    elif action in ('pause','resume','query','scene'):
                        if run.running and not run.stop_requested:
                            run.commands.put_nowait(action)
                    else:raise ValueError('unknown action')
                self.response(b'{"accepted":true}')
            except Exception as exc:self.response(str(exc).encode(),'text/plain',400)
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    try:server.serve_forever()
    finally:
        run.stop_requested=True
        server.server_close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve',action='store_true')
    parser.add_argument('--port',type=int,default=18861)
    args=parser.parse_args()
    if args.serve:serve(args.port)
    else:print(json.dumps(dict(state='standby_only',camera=False,microphone=False,audio=False)))
