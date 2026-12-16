"""只用电脑上已经保存的模型、原图和标注复查，不需要计算盒、外网或相机。"""
import argparse
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit
from notebook_http import dispatch,json_response
from route_notebook import SESSION,session_folder


HERE=Path(__file__).resolve().parent
INDEX=HERE.parent/'captures/refined-index'


def folders():
    result={}
    for f in sorted(INDEX.glob('*.json')):
        entry=json.loads(f.read_text(encoding='utf8'));path=Path(entry['directory']).resolve()
        if not SESSION.fullmatch(entry['id']) or path.name!=entry['id']:continue
        for name in (entry['id'],entry['original']):
            if not SESSION.fullmatch(name):continue
            candidate=path.parent/name
            if (candidate/'summary.json').is_file() and (candidate/'tracking.jsonl').is_file():result[name]=candidate
    return result


def catalog():
    result=[]
    for name,d in sorted(folders().items(),reverse=True):
        s=json.loads((d/'summary.json').read_text(encoding='utf8'));a=d/'route_review/annotations.json'
        title=json.loads(a.read_text(encoding='utf8')).get('name') if a.is_file() else None
        result.append(dict(id=name,name=title,mode=s['mode'],seconds=s.get('capture_seconds',s['elapsed_s'])))
    return result


def selected(name):
    d=folders().get(name)
    if d is None:raise ValueError('当前电脑没有这份已存模型')
    return session_folder(d.parent,name)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(HERE/'web'),**kwargs)
    def log_message(self,*_):pass
    def do_GET(self):
        path=urlsplit(self.path).path
        if path in ('/state','/runtime'):
            json_response(self,dict(pc_library=True,can_edit=False,can_replay=False));return
        if path in ('/','/index.html'):
            self.send_response(302);self.send_header('Location','/routes.html');self.end_headers();return
        if dispatch(self,None,list_records=catalog,resolve_record=selected):return
        super().do_GET()
    def do_POST(self):
        if urlsplit(self.path).path.endswith('/point') and dispatch(self,None,resolve_record=selected):return
        json_response(self,dict(error='本机查看器提供已存结果，编辑入口位于盒端复查页'),405)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=34747);args=p.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:server.serve_forever()
