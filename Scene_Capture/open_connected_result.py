"""仅在本机打开已保存的三维场景；不调用摄像头。"""
from pathlib import Path
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from functools import partial
import urllib.request,threading,webbrowser
root=Path(__file__).resolve().parent/'connected_view';url='http://127.0.0.1:34740/'
try:
    with urllib.request.urlopen(url,timeout=2) as response:existing='连续空间重建' in response.read().decode('utf8')
except OSError:existing=False
if existing:webbrowser.open(url);print(url)
else:
    server=ThreadingHTTPServer(('127.0.0.1',34740),partial(SimpleHTTPRequestHandler,directory=str(root)))
    threading.Thread(target=server.serve_forever,daemon=True).start();webbrowser.open(url)
    print('三维查看服务已启动。查看期间请保留此窗口，结束后可关闭。\n'+url)
    try:threading.Event().wait()
    except KeyboardInterrupt:server.shutdown()
