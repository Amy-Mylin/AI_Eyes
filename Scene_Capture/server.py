"""本机离线模型查看；只读取已有模型，不打开相机。"""
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import io, json, time
import numpy as np
from PIL import Image
import renderer as r

ROOT = Path(__file__).resolve().parent.parent

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path != '/render':
            return super().do_GET()
        try:
            q = parse_qs(url.query)
            frame = q.get('frame', ['f00608'])[0]
            pose = r.metadata['views'][frame+'.jpg']
            shift = max(-0.15, min(0.15, float(q.get('shift', ['0'])[0])))
            yaw = max(-12, min(12, float(q.get('yaw', ['0'])[0])))
            R, C = np.array(pose['R']), np.array(pose['C'])
            # 使用相对场景尺度，绝不把 SfM 坐标标成米。
            depth = np.median(((r.xyz-C)@R.T)[:,2])
            C = C + R[0]*depth*shift
            R = r.Rotation.from_euler('y', yaw, degrees=True).as_matrix() @ R
            start = time.perf_counter()
            pc = r.cloud_image(R, C, 248, 440)
            middle = time.perf_counter()
            gs = r.splat_image(R, C, 248, 440)
            end = time.perf_counter()
            out = Image.new('RGB', (496,440));out.paste(pc);out.paste(gs,(248,0))
            buf=io.BytesIO();out.save(buf,format='PNG');data=buf.getvalue()
            self.send_response(200)
            self.send_header('Content-Type','image/png')
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Render-Times',json.dumps({'cloud_ms':round((middle-start)*1000,2),'gaussian_ms':round((end-middle)*1000,2)}))
            self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        except (KeyError, ValueError) as e:
            self.send_error(400,str(e))

if __name__ == '__main__':
    print('离线查看：http://127.0.0.1:8768/Scene_Capture/index.html', flush=True)
    HTTPServer(('127.0.0.1',8768),Handler).serve_forever()
