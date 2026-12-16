"""本地HTTP/SSE故障注入；模拟回答绝不记为云端成功。"""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import uuid
from unittest.mock import patch
import contextlib
import io

import ask_image as app

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_POST(self):
        data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        image=data['messages'][1]['content'][0]['image_url']['url']
        self.server.valid_image=base64.b64decode(image.split(',')[1]).startswith(b'\x89PNG')
        if self.path=='/unauthorized':self.send_response(401);self.end_headers();return
        self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
        if self.path=='/timeout':time.sleep(3);return
        try:
            if self.path=='/malformed':self.wfile.write(b'data: invalid\n\n');self.wfile.flush();return
            chunks=['图中有','纸箱、椅子和门。']
            for text in chunks:
                obj=dict(choices=[dict(delta=dict(content=text),finish_reason=None)])
                self.wfile.write(('data: '+json.dumps(obj,ensure_ascii=False)+'\n\n').encode());self.wfile.flush()
            if self.path=='/disconnect':return
            finish='length' if self.path=='/truncated' else 'stop'
            self.wfile.write(('data: '+json.dumps(dict(choices=[dict(delta={},finish_reason=finish)]))+'\n\ndata: [DONE]\n\n').encode());self.wfile.flush()
        except (BrokenPipeError,ConnectionResetError):pass

class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        threading.Thread(target=cls.server.serve_forever,daemon=True).start()
    @classmethod
    def tearDownClass(cls):cls.server.shutdown();cls.server.server_close()
    def call(self,path,timeout=2):
        folder=app.ROOT/'数据'/('fixture_'+path.strip('/')+'_'+uuid.uuid4().hex[:6])
        folder.mkdir()
        payload=app.build_payload((app.ROOT/'数据/自制场景.png').read_bytes(),'前方有什么？','fixture-only')
        result=app.request_image(payload,'fixture-key',Path(folder),timeout=timeout,
            endpoint=f'http://127.0.0.1:{self.server.server_port}{path}')
        self.assertTrue(self.server.valid_image)
        result.pop('answer_accepted_mono',None)
        (folder/'result.json').write_text(json.dumps(dict(evidence='local_HTTP_fixture_not_cloud',**result),ensure_ascii=False,indent=2),encoding='utf-8')
        return result
    def test_real_png_bytes_and_sse(self):
        result=self.call('/ok');self.assertEqual(result['status'],'ok')
        self.assertEqual(result['text'],'图中有纸箱、椅子和门。')
        self.assertIsNotNone(result['request_to_first_sentence_ms'])
    def test_auth_failure(self):self.assertEqual(self.call('/unauthorized')['status'],'http_401')
    def test_total_deadline(self):
        start=time.monotonic();self.assertEqual(self.call('/timeout',1)['status'],'total_timeout')
        self.assertLess(time.monotonic()-start,2)
    def test_disconnect_no_delivery(self):self.assertEqual(self.call('/disconnect')['status'],'stream_closed_without_done')
    def test_invalid_stream(self):self.assertEqual(self.call('/malformed')['status'],'invalid_stream')
    def test_truncated_not_accepted(self):self.assertEqual(self.call('/truncated')['status'],'incomplete_answer')
    def test_connection_refused(self):
        folder=app.ROOT/'数据'/('fixture_refused_'+uuid.uuid4().hex[:6]);folder.mkdir()
        import socket
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            result=app.request_image(app.build_payload(b'png','前方有什么？','fixture-only'),'',folder,
                                     timeout=5,endpoint=f'http://127.0.0.1:{port}/')
        self.assertEqual(result['status'],'network_unavailable')
        result.pop('answer_accepted_mono',None)
        (folder/'result.json').write_text(json.dumps(dict(evidence='local_HTTP_fixture_not_cloud',**result),ensure_ascii=False,indent=2),encoding='utf-8')
    def test_missing_config_no_request_or_speech(self):
        with patch.object(app,'env_config',return_value={'ARK_API_KEY':'','ARK_MODEL':''}), \
             patch.object(app,'request_image') as network, patch.object(app.subprocess,'run') as speech, \
             contextlib.redirect_stdout(io.StringIO()):
            result=app.run(app.ROOT/'数据/自制场景.png','前方有什么？',silent=True)
        self.assertEqual(result['status'],'missing_configuration')
        network.assert_not_called();speech.assert_not_called()
    def test_network_failures_do_not_speak(self):
        for status in ['total_timeout','network_unavailable','stream_closed_without_done','incomplete_answer']:
            with patch.object(app,'env_config',return_value={'ARK_API_KEY':'fixture','ARK_MODEL':'fixture'}), \
                 patch.object(app,'request_image',return_value=dict(status=status,evidence='local_failure_fixture_not_cloud')), \
                 patch.object(app.subprocess,'run') as speech, contextlib.redirect_stdout(io.StringIO()):
                result=app.run(app.ROOT/'数据/自制场景.png','前方有什么？',silent=True)
            self.assertEqual(result['status'],status);speech.assert_not_called()

if __name__=='__main__':unittest.main(verbosity=2)
