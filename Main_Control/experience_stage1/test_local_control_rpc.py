"""真实Unix口令传输回归，检查“是什么”的请求编号及受理状态，不启设备。"""
import asyncio
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from acceptance_runtime import local_control_reply


class ReplyTests(unittest.TestCase):
    def test_success_and_error_keep_request_id(self):
        self.assertEqual(local_control_reply('query-3')['request_id'],'query-3')
        self.assertEqual(local_control_reply('query-3',error='expired')['request_id'],'query-3')

    def test_not_prematurely_completed(self):
        self.assertEqual(local_control_reply('query-3')['data']['operation_state'],'pending')


class RpcTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(hasattr(asyncio,'start_unix_server') and Path('/proc').exists(),'Linux私有口令传输')
    async def test_existing_microphone_sender_accepts_reply(self):
        path=Path(__file__).resolve().parent/'modules/serve_control_mic.py'
        spec=importlib.util.spec_from_file_location('stage1_rpc_mic',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        async def receive(reader,writer):
            request=json.loads(await reader.readline())
            writer.write((json.dumps(local_control_reply(request['request_id']))+'\n').encode())
            await writer.drain();writer.close()
        with tempfile.TemporaryDirectory() as folder:
            sock=Path(folder)/'test.sock'
            server=await asyncio.start_unix_server(receive,path=str(sock))
            try:
                reply=await module.send_intent(dict(request_id='asr-query-3',data=dict(final_transcript='是什么')),str(sock))
                self.assertEqual(reply['status'],'ok')
                self.assertEqual(reply['request_id'],'asr-query-3')
            finally:
                server.close();await server.wait_closed()


if __name__=='__main__':unittest.main()
