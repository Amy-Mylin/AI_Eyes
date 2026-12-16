"""复用正式合同校验器检查告知、刷新和取消的完整字段。"""
from pathlib import Path
import sys
import time
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent/'review_inputs/source_v001/src'))
from aieyes.contract.schema import parse_message
from contract_output import ContractOutput


class Client:
    instance_id='stage1-test'
    clock_id='test-clock'
    def __init__(self,mode):self.evidence_mode=mode;self.messages=[]
    async def publish(self,messages):
        for message in messages:parse_message(message)
        self.messages.extend(messages)


class SchemaTests(unittest.IsolatedAsyncioTestCase):
    async def check_mode(self,mode):
        client=Client(mode);output=ContractOutput(client,lambda x:None,parse_message)
        now=time.monotonic_ns()
        fact=dict(sourceRef='test-frame',observedNs=now,deadlineNs=now+500_000_000)
        await output.maintain('前方有障碍物。','one',fact)
        newer=dict(fact,observedNs=now+1_000_000,deadlineNs=now+501_000_000)
        await output.maintain(None,'one',newer)
        await output.cancel('test_complete')
        self.assertEqual(len(client.messages),3)
        self.assertEqual(client.messages[0]['data']['issued_mono_ms'],client.messages[1]['data']['issued_mono_ms'])
    async def test_live(self):await self.check_mode('live')
    async def test_replay(self):await self.check_mode('replay')


if __name__=='__main__':unittest.main()
