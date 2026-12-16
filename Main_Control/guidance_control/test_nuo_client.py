"""独立 loopback 合同夹具；不连接 Nuo 进程或音频设备。"""

import asyncio
import unittest

from nuo_client import NuoClient, mono_ms


class NuoClientTest(unittest.IsolatedAsyncioTestCase):
    async def test_local_status_after_disconnect_needs_no_network(self):
        await self.client.close()
        for _ in range(20):
            await self.client.publish([{'type':'guidance.status','data':{'output_stop':'unknown'}}])
        self.assertFalse(self.client.ready)

    async def asyncSetUp(self):
        self.receipts = []
        self.wire = []
        self.server = await asyncio.start_server(self.peer, "127.0.0.1", 0)
        self.client = NuoClient("127.0.0.1", self.server.sockets[0].getsockname()[1],
                                instance_id="fixture-main", clock_id="fixture-clock",
                                evidence_mode="synthetic", on_receipt=self.receipts_append)
        await self.client.connect()

    async def asyncTearDown(self):
        await self.client.close()
        self.server.close()
        await self.server.wait_closed()
        await asyncio.sleep(0)

    async def receipts_append(self, message):
        self.receipts.append(message)

    async def peer(self, reader, writer):
        async def send(message):
            import json
            raw = json.dumps(message).encode()
            writer.write(len(raw).to_bytes(4, "big") + raw)
            await writer.drain()

        async def recv():
            import json
            size = int.from_bytes(await reader.readexactly(4), "big")
            return json.loads(await reader.readexactly(size))

        async def handler():
            try:
                while True:
                    msg = await recv()
                    self.wire.append(msg)
                    if msg["type"] == "capabilities.get":
                        await send({"schema_version": "interaction.v0.1", "type": "capabilities.result",
                                    "message_id": "peer-cap-1", "reply_to": msg["message_id"],
                                    "request_id": msg["request_id"], "session_id": None,
                                    "producer": {"role": "interaction", "instance_id": "fixture-nuo"},
                                    "clock_id": "fixture-clock", "timestamp_mono_ms": mono_ms(),
                                    "evidence_mode": "synthetic", "status": "ok", "error": None,
                                    "data": {"supported_versions": ["interaction.v0.1"],
                                             "capabilities": {"contract": True,
                                                              "guidance_single_segment": True,
                                                              "guidance_refresh": True}}})
            except asyncio.IncompleteReadError:
                pass

        try:
            await handler()
        finally:
            writer.close()
            await writer.wait_closed()

    def event(self, event_id, expiry):
        return {"schema_version": "interaction.v0.1", "type": "guidance.event",
                "message_id": f"msg-{event_id}", "reply_to": None, "request_id": None,
                "session_id": None, "producer": {"role": "test_fixture", "instance_id": "fixture-main"},
                "clock_id": "fixture-clock", "timestamp_mono_ms": mono_ms(),
                "evidence_mode": "synthetic",
                "data": {"event_id": event_id, "sequence": 1, "priority": "emergency",
                         "issued_mono_ms": mono_ms(), "valid_until_mono_ms": expiry,
                         "state_id": "real-replay-frame-1", "text": "请先停下",
                         "interrupt_policy": "preempt_ordinary", "supersedes_event_id": None}}

    async def test_original_deadline_and_stable_event_id(self):
        event = self.event("danger-1", mono_ms() + 500)
        await self.client.publish([event, event])
        for _ in range(10):
            if any(x["type"] == "guidance.event" for x in self.wire):
                break
            await asyncio.sleep(.01)
        self.assertEqual([x["data"]["event_id"] for x in self.wire
                          if x["type"] == "guidance.event"], ["danger-1"])
        stale = self.event("danger-stale", mono_ms() - 1)
        await self.client.publish([stale])
        self.assertNotIn("danger-stale", self.client._sent_events)
        cancel = {"schema_version": "interaction.v0.1", "type": "output.cancel",
                  "message_id": "stale-cancel", "request_id": "stale-cancel-req", "reply_to": None,
                  "session_id": None, "producer": {"role": "test_fixture", "instance_id": "fixture-main"},
                  "clock_id": "fixture-clock", "timestamp_mono_ms": mono_ms(),
                  "deadline_mono_ms": mono_ms() + 1000, "evidence_mode": "synthetic",
                  "data": {"scope": "guidance_event", "target_request_id": None,
                           "target_event_id": "danger-stale", "old_generation": None,
                           "new_generation": None, "reason": "expired_event"}}
        await self.client.publish([cancel])
        self.assertTrue(any(row["state"] == "not_sent_stale" for row in self.client.delivery_log))
        self.assertFalse(any(x.get("message_id") == "stale-cancel" for x in self.wire))
        self.assertEqual(self.client._sent_events["danger-1"]["data"]["valid_until_mono_ms"],
                         event["data"]["valid_until_mono_ms"])

    async def test_cancel_result_exact_match_and_estimated_is_unconfirmed(self):
        await self.client.publish([self.event("danger-2", mono_ms() + 500)])
        cancel = {"schema_version": "interaction.v0.1", "type": "output.cancel",
                  "message_id": "cancel-msg-1", "request_id": "cancel-req-1", "reply_to": None,
                  "session_id": None, "producer": {"role": "test_fixture", "instance_id": "fixture-main"},
                  "clock_id": "fixture-clock", "timestamp_mono_ms": mono_ms(),
                  "deadline_mono_ms": mono_ms() + 1000, "evidence_mode": "synthetic",
                  "data": {"scope": "guidance_event", "target_request_id": None,
                           "target_event_id": "danger-2", "old_generation": None,
                           "new_generation": None, "reason": "expired_event"}}
        await self.client.publish([cancel])
        response = {"schema_version": "interaction.v0.1", "type": "output.cancel.result",
                    "message_id": "peer-reply", "request_id": "cancel-req-1", "reply_to": "wrong",
                    "session_id": None, "producer": {"role": "interaction", "instance_id": "fixture-nuo"},
                    "clock_id": "fixture-clock", "timestamp_mono_ms": mono_ms(),
                    "evidence_mode": "synthetic", "status": "ok", "error": None,
                    "data": {"device_stopped": True, "queue_cleared": True,
                             "compute_ended": True, "basis": "estimated", "reason_code": None}}
        await self.client._accept(response)
        self.assertFalse(any(x["type"] == "output.cancel.result" for x in self.receipts))
        response["reply_to"] = "cancel-msg-1"
        await self.client._accept(response)
        await self.client._receipt_queue.join()
        receipt = [x for x in self.receipts if x["type"] == "output.cancel.result"][-1]
        self.assertEqual(receipt["data"]["target_event_id"], "danger-2")
        self.assertFalse(receipt["data"]["device_stopped"])
        self.assertTrue(receipt["data"]["background_compute_exited"])

    async def test_estimated_stop_only_for_explicit_synthetic_memory_fixture(self):
        with self.assertRaisesRegex(ValueError, '真实输出'):
            NuoClient('127.0.0.1', 1, instance_id='live', clock_id='boot',
                      evidence_mode='live', on_receipt=self.receipts_append,
                      allow_synthetic_memory_stop=True)
        await self.client.close()
        self.client = NuoClient('127.0.0.1', self.server.sockets[0].getsockname()[1],
            instance_id='fixture-main', clock_id='fixture-clock',
            evidence_mode='synthetic', on_receipt=self.receipts_append,
            allow_synthetic_memory_stop=True)
        await self.client.connect()
        await self.client.publish([self.event('memory-1', mono_ms() + 500)])
        cancel = {'schema_version':'interaction.v0.1','type':'output.cancel',
            'message_id':'memory-cancel-1','request_id':'memory-request-1',
            'reply_to':None,'session_id':None,
            'producer':{'role':'test_fixture','instance_id':'fixture-main'},
            'clock_id':'fixture-clock','timestamp_mono_ms':mono_ms(),
            'deadline_mono_ms':mono_ms()+1000,'evidence_mode':'synthetic',
            'data':{'scope':'guidance_event','target_request_id':None,
                    'target_event_id':'memory-1','old_generation':None,
                    'new_generation':None,'reason':'policy_basis_withdrawn'}}
        await self.client.publish([cancel])
        result = {'schema_version':'interaction.v0.1','type':'output.cancel.result',
            'message_id':'peer-memory-stop','reply_to':'memory-cancel-1',
            'request_id':'memory-request-1','session_id':None,
            'producer':{'role':'interaction','instance_id':'fixture-nuo'},
            'clock_id':'fixture-clock','timestamp_mono_ms':mono_ms(),
            'evidence_mode':'synthetic','status':'ok','error':None,
            'data':{'device_stopped':True,'queue_cleared':True,
                    'compute_ended':False,'basis':'estimated'}}
        await self.client._accept(result)
        await self.client._receipt_queue.join()
        receipt = [item for item in self.receipts
                   if item.get('type') == 'output.cancel.result'][-1]
        self.assertTrue(receipt['data']['device_stopped'])
        self.assertEqual(receipt['data']['basis'], 'estimated')

    async def test_playback_source_and_peer_are_checked(self):
        await self.client.publish([self.event("danger-3", mono_ms() + 500)])
        status = {"schema_version": "interaction.v0.1", "type": "playback.status",
                  "message_id": "playback-1", "request_id": None, "reply_to": None,
                  "session_id": None, "producer": {"role": "interaction", "instance_id": "fixture-nuo"},
                  "clock_id": "fixture-clock", "timestamp_mono_ms": mono_ms(),
                  "evidence_mode": "synthetic",
                  "data": {"source_event_id": "unknown", "source_request_id": None,
                           "utterance_id": "u1", "segment_index": 0, "generation": None,
                           "priority": "emergency", "state": "started",
                           "occurred_mono_ms": mono_ms(), "start_basis": "estimated",
                           "reason_code": None}}
        await self.client._accept(status)
        self.assertFalse(any(x["type"] == "playback.status" for x in self.receipts))
        status["data"]["source_event_id"] = "danger-3"
        status["producer"]["instance_id"] = "other-peer"
        await self.client._accept(status)
        self.assertFalse(any(x["type"] == "playback.status" for x in self.receipts))
        status["producer"]["instance_id"] = "fixture-nuo"
        await self.client._accept(status)
        await self.client._receipt_queue.join()
        self.assertEqual([x["type"] for x in self.receipts].count("playback.status"), 1)

    async def test_reconnect_waits_for_new_handshake(self):
        old_handshake = self.client._handshake_done
        await self.client.close()
        await self.client.connect()
        self.assertIsNot(self.client._handshake_done, old_handshake)
        self.assertTrue(self.client.ready)
        self.assertEqual(self.client.peer_instance, "fixture-nuo")
        self.assertTrue(any(x.get("data", {}).get("guidance_single_segment") is True
                            for x in self.receipts if x.get("type") == "capabilities.result"))

    async def test_receipt_callback_can_publish_without_blocking_reader(self):
        await self.client.publish([self.event("first", mono_ms() + 1000)])
        async def callback(message):
            if message["type"] == "playback.status":
                await self.client.publish([self.event("second", mono_ms() + 1000)])
        self.client.on_receipt = callback
        status = {"schema_version": "interaction.v0.1", "type": "playback.status",
                  "message_id": "p1", "request_id": None, "reply_to": None, "session_id": None,
                  "producer": {"role": "interaction", "instance_id": "fixture-nuo"},
                  "clock_id": "fixture-clock", "timestamp_mono_ms": mono_ms(),
                  "evidence_mode": "synthetic",
                  "data": {"source_event_id": "first", "source_request_id": None,
                           "utterance_id": "u1", "segment_index": 0, "generation": None,
                           "priority": "emergency", "state": "started",
                           "occurred_mono_ms": mono_ms(), "start_basis": "estimated",
                           "reason_code": None}}
        await self.client._accept(status)
        await asyncio.wait_for(self.client._receipt_queue.join(), 1)
        self.assertIn("second", self.client._sent_events)

    async def test_refresh_requires_both_capabilities_and_keeps_first_identity(self):
        first = self.event("risk-segment", mono_ms() + 300)
        await self.client.publish([first])
        update = {**first, "message_id": "risk-refresh-1",
                  "data": {**first["data"], "sequence": 2,
                           "valid_until_mono_ms": mono_ms() + 450, "refresh": True}}
        with self.assertRaisesRegex(ValueError, "未协商"):
            await self.client.publish([update])
        await self.client.close()
        self.client = NuoClient("127.0.0.1", self.server.sockets[0].getsockname()[1],
                                instance_id="fixture-main", clock_id="fixture-clock",
                                evidence_mode="synthetic", on_receipt=self.receipts_append,
                                guidance_refresh=True)
        await self.client.connect()
        self.assertTrue(self.client.guidance_refresh_ready)
        first = self.event("risk-segment", mono_ms() + 300)
        await self.client.publish([first])
        update = {**first, "message_id": "risk-refresh-2",
                  "data": {**first["data"], "sequence": 2,
                           "valid_until_mono_ms": mono_ms() + 450, "refresh": True}}
        await self.client.publish([update, update])
        self.assertEqual(self.client._event_sequence["risk-segment"], 2)
        self.assertEqual(self.client._sent_events["risk-segment"], first)
        self.assertTrue(any(x["state"] == "refreshed" for x in self.client.delivery_log))
        bad = {**update, "message_id": "risk-refresh-3",
               "data": {**update["data"], "sequence": 3, "text": "改写的停步句"}}
        with self.assertRaisesRegex(ValueError, "身份"):
            await self.client.publish([bad])
        status = {"schema_version": "interaction.v0.1", "type": "playback.status",
                  "message_id": "done", "request_id": None, "reply_to": None,
                  "session_id": None, "producer": {"role": "interaction", "instance_id": "fixture-nuo"},
                  "clock_id": "fixture-clock", "timestamp_mono_ms": mono_ms(),
                  "evidence_mode": "synthetic",
                  "data": {"source_event_id": "risk-segment", "source_request_id": None,
                           "utterance_id": "u1", "segment_index": 0, "generation": None,
                           "priority": "emergency", "state": "completed",
                           "occurred_mono_ms": mono_ms(), "start_basis": None,
                           "reason_code": None}}
        await self.client._accept(status)
        newer = {**update, "message_id": "risk-refresh-4",
                 "data": {**update["data"], "sequence": 4,
                          "valid_until_mono_ms": mono_ms() + 500}}
        await self.client.publish([newer])
        self.assertEqual(self.client._event_sequence["risk-segment"], 2)

    async def test_navigation_refresh_keeps_one_event_and_does_not_rewrite_side(self):
        await self.client.close()
        self.client = NuoClient("127.0.0.1", self.server.sockets[0].getsockname()[1],
                                instance_id="fixture-main", clock_id="fixture-clock",
                                evidence_mode="synthetic", on_receipt=self.receipts_append,
                                guidance_refresh=True)
        await self.client.connect()
        first = self.event("chair-a-right", mono_ms() + 300)
        first['data'].update(priority='navigation', text='前方有障碍，建议从右侧绕。',
                             interrupt_policy='replace_navigation')
        await self.client.publish([first])
        update = {**first, 'message_id': 'chair-a-right-refresh',
                  'data': {**first['data'], 'sequence': 2,
                           'valid_until_mono_ms': mono_ms() + 450, 'refresh': True}}
        await self.client.publish([update])
        self.assertEqual(self.client._event_sequence['chair-a-right'], 2)
        self.assertEqual(self.client._sent_events['chair-a-right'], first)
        changed = {**update, 'message_id': 'chair-a-wrong-side',
                   'data': {**update['data'], 'sequence': 3,
                            'text': '前方有障碍，建议从左侧绕。'}}
        with self.assertRaisesRegex(ValueError, '身份'):
            await self.client.publish([changed])

    async def test_expired_first_is_tombstone_and_cancel_stays_local(self):
        await self.client.close()
        self.client = NuoClient("127.0.0.1", self.server.sockets[0].getsockname()[1],
                                instance_id="fixture-main", clock_id="fixture-clock",
                                evidence_mode="synthetic", on_receipt=self.receipts_append,
                                guidance_refresh=True)
        await self.client.connect()
        stale = self.event("gone", mono_ms() - 1)
        await self.client.publish([stale])
        update = {**stale, "message_id": "gone-refresh",
                  "data": {**stale["data"], "sequence": 2,
                           "valid_until_mono_ms": mono_ms() + 300, "refresh": True}}
        with self.assertRaisesRegex(ValueError, "孤立刷新"):
            await self.client.publish([update])
        cancel = {"schema_version": "interaction.v0.1", "type": "output.cancel",
                  "message_id": "gone-cancel", "request_id": "gone-req", "reply_to": None,
                  "session_id": None, "producer": {"role": "test_fixture", "instance_id": "fixture-main"},
                  "clock_id": "fixture-clock", "timestamp_mono_ms": mono_ms(),
                  "deadline_mono_ms": mono_ms() + 1000, "evidence_mode": "synthetic",
                  "data": {"scope": "guidance_event", "target_request_id": None,
                           "target_event_id": "gone", "old_generation": None,
                           "new_generation": None, "reason": "expired_event"}}
        await self.client.publish([cancel])
        self.assertTrue(any(x["state"] == "not_sent_stale" for x in self.client.delivery_log))


if __name__ == "__main__":
    unittest.main()
