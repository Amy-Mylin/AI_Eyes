"""主控到 Nuo 的 interaction.v0.1 输出连接；仅传输，不产生行走判断。"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import socket
import time
import uuid
from typing import Awaitable, Callable


def mono_ms() -> int:
    return time.monotonic_ns() // 1_000_000


class NuoClient:
    """连接 Nuo 合同服务；调用者显式提供地址、时钟域和控制器回调。"""

    def __init__(self, host: str, port: int, *, instance_id: str, clock_id: str,
                 on_receipt: Callable[[dict], Awaitable[None]],
                 evidence_mode: str = "live", max_bytes: int = 4 * 1024 * 1024,
                 guidance_refresh: bool = False,
                 on_local_status: Callable[[dict], Awaitable[None]] | None = None,
                 allow_synthetic_memory_stop: bool = False):
        if evidence_mode not in {"live", "synthetic", "replay"} or not clock_id:
            raise ValueError("证据模式或时钟域无效")
        if allow_synthetic_memory_stop and evidence_mode != "synthetic":
            raise ValueError("内存静音回执只准显式合成夹具，不能用于真实输出")
        self.host, self.port = host, port
        self.instance_id, self.clock_id = instance_id, clock_id
        self.evidence_mode, self.max_bytes = evidence_mode, max_bytes
        self.guidance_refresh_requested = guidance_refresh
        self.guidance_refresh_ready = False
        self.allow_synthetic_memory_stop = allow_synthetic_memory_stop
        self.on_receipt = on_receipt
        self.on_local_status = on_local_status
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self.task: asyncio.Task | None = None
        self.peer_instance: str | None = None
        self.ready = False
        self._handshake_id: str | None = None
        self._handshake_request_id: str | None = None
        self._handshake_done = asyncio.Event()
        self._handshake_receipt: asyncio.Future | None = None
        self._receipt_queue: asyncio.Queue[tuple[dict, asyncio.Future | None] | None] = asyncio.Queue()
        self._receipt_task: asyncio.Task | None = None
        self._pending_cancel: dict[str, dict] = {}
        self._sent_events: dict[str, dict] = {}
        self._event_sequence: dict[str, int] = {}
        self._event_deadline: dict[str, int] = {}
        self._event_message_id: dict[str, str] = {}
        self._last_refresh: dict[str, dict] = {}
        self._event_terminal: set[str] = set()
        self._skipped_events: set[str] = set()
        self._never_dispatched_message_ids: dict[str, str] = {}
        self.delivery_log: list[dict] = []
        self._send_lock = asyncio.Lock()
        self._publish_lock = asyncio.Lock()

    def _envelope(self, typ: str, data: dict, *, message_id: str | None = None,
                  request_id: str | None = None, reply_to: str | None = None) -> dict:
        return {"schema_version": "interaction.v0.1", "type": typ,
                "message_id": message_id or f"{self.instance_id}-{uuid.uuid4().hex}",
                "request_id": request_id, "reply_to": reply_to, "session_id": None,
                "producer": {"role": "main_control" if self.evidence_mode == "live" else "test_fixture",
                             "instance_id": self.instance_id},
                "clock_id": self.clock_id, "timestamp_mono_ms": mono_ms(),
                "evidence_mode": self.evidence_mode, "data": data}

    async def connect(self, *, timeout_s: float = 2.0) -> None:
        if self.writer is not None:
            raise RuntimeError("连接已存在")
        self._handshake_done = asyncio.Event()
        self._handshake_receipt = asyncio.get_running_loop().create_future()
        self._receipt_queue = asyncio.Queue()
        self._receipt_task = asyncio.create_task(self._dispatch_receipts())
        self.peer_instance = None
        self.ready = False
        self.guidance_refresh_ready = False
        self._pending_cancel.clear()
        self._sent_events.clear()
        self._event_sequence.clear()
        self._event_deadline.clear()
        self._event_message_id.clear()
        self._last_refresh.clear()
        self._event_terminal.clear()
        self._skipped_events.clear()
        self._never_dispatched_message_ids.clear()
        try:
            self.reader, self.writer = await asyncio.wait_for(
                asyncio.open_connection(self.host, self.port), timeout_s)
        except BaseException:
            await self.close()
            raise
        self.task = asyncio.create_task(self._receive())
        request = self._envelope("capabilities.get", {})
        request["request_id"] = f"cap-{uuid.uuid4().hex}"
        request["deadline_mono_ms"] = mono_ms() + int(timeout_s * 1000)
        self._handshake_id = request["message_id"]
        self._handshake_request_id = request["request_id"]
        await self._send(request)
        try:
            await asyncio.wait_for(self._handshake_done.wait(), timeout_s)
            if self.ready:
                await asyncio.wait_for(self._handshake_receipt, timeout_s)
        except BaseException:
            await self.close()
            raise
        if not self.ready:
            await self.close()
            raise ConnectionError("Nuo 能力、实例或时钟域未通过握手")

    async def _send(self, message: dict) -> None:
        raw = json.dumps(message, ensure_ascii=False, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
        if not 0 < len(raw) <= self.max_bytes or self.writer is None:
            raise ConnectionError("消息过大或连接不可用")
        async with self._send_lock:
            data = message.get('data') or {}
            if (self.evidence_mode == 'live' and message.get('type') == 'guidance.event'
                    and data.get('priority') == 'emergency' and data.get('interrupt_policy') == 'preempt_ordinary'):
                self._notify_ordinary_player(raw)
            self.writer.write(len(raw).to_bytes(4, "big") + raw)
            await self.writer.drain()

    @staticmethod
    def _notify_ordinary_player(raw: bytes, address: str | None = None) -> None:
        # 通知联网版让出声音。唯一正式引导输出仍由本连接发送，不等普通播放器应答。
        if not hasattr(socket, 'SO_PASSCRED'):
            return
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as observer:
                observer.setblocking(False)
                observer.sendto(raw, address or f'\0a-eyes-online-priority-{os.getuid()}')
        except OSError:
            pass  # 普通播放器未启动或已退出，不影响引导事件本身。

    def was_never_dispatched(self, event_id: str, message_id: str) -> bool:
        return (self._never_dispatched_message_ids.get(event_id) == message_id
                and event_id not in self._sent_events)

    async def _report_never_dispatched(self, event_id, message_id, request_id=None):
        if self.on_local_status is None:
            return
        await self.on_local_status({
            "schema_version": "main-local-delivery.v1",
            "type": "guidance.delivery.status",
            "producer": {"role": "main_control" if self.evidence_mode == "live" else "test_fixture",
                         "instance_id": self.instance_id},
            "clock_id": self.clock_id, "evidence_mode": self.evidence_mode,
            "timestamp_mono_ms": mono_ms(),
            "data": {"event_id": event_id, "message_id": message_id,
                     "request_id": request_id, "state": "never_dispatched"},
        })

    async def publish(self, outputs: list[dict]) -> None:
        """只转发控制器输出；过期事件绝不重定时。"""
        outputs = [message for message in outputs
                   if message.get('type') in {'guidance.event', 'output.cancel'}]
        if not outputs:
            return
        async with self._publish_lock:
            await self._publish_locked(outputs)

    async def _publish_locked(self, outputs: list[dict]) -> None:
        if not self.ready:
            raise ConnectionError("Nuo 未握手")
        for message in outputs:
            typ = message.get("type")
            if typ not in {"guidance.event", "output.cancel"}:
                continue
            if (message.get("schema_version") != "interaction.v0.1" or
                    message.get("producer", {}).get("instance_id") != self.instance_id or
                    message.get("clock_id") != self.clock_id or
                    message.get("evidence_mode") != self.evidence_mode):
                raise ValueError("控制器输出来源与连接身份不符")
            data = message.get("data") or {}
            if typ == "guidance.event":
                event_id = data.get("event_id")
                deadline = data.get("valid_until_mono_ms")
                if not isinstance(event_id, str) or not isinstance(deadline, int):
                    raise ValueError("引导事件缺身份或期限")
                previous = self._sent_events.get(event_id)
                if deadline <= mono_ms():
                    if previous is None:
                        self._skipped_events.add(event_id)
                        self._never_dispatched_message_ids[event_id] = message["message_id"]
                    self.delivery_log.append({"type": typ, "event_id": event_id,
                                              "state": "dropped_stale" if previous is None else "refresh_stale",
                                              "deadline_mono_ms": deadline})
                    if previous is None:
                        await self._report_never_dispatched(event_id, message["message_id"])
                    continue
                if previous is not None:
                    if previous == message or self._last_refresh.get(event_id) == message:
                        continue
                    if data.get("refresh") is not True:
                        raise ValueError("同 ID 更新必须显式标记 refresh")
                    if not self.guidance_refresh_ready:
                        raise ValueError("双方未协商 guidance_refresh")
                    original = previous["data"]
                    identity = ("event_id", "issued_mono_ms", "state_id", "text",
                                "priority", "interrupt_policy", "supersedes_event_id")
                    if (data.get("priority") not in {"emergency", "navigation", "information"} or
                            any(data.get(key) != original.get(key) for key in identity)):
                        raise ValueError("刷新改变首次事件身份")
                    seq = data.get("sequence")
                    if type(seq) is not int or seq <= self._event_sequence[event_id]:
                        raise ValueError("刷新序号未递增")
                    if message.get("message_id") == self._event_message_id[event_id]:
                        raise ValueError("刷新必须使用新 message_id")
                    if event_id in self._event_terminal or mono_ms() >= self._event_deadline[event_id]:
                        self.delivery_log.append({"type": typ, "event_id": event_id,
                                                  "state": "refresh_after_terminal"})
                        continue
                    if deadline <= self._event_deadline[event_id]:
                        self.delivery_log.append({"type": typ, "event_id": event_id,
                                                  "state": "refresh_not_newer"})
                        continue
                    if deadline - mono_ms() > 500:
                        raise ValueError("刷新期限超过新帧 500ms 窗口")
                    self._event_sequence[event_id] = seq
                    self._event_deadline[event_id] = deadline
                    self._event_message_id[event_id] = message["message_id"]
                    try:
                        await self._send(message)
                    except BaseException:
                        self._event_terminal.add(event_id)
                        raise
                    self._last_refresh[event_id] = copy.deepcopy(message)
                    self.delivery_log.append({"type": typ, "event_id": event_id,
                                              "state": "refreshed", "deadline_mono_ms": deadline})
                    continue
                if type(data.get("sequence")) is not int or not message.get("message_id"):
                    raise ValueError("引导事件缺序号或消息 ID")
                if data.get("refresh") is True:
                    raise ValueError("未见首发的孤立刷新不能起播")
                self._sent_events[event_id] = copy.deepcopy(message)
                self._event_sequence[event_id] = data.get("sequence")
                self._event_deadline[event_id] = deadline
                self._event_message_id[event_id] = message["message_id"]
                try:
                    await self._send(message)
                except BaseException:
                    self._sent_events.pop(event_id, None)
                    self._event_sequence.pop(event_id, None)
                    self._event_deadline.pop(event_id, None)
                    self._event_message_id.pop(event_id, None)
                    raise
            else:
                req = message.get("request_id")
                target = data.get("target_event_id")
                if not req or data.get("scope") != "guidance_event":
                    raise ValueError("取消请求缺少合法身份")
                if target in self._skipped_events:
                    self.delivery_log.append({"type": typ, "request_id": req,
                                              "target_event_id": target, "state": "not_sent_stale"})
                    await self._report_never_dispatched(
                        target, self._never_dispatched_message_ids[target], req)
                    continue
                if target not in self._sent_events:
                    raise ValueError("取消请求缺少已发送目标")
                self._event_terminal.add(target)
                if req in self._pending_cancel:
                    if self._pending_cancel[req]["message"] != message:
                        raise ValueError("同一取消 ID 内容变化")
                    continue
                if message.get("deadline_mono_ms", 0) <= mono_ms():
                    continue
                self._pending_cancel[req] = {"message": copy.deepcopy(message), "target": target}
                try:
                    await self._send(message)
                except BaseException:
                    self._pending_cancel.pop(req, None)
                    raise

    async def _receive(self) -> None:
        try:
            while self.reader is not None:
                size = int.from_bytes(await self.reader.readexactly(4), "big")
                if not 0 < size <= self.max_bytes:
                    raise ValueError("Nuo 消息长度无效")
                message = json.loads((await self.reader.readexactly(size)).decode("utf-8"))
                if not isinstance(message, dict):
                    raise ValueError("Nuo 消息不是对象")
                await self._accept(message)
        except (asyncio.IncompleteReadError, ConnectionError, ValueError, json.JSONDecodeError):
            pass
        finally:
            self.ready = False
            self._handshake_done.set()
            self._queue_receipt({"type": "guidance.output_connection",
                                 "producer": {"role": "main_control", "instance_id": self.instance_id},
                                 "clock_id": self.clock_id,
                                 "data": {"connected": False}})

    def _queue_receipt(self, message: dict, done: asyncio.Future | None = None) -> None:
        self._receipt_queue.put_nowait((message, done))

    async def _dispatch_receipts(self) -> None:
        while True:
            item = await self._receipt_queue.get()
            try:
                if item is None:
                    return
                message, done = item
                try:
                    await self.on_receipt(message)
                except Exception as exc:
                    self.delivery_log.append({"type": message.get("type"),
                                              "state": "callback_error", "error": repr(exc)})
                    if done is not None and not done.done():
                        done.set_exception(exc)
                else:
                    if done is not None and not done.done():
                        done.set_result(None)
            finally:
                self._receipt_queue.task_done()

    async def _accept(self, message: dict) -> None:
        typ = message.get("type")
        if typ == "capabilities.get":
            if (message.get("schema_version") != "interaction.v0.1" or
                    message.get("producer", {}).get("role") != "interaction"):
                return
            response = self._envelope("capabilities.result", {
                "supported_versions": ["interaction.v0.1"],
                "capabilities": {"guidance_events": True, "output_cancel": True,
                                 "guidance_refresh": self.guidance_refresh_requested,
                                 "frame_provider": False, "scene_state": False},
                "supported_evidence_modes": [self.evidence_mode],
                "host_boot_id": None, "unimplemented": ["frame.acquire", "scene.query"],
                "resources": None, "service": {"instance_id": self.instance_id}},
                request_id=message.get("request_id"), reply_to=message.get("message_id"))
            response.update(status="ok", error=None)
            await self._send(response)
            return
        if typ == "capabilities.result":
            if (message.get("reply_to") != self._handshake_id or
                    message.get("request_id") != self._handshake_request_id):
                return
            data = message.get("data") or {}
            peer = message.get("producer") or {}
            self.ready = (message.get("status") == "ok" and
                          message.get("schema_version") == "interaction.v0.1" and
                          message.get("clock_id") == self.clock_id and
                          peer.get("role") == "interaction" and bool(peer.get("instance_id")) and
                          "interaction.v0.1" in data.get("supported_versions", []) and
                          data.get("capabilities", {}).get("contract") is True)
            if self.ready:
                self.peer_instance = peer["instance_id"]
                self.guidance_refresh_ready = (self.guidance_refresh_requested and
                                               data.get("capabilities", {}).get("guidance_refresh") is True)
                self._queue_receipt({**message, "data": {
                    "playback": data.get("capabilities", {}).get("contract") is True,
                    "guidance_single_segment":
                        data.get("capabilities", {}).get("guidance_single_segment") is True,
                    "guidance_refresh": self.guidance_refresh_ready}}, self._handshake_receipt)
            self._handshake_done.set()
            return
        if (not self.ready or message.get("schema_version") != "interaction.v0.1" or
                message.get("clock_id") != self.clock_id or
                message.get("producer") != {"role": "interaction", "instance_id": self.peer_instance} or
                message.get("evidence_mode") != self.evidence_mode):
            return
        if typ == "playback.status":
            event_id = (message.get("data") or {}).get("source_event_id")
            if event_id in self._sent_events:
                if (message.get("data") or {}).get("state") in {
                        "completed", "cancelled", "failed", "dropped_stale"}:
                    self._event_terminal.add(event_id)
                self._queue_receipt(message)
        elif typ == "output.cancel.result":
            req = message.get("request_id")
            pending = self._pending_cancel.get(req)
            if (pending is None or message.get("reply_to") != pending["message"]["message_id"] or
                    message.get("status") != "ok"):
                return
            data = message.get("data") or {}
            # 默认estimated不作设备停声证明；显式合成内存夹具只确认其自身句柄结束。
            mapped = {**data, "target_event_id": pending["target"],
                      "background_compute_exited": data.get("compute_ended") is True,
                      "device_stopped": data.get("device_stopped") is True and
                      (data.get("basis") in {"device_write", "loopback_measurement"} or
                       self.allow_synthetic_memory_stop and
                       data.get("basis") == "estimated" and
                       data.get("queue_cleared") is True)}
            self._queue_receipt({**message, "data": mapped})
            del self._pending_cancel[req]

    async def close(self) -> None:
        self.ready = False
        if self.writer is not None:
            self.writer.close()
            await self.writer.wait_closed()
            self.writer = None
        if self.task is not None:
            await self.task
            self.task = None
        if self._receipt_task is not None:
            self._receipt_queue.put_nowait(None)
            if asyncio.current_task() is not self._receipt_task:
                await self._receipt_task
            self._receipt_task = None
