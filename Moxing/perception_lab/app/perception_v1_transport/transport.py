"""按请求读取 ObjectFeed 最新快照；完整轮廓不因展示协议而压缩。"""

from dataclasses import asdict
from copy import deepcopy
import json
import secrets
import socket
import socketserver
import threading
import time

MAX_BYTES = 8 * 1024 * 1024
MAX_AGE_MS = 300.0


def _read_line(sock, deadline_ns=None):
    data = bytearray()
    while len(data) <= MAX_BYTES:
        if deadline_ns is not None:
            remaining_s = (deadline_ns - time.monotonic_ns()) / 1e9
            if remaining_s <= 0:
                raise TimeoutError("整次请求超时")
            sock.settimeout(remaining_s)
        part = sock.recv(min(65536, MAX_BYTES + 1 - len(data)))
        if not part:
            raise ConnectionError("连接在完整响应前关闭")
        data.extend(part)
        if data.endswith(b"\n"):
            return json.loads(data)
    raise ValueError("快照超过大小上限")


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(0.5)
        try:
            query = _read_line(self.request)
            if (query.get("version") != 1 or not isinstance(query.get("nonce"), str)
                    or not 8 <= len(query["nonce"]) <= 128):
                return
            owner = self.server.owner
            with owner.lock:
                session = owner.session
                view = owner.feed.read()
                seq = view.frame.frame_id if view.frame is not None else owner.last_seq
                owner.last_seq = max(owner.last_seq, seq)
                if query.get("expected_session") not in (None, session):
                    status, frame = "session_mismatch", None
                elif type(query.get("last_seq")) is int and query["last_seq"] > seq:
                    status, frame = "sequence_regressed", None
                else:
                    status = "ok"
                    frame = asdict(view.frame) if view.available and view.frame is not None else None
                response = dict(version=1, nonce=query["nonce"], session=session,
                                status=status, seq=seq, available=frame is not None,
                                state=view.state, reason=view.reason, run_id=view.run_id,
                                server_age_ms=view.age_ms, frame=frame)
            self.request.sendall(json.dumps(response, ensure_ascii=False,
                                            separators=(",", ":")).encode("utf-8") + b"\n")
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            # 坏请求和断开的读取者不能改变生产槽。
            return


class SnapshotServer:
    """只绑定 127.0.0.1:0；每次 run 换会话，终态由原槽撤销。"""
    def __init__(self, feed):
        self.feed = feed
        self.lock = threading.RLock()
        self.session = secrets.token_hex(16)
        self.last_seq = -1
        self.server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Handler)
        self.server.daemon_threads = True
        self.server.owner = self
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def address(self):
        return self.server.server_address

    def begin_run(self, run_id):
        with self.lock:
            self.feed.begin_run(run_id)
            self.session = secrets.token_hex(16)
            self.last_seq = -1

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=1)


class SnapshotReader:
    """每次请求同一总时限；current() 会在本机截止点撤销旧快照。"""
    def __init__(self, address, timeout_s=0.25):
        if not 0 < timeout_s <= 0.3:
            raise ValueError("整次请求超时须在 0～300ms 内")
        self.address = address
        self.timeout_s = timeout_s
        self.session = None
        self.last_seq = -1
        self._last_result = dict(available=False, state="idle", reason="no_snapshot", frame=None)
        self._deadline_key = None
        self._deadline_ns = None

    def set_address(self, address):
        """连接端点变化先撤销缓存；会话仍须由协调者显式重置。"""
        self.address = address
        self._last_result = dict(available=False, state="disconnected", reason="address_changed", frame=None)

    def reset_session(self):
        """仅协调者确认新 run 后调用；意外重启不会自动继承有效性。"""
        self.session = None
        self.last_seq = -1
        self._last_result = dict(available=False, state="starting", reason="session_reset", frame=None)
        self._deadline_key = None
        self._deadline_ns = None

    def _remember(self, result):
        self._last_result = deepcopy(result)
        return result

    def current(self):
        """周期处理或等待期间调用；过期后只给无帧状态。"""
        result = self._last_result
        deadline_ns = result.get("valid_until_monotonic_ns")
        if result.get("available") and (deadline_ns is None or time.monotonic_ns() >= deadline_ns):
            self._last_result = dict(available=False, state="stale",
                                     reason="client_deadline_reached", frame=None)
        return deepcopy(self._last_result)

    def read(self):
        start = time.monotonic_ns()
        request_deadline_ns = start + int(self.timeout_s * 1e9)
        nonce = secrets.token_hex(16)
        query = dict(version=1, nonce=nonce, expected_session=self.session,
                     last_seq=self.last_seq)
        try:
            with socket.create_connection(self.address,
                                          timeout=max(0.001, (request_deadline_ns - time.monotonic_ns()) / 1e9)) as sock:
                remaining_s = (request_deadline_ns - time.monotonic_ns()) / 1e9
                if remaining_s <= 0:
                    raise TimeoutError("整次请求超时")
                sock.settimeout(remaining_s)
                sock.sendall(json.dumps(query).encode("utf-8") + b"\n")
                result = _read_line(sock, request_deadline_ns)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return self._remember(dict(available=False, state="disconnected",
                                       reason=type(exc).__name__, frame=None))
        completed_ns = time.monotonic_ns()
        if completed_ns > request_deadline_ns:
            return self._remember(dict(available=False, state="disconnected",
                                       reason="request_deadline_reached", frame=None))
        elapsed_ms = (completed_ns - start) / 1e6
        if result.get("version") != 1 or result.get("nonce") != nonce:
            return self._remember(dict(available=False, state="error", reason="response_mismatch", frame=None))
        if not isinstance(result.get("session"), str) or type(result.get("seq")) is not int:
            return self._remember(dict(available=False, state="error", reason="invalid_response", frame=None))
        if result.get("status") != "ok":
            return self._remember(dict(available=False, state="rejected",
                                       reason=result.get("status"), frame=None))
        if self.session is None:
            self.session = result["session"]
        if result["session"] != self.session:
            return self._remember(dict(available=False, state="rejected", reason="session_mismatch", frame=None))
        seq = result["seq"]
        if type(seq) is not int or seq < self.last_seq:
            return self._remember(dict(available=False, state="rejected", reason="sequence_regressed", frame=None))
        self.last_seq = seq
        age = result.get("server_age_ms")
        age_upper_ms = age + elapsed_ms if isinstance(age, (int, float)) else None
        if (result.get("available") and result.get("frame") is not None
                and age_upper_ms is not None and 0 <= age_upper_ms <= MAX_AGE_MS):
            state, reason, frame = "valid", "current_frame", result["frame"]
            proposed_deadline_ns = start + int((MAX_AGE_MS - age) * 1e6)
            key = (self.session, seq)
            if self._deadline_key == key:
                valid_until_ns = min(self._deadline_ns, proposed_deadline_ns)
            else:
                valid_until_ns = proposed_deadline_ns
                self._deadline_key = key
            self._deadline_ns = valid_until_ns
            if completed_ns >= valid_until_ns:
                state, reason, frame = "stale", "client_deadline_reached", None
        else:
            state = "stale" if result.get("available") else result.get("state", "error")
            reason = "age_exceeded_at_client" if result.get("available") else result.get("reason", "unavailable")
            frame = None
            valid_until_ns = None
        return self._remember(dict(available=frame is not None, state=state, reason=reason,
                                   session=self.session, seq=seq, age_upper_ms=age_upper_ms,
                                   valid_until_monotonic_ns=valid_until_ns, frame=frame))
