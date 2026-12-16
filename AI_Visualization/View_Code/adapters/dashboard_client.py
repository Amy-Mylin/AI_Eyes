"""设备端接入器：发送调用方提供的真实数据，不生成业务结果。仅依赖 Python 标准库。"""

from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class DashboardClient:
    """单个数据源使用一个实例；同源事件串行发送，防止乱序覆盖。"""

    def __init__(self, session_id: str, source_id: str, token: str,
                 base_url: str = "http://127.0.0.1:4317", timeout: float = 2.0):
        self.session_id = session_id
        self.source_id = source_id
        self.base_url = base_url.rstrip("/")
        self.token = token.strip()
        self.timeout = timeout
        self._event_seq = 0
        self._frame_seq = 0
        self._event_lock = threading.Lock()
        self._frame_lock = threading.Lock()

    @classmethod
    def local(cls, session_id: str, source_id: str, **kwargs) -> "DashboardClient":
        token_file = Path(__file__).resolve().parents[1] / ".local" / "ingest-token"
        return cls(session_id, source_id, token_file.read_text(encoding="utf-8"), **kwargs)

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path, data=data, method="POST",
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.token},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            # 返回协议错误，日志中不包含接入令牌及请求内容。
            detail = error.read(4096).decode("utf-8", errors="replace")
            raise RuntimeError(f"大屏接口返回 {error.code}: {detail}") from None

    def start_session(self, label: str, mode: str = "live") -> dict:
        return self._post("/api/session", {
            "sessionId": self.session_id, "label": label, "mode": mode,
        })

    def event(self, event_type: str, data: dict, at: str | None = None) -> dict:
        with self._event_lock:
            self._event_seq += 1
            return self._post("/api/events", {
                "version": 1, "sessionId": self.session_id, "sourceId": self.source_id,
                "seq": self._event_seq, "at": at or utc_now(), "type": event_type, "data": data,
            })

    def frame(self, task_id: str, frame_id: str, image: bytes, width: int, height: int,
              captured_at: str, *, display_allowed: bool, mime_type: str = "image/jpeg") -> dict:
        if not display_allowed:
            raise ValueError("用户未授权展示，不上传画面")
        with self._frame_lock:
            self._frame_seq += 1
            return self._post("/api/frames", {
                "version": 1, "sessionId": self.session_id, "sourceId": self.source_id,
                "seq": self._frame_seq, "at": captured_at,
                "taskId": task_id, "frameId": frame_id,
                "width": width, "height": height, "mimeType": mime_type,
                "displayAllowed": True,
                "dataBase64": base64.b64encode(image).decode("ascii"),
            })
