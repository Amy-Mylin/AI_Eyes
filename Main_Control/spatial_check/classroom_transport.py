"""教室 NDJSON 单写者：控制消息保序，预览帧只保留最近一条。"""

from collections import deque
import json
import os
import sys
import threading
import time


class TransportError(RuntimeError):
    """输出不可继续使用；调用方应停止本轮会话。"""


class ControlQueueFull(TransportError):
    """控制队列已满，不能悄悄丢弃消息。"""


class _StdoutFd:
    """绕开 Python stdout 缓冲锁，避免阻塞读端卡住解释器退出。"""

    def __init__(self):
        self.fd = sys.stdout.fileno()

    def write(self, line):
        data = line.encode('utf-8')
        while data:
            count = os.write(self.fd, data)
            if count <= 0:
                raise OSError('标准输出没有继续写入')
            data = data[count:]
        return len(line)

    def flush(self):
        pass


class ClassroomTransport:
    def __init__(self, *, stream=None, clock=None, control_capacity=128,
                 control_max_chars=65_536, frame_max_chars=8_000_000):
        if control_capacity < 1:
            raise ValueError('control_capacity 必须大于零')
        if control_max_chars < 1 or frame_max_chars < 1:
            raise ValueError('消息长度上限必须大于零')
        self._stream = _StdoutFd() if stream is None else stream
        self._clock = time.monotonic_ns if clock is None else clock
        self._capacity = control_capacity
        self._control_max_chars = control_max_chars
        self._frame_max_chars = frame_max_chars
        self._controls = deque()
        self._frame = None
        self._condition = threading.Condition()
        self._closed = False
        self._terminal = False
        self._error = None
        self._writer = threading.Thread(target=self._run, name='classroom-ndjson', daemon=True)
        self._writer.start()

    def _check_locked(self):
        if self._error is not None:
            raise TransportError('NDJSON 写端失败') from self._error
        if self._closed:
            raise TransportError('NDJSON 会话已结束')

    def check_error(self):
        """及时把后台写入失败交还采集线程。"""
        with self._condition:
            if self._error is not None:
                raise TransportError('NDJSON 写端失败') from self._error

    def publish(self, value):
        """发布 dict；只入队，不等待输出管道或页面读端。"""
        if not isinstance(value, dict):
            raise TypeError('NDJSON 消息必须是 dict')
        kind = value.get('kind')
        deadline = None
        if kind == 'frame':
            deadline = value.get('validUntilNs')
            if not isinstance(deadline, int) or isinstance(deadline, bool):
                raise ValueError('frame 缺少整数 validUntilNs')
        line = json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n'
        limit = self._frame_max_chars if kind == 'frame' else self._control_max_chars
        if len(line) > limit:
            raise TransportError('NDJSON 消息超过长度上限')
        terminal = (kind == 'status' and value.get('state') in ('ended', 'error')) or (
            kind == 'control' and value.get('action') in ('stop', 'error'))
        with self._condition:
            self._check_locked()
            if kind == 'frame':
                if self._terminal:
                    raise TransportError('NDJSON 会话终态后不能再发布预览帧')
                self._frame = (line, deadline)
            else:
                if len(self._controls) >= self._capacity:
                    raise ControlQueueFull('NDJSON 控制队列已满')
                self._controls.append(line)
                if terminal:
                    self._terminal = True
                    self._frame = None
            self._condition.notify()

    def _run(self):
        try:
            while True:
                with self._condition:
                    while not self._controls and self._frame is None and not self._closed:
                        self._condition.wait()
                    if self._controls:
                        line = self._controls.popleft()
                        deadline = None
                    elif self._frame is not None:
                        line, deadline = self._frame
                        self._frame = None
                    else:
                        return
                # 帧只在真正要写时才检查期限；原始观察时间与期限均不改写。
                if deadline is not None and self._clock() >= deadline:
                    continue
                # 单写者持有整行直到完成。阻塞写无法抢占，后续控制等当前行写完。
                remaining = line
                while remaining:
                    written = self._stream.write(remaining)
                    if written is None:
                        raise OSError('NDJSON 写端未报告写入长度')
                    if not isinstance(written, int) or written <= 0:
                        raise OSError('NDJSON 写端没有继续写入')
                    remaining = remaining[written:]
                self._stream.flush()
        except BaseException as error:
            with self._condition:
                self._error = error
                self._controls.clear()
                self._frame = None
                self._closed = True
                self._condition.notify_all()

    def close(self, timeout=0.2):
        """有界等待；返回 False 表示写端仍被外部读端卡住。"""
        if timeout < 0:
            raise ValueError('timeout 不能为负')
        with self._condition:
            self._closed = True
            self._frame = None
            self._condition.notify_all()
        if threading.current_thread() is not self._writer:
            self._writer.join(timeout)
        self.check_error()
        return not self._writer.is_alive()
