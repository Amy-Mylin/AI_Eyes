"""文件回放的终止原因和有界清理；只管理本run拥有的资源。"""
import json
import threading
import time


class VideoLifecycle:
    def __init__(self, out, run_id, state_writer):
        self.out = out
        self.run_id = run_id
        self.state_writer = state_writer
        self.stop = threading.Event()
        self.lock = threading.RLock()
        self.errors = []
        self.stop_reason = None
        self.end_reason = "end_of_file"
        self.stage = "opening_file"
        self.threads = []
        self.cleanups = []
        self.cleanup_rows = []
        self.cleanup_done = False
        self.monitor_result = None
        self.last_frame = None

    def phase(self, name, **details):
        with self.lock:
            if self.errors or self.stop_reason:
                raise RuntimeError("本run已停止或失败，不再进入就绪阶段")
            self.stage = name
            self.state_writer(name, **details)

    def invalidate(self, state, reason):
        # 清理可能耗时，先撤销ready，不能等清理结束才让下游知道输出失效。
        try:
            self.state_writer(state, reason=reason, output_available=False,
                              latest_result_usable=False, replay_ready=False,
                              cleanup_pending=True)
        except Exception as exc:
            self.errors.append({"stage": "state_write", "error": repr(exc),
                                "monotonic_ns": time.monotonic_ns()})

    def fail(self, stage, error):
        # 发布与失败共用锁：失败记账后不再提交新的有效结果。
        with self.lock:
            self.errors.append({"stage": stage, "error": repr(error),
                                "monotonic_ns": time.monotonic_ns()})
            self.stop.set()
            self.invalidate("error", stage)

    def request_stop(self, reason):
        with self.lock:
            if self.stop_reason is None:
                self.stop_reason = reason
            self.stop.set()
            self.invalidate("error" if self.errors else "stopped", reason)

    def own(self, name, cleanup):
        self.cleanups.append((name, cleanup))

    def file(self, stream, name):
        self.own(name, stream.close)
        return stream

    def thread(self, thread):
        self.threads.append(thread)
        return thread

    def monitor(self, factory, path):
        # 在__init__之前登记，避免监视器部分初始化失败后遗留文件或线程。
        monitor = factory.__new__(factory)
        if hasattr(monitor, "_sample"):
            original_sample = monitor._sample
            def sample():
                try:
                    original_sample()
                except Exception as exc:
                    self.fail("resource_monitor_thread", exc)
            monitor._sample = sample
        def finish():
            if hasattr(monitor, "thread"):
                self.monitor_result = monitor.finish()
                if monitor.thread.is_alive():
                    raise RuntimeError("资源监视线程尚未退出")
            else:
                if hasattr(monitor, "file"):
                    monitor.file.close()
                # ResourceMonitor可能在NVML初始化后、创建线程前失败。
                if hasattr(monitor, "gpu"):
                    from resources import pynvml
                    pynvml.nvmlShutdown()
        self.own("resource_monitor", finish)
        factory.__init__(monitor, path)
        return monitor

    def shutdown(self):
        if self.cleanup_done:
            return
        self.cleanup_done = True
        deadline = time.monotonic() + 5
        # 调用者在正常结束时已通知renderer排空；错误/用户停止则立即丢弃排队输出。
        for thread in self.threads:
            if thread.ident is not None:
                thread.join(timeout=max(0, deadline-time.monotonic()))
            alive = thread.is_alive()
            self.cleanup_rows.append({"resource": thread.name, "closed": not alive})
            if alive:
                self.fail("cleanup", RuntimeError("线程未在关闭预算内退出："+thread.name))
        self.stop.set()
        for name, cleanup in reversed(self.cleanups):
            error = []
            def close(callback=cleanup, failures=error):
                try:
                    callback()
                except BaseException as exc:
                    failures.append(exc)
            # 原生release/finish若卡住，主流程仍须结束并以非零退出，由进程退出回收句柄。
            closer = threading.Thread(target=close, name="video-cleanup-"+name, daemon=True)
            closer.start()
            closer.join(timeout=max(0, deadline-time.monotonic()))
            closed = not closer.is_alive() and not error
            self.cleanup_rows.append({"resource": name, "closed": closed,
                                      "error": repr(error[0]) if error else None})
            if not closed:
                self.fail("cleanup", error[0] if error else RuntimeError("关闭超时："+name))

    def finish(self):
        self.shutdown()
        state = "error" if self.errors else ("stopped" if self.stop_reason else "completed")
        code = 1 if self.errors else 0
        reason = self.errors[0]["stage"] if self.errors else (self.stop_reason or self.end_reason)
        record = {"run_id": self.run_id, "current_state": state, "reason": reason, "exit_code": code,
                  "output_available": False, "latest_result_usable": False, "replay_ready": False,
                  "errors": self.errors, "cleanup": self.cleanup_rows,
                  "cleanup_complete": all(row["closed"] for row in self.cleanup_rows),
                  "quality_accepted": False, "depth_available": False,
                  "distance_available": False, "passability_available": False}
        # 终止记录是实时可用性的权威状态；历史逐帧结果不改写成当前可用。
        (self.out/"terminal_event.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        self.state_writer(state, reason=reason, exit_code=code, errors=self.errors,
                          cleanup_complete=record["cleanup_complete"], output_available=False,
                          latest_result_usable=False, replay_ready=False)
        return code, record
