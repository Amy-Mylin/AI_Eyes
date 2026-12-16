"""NDJSON 写端阻塞时，采集发布与控制顺序的回归。"""

import json
import threading
import time
import unittest

from classroom_transport import ClassroomTransport, ControlQueueFull, TransportError


class BlockingStream:
    def __init__(self):
        self.parts = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self.lock = threading.Lock()

    def write(self, line):
        with self.lock:
            self.calls += 1
            first = self.calls == 1
            if first:
                self.parts.append(line[:4])
            else:
                self.parts.append(line)
        if first:
            self.entered.set()
            self.release.wait(2)
            with self.lock:
                self.parts.append(line[4:])
        return len(line)

    def flush(self):
        pass

    def output(self):
        with self.lock:
            return ''.join(self.parts)


class FailingStream:
    def write(self, line):
        raise OSError('测试写端断开')

    def flush(self):
        pass


class TransportTests(unittest.TestCase):
    def rows(self, stream):
        data = stream.output()
        self.assertTrue(data.endswith('\n'))
        return [json.loads(line) for line in data.splitlines()]

    def test_blocked_writer_keeps_publish_fast_and_drops_expired_frame(self):
        stream = BlockingStream()
        now = [100]
        transport = ClassroomTransport(stream=stream, clock=lambda: now[0])
        transport.publish({'kind': 'pong', 'id': 'first'})
        self.assertTrue(stream.entered.wait(1))
        start = time.monotonic()
        transport.publish({'kind': 'frame', 'seq': 1, 'observedNs': 10,
                           'validUntilNs': 150})
        transport.publish({'kind': 'frame', 'seq': 2, 'observedNs': 20,
                           'validUntilNs': 160})
        transport.publish({'kind': 'audio', 'phrase': 'cancel'})
        self.assertLess(time.monotonic() - start, .2)
        # 真实阻塞读端超过 1.2 秒；期限流逝后仍不能补发旧画面。
        time.sleep(1.2)
        now[0] = 200
        stream.release.set()
        self.assertTrue(transport.close(timeout=1))
        self.assertEqual(self.rows(stream), [
            {'kind': 'pong', 'id': 'first'}, {'kind': 'audio', 'phrase': 'cancel'}])

    def test_inflight_frame_completes_before_stop_and_new_session_output_is_rejected(self):
        stream = BlockingStream()
        transport = ClassroomTransport(stream=stream, clock=lambda: 100)
        frame = {'kind': 'frame', 'seq': 1, 'observedNs': 20, 'validUntilNs': 200}
        transport.publish(frame)
        self.assertTrue(stream.entered.wait(1))
        transport.publish({'kind': 'pong', 'id': 'before-stop'})
        transport.publish({'kind': 'frame', 'seq': 2, 'validUntilNs': 200})
        transport.publish({'kind': 'status', 'state': 'ended'})
        with self.assertRaises(TransportError):
            transport.publish({'kind': 'frame', 'seq': 3, 'validUntilNs': 200})
        transport.publish({'kind': 'audio', 'phrase': 'ended'})
        self.assertFalse(transport.close(timeout=.02))
        # 已写入前缀的帧不能抢占或截断；释放后才会写完整行和有序控制。
        self.assertFalse(stream.output().endswith('\n'))
        stream.release.set()
        self.assertTrue(transport.close(timeout=1))
        self.assertEqual(self.rows(stream), [
            frame, {'kind': 'pong', 'id': 'before-stop'},
            {'kind': 'status', 'state': 'ended'},
            {'kind': 'audio', 'phrase': 'ended'}])

    def test_control_precedes_unstarted_latest_frame(self):
        stream = BlockingStream()
        transport = ClassroomTransport(stream=stream, clock=lambda: 100)
        transport.publish({'kind': 'pong', 'id': 1})
        self.assertTrue(stream.entered.wait(1))
        transport.publish({'kind': 'frame', 'seq': 1, 'validUntilNs': 200})
        latest = {'kind': 'frame', 'seq': 2, 'validUntilNs': 200}
        transport.publish(latest)
        transport.publish({'kind': 'audio', 'id': 2})
        stream.release.set()
        for _ in range(100):
            if stream.output().count('\n') == 3:
                break
            time.sleep(.01)
        self.assertTrue(transport.close(timeout=1))
        self.assertEqual(self.rows(stream), [
            {'kind': 'pong', 'id': 1}, {'kind': 'audio', 'id': 2}, latest])

    def test_full_control_queue_reports_error(self):
        stream = BlockingStream()
        transport = ClassroomTransport(stream=stream, control_capacity=1)
        transport.publish({'kind': 'pong', 'id': 1})
        self.assertTrue(stream.entered.wait(1))
        transport.publish({'kind': 'audio', 'id': 2})
        with self.assertRaises(ControlQueueFull):
            transport.publish({'kind': 'status', 'state': 'ended'})
        stream.release.set()
        self.assertTrue(transport.close(timeout=1))
        self.assertEqual([row['id'] for row in self.rows(stream)], [1, 2])

    def test_writer_error_reaches_publisher(self):
        transport = ClassroomTransport(stream=FailingStream())
        transport.publish({'kind': 'pong', 'id': 1})
        for _ in range(100):
            try:
                transport.check_error()
            except TransportError as error:
                self.assertIsInstance(error.__cause__, OSError)
                break
            time.sleep(.01)
        else:
            self.fail('后台写入错误未传播')
        with self.assertRaises(TransportError):
            transport.publish({'kind': 'audio'})
        with self.assertRaises(TransportError):
            transport.close(timeout=.1)

    def test_control_size_limit_is_explicit(self):
        stream = BlockingStream()
        transport = ClassroomTransport(stream=stream, control_max_chars=32)
        with self.assertRaises(TransportError):
            transport.publish({'kind': 'audio', 'payload': 'x' * 100})
        self.assertTrue(transport.close(timeout=1))


if __name__ == '__main__':
    unittest.main()
