"""JSONL 标准输入/输出；默认只写消息，不接麦克风、扬声器或震动器。"""

import argparse
import json
import queue
import sys
import threading
import time
import uuid

from control import GuidanceControl


def main() -> int:
    parser = argparse.ArgumentParser(description="有限引导控制 JSONL 适配器")
    parser.add_argument("--fixture", action="store_true", help="显式接收 synthetic/test_fixture 输入")
    parser.add_argument("--instance-id", default=None, help="默认每次启动生成唯一实例ID")
    parser.add_argument("--input", help="UTF-8 JSONL 文件；缺省为标准输入")
    parser.add_argument("--output", help="UTF-8 JSONL 文件；缺省为标准输出")
    args = parser.parse_args()
    control = GuidanceControl(instance_id=args.instance_id or f"guidance-{uuid.uuid4().hex[:12]}", fixture_mode=args.fixture)
    input_stream = open(args.input, "r", encoding="utf-8") if args.input else sys.stdin
    output_stream = open(args.output, "w", encoding="utf-8", newline="\n") if args.output else sys.stdout
    def emit(items):
        for outgoing in items:
            print(json.dumps(outgoing, ensure_ascii=False, separators=(",", ":")), file=output_stream, flush=True)

    if args.fixture:
        stream = enumerate(input_stream, 1)
        for line_number, line in stream:
            if not line.strip():
                continue
            try:
                emit(control.handle(json.loads(line)))
            except (ValueError, TypeError, KeyError) as exc:
                emit([{"type": "guidance.input_error", "line": line_number, "error": str(exc)}])
    else:
        inbox = queue.Queue()

        def reader():
            for line_number, line in enumerate(input_stream, 1):
                inbox.put((line_number, line))
            inbox.put(None)

        threading.Thread(target=reader, daemon=True).start()
        while True:
            try:
                item = inbox.get(timeout=0.2)
            except queue.Empty:
                changes = control.handle({"type": "guidance.tick", "timestamp_mono_ms": time.monotonic_ns() // 1_000_000})
                if any(x["type"] != "guidance.status" for x in changes):
                    emit(changes)
                continue
            if item is None:
                break
            line_number, line = item
            if not line.strip():
                continue
            try:
                emit(control.handle(json.loads(line)))
            except (ValueError, TypeError, KeyError) as exc:
                emit([{"type": "guidance.input_error", "line": line_number, "error": str(exc)}])
    if args.input:
        input_stream.close()
    if args.output:
        output_stream.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
