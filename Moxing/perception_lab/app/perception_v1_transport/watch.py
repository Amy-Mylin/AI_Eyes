"""供主控联调的独立只读进程；打印摘要，不作空间判断。"""

import argparse
import json
import time

from transport import SnapshotReader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--interval-ms", type=int, default=100)
    args = parser.parse_args()
    if not 0 < args.port < 65536 or not 0 < args.seconds <= 60 or not 0 < args.interval_ms <= 300:
        parser.error("端口、运行时间或刷新间隔无效")
    reader = SnapshotReader(("127.0.0.1", args.port))
    end_ns = time.monotonic_ns() + int(args.seconds * 1e9)
    while time.monotonic_ns() < end_ns:
        result = reader.read()
        frame = result.get("frame")
        print(json.dumps(dict(state=result["state"], reason=result["reason"],
                              available=result["available"], session=result.get("session"),
                              seq=result.get("seq"), age_upper_ms=result.get("age_upper_ms"),
                              valid_until_monotonic_ns=result.get("valid_until_monotonic_ns"),
                              frame_id=frame["frame_id"] if frame else None,
                              candidate_count=len(frame["candidates"]) if frame else None),
                         ensure_ascii=False), flush=True)
        time.sleep(args.interval_ms / 1000)


if __name__ == "__main__":
    main()
