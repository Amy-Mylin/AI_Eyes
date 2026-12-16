"""同文未完成提示的固定回放；仅记录合成协议事件。"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from control import GuidanceControl
from test_control import ControlTest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, choices=("before", "after"))
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    outdir = here / "results" / "delivery_retry_20261110"
    outdir.mkdir(parents=True, exist_ok=True)
    if args.tag == "before" and (outdir / "before_summary.json").exists():
        raise FileExistsError("before_* is the frozen old-version reproduction")
    helper = ControlTest()
    helper.setUp()
    control = GuidanceControl(instance_id="delivery-repro", fixture_mode=True)
    inputs, outputs = [], []

    def feed(message):
        inputs.append(message)
        result = control.handle(message)
        outputs.extend(result)
        return result

    feed(helper.evidence(100))
    first = feed(helper.intent("start_guidance", 110))
    event = next(x for x in first if x["type"] == "guidance.event")["data"]["event_id"]
    feed(helper.playback_status(event, 120, "started"))
    feed(helper.evidence(200))
    feed(helper.evidence(300))
    expired = feed({"type": "guidance.tick", "timestamp_mono_ms": 400})
    cancel = next(x for x in expired if x["type"] == "output.cancel")
    feed(helper.cancel_ack(cancel, 401))
    for when in (500, 600, 700):
        feed(helper.evidence(when))

    for name, items in (("input", inputs), ("output", outputs)):
        (outdir / f"{args.tag}_{name}.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")
    late_events = [item for item in outputs if item["type"] == "guidance.event"
                   and item["data"]["issued_mono_ms"] > 400 and item["data"]["priority"] == "navigation"]
    summary = {"source": "synthetic/test_fixture", "controller_sha256": hashlib.sha256((here / "control.py").read_bytes()).hexdigest(),
               "first_event_id": event, "cancel_request_id": cancel["request_id"],
               "navigation_events_after_cancel": len(late_events),
               "late_event_ids": [x["data"]["event_id"] for x in late_events]}
    if args.tag == "after":
        result = subprocess.run([sys.executable, "-m", "unittest", "-v", "test_delivery.py"],
                                cwd=here, capture_output=True, text=True, encoding="utf-8")
        (outdir / "after_test_output.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError("delivery regression failed; see after_test_output.txt")
        summary["regression"] = "passed"
        summary["test_count"] = next((int(line.split()[1]) for line in result.stderr.splitlines()
                                      if line.startswith("Ran ")), None)
        summary["test_source_sha256"] = hashlib.sha256((here / "test_delivery.py").read_bytes()).hexdigest()
        summary["policy"] = {"max_attempts": 3, "retry_interval_ms": 500,
                             "default_completion": "unverified_without_explicit_single_segment_capability"}
    (outdir / f"{args.tag}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
