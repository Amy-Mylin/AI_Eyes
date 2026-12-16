"""冻结同风险短句未完成后的合成协议回放。"""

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
    out = here / "results" / "danger_retry_20261110"
    out.mkdir(parents=True, exist_ok=True)
    if args.tag == "before" and (out / "before_summary.json").exists():
        raise FileExistsError("before evidence is frozen")
    helper = ControlTest()
    helper.setUp()
    control = GuidanceControl(instance_id="danger-repro", fixture_mode=True,
                              single_segment_confirmed=True)
    inputs, outputs = [], []

    def feed(message):
        inputs.append(message)
        result = control.handle(message)
        outputs.extend(result)
        return result

    def risk(when):
        message = helper.evidence(when)
        message["data"].update(priority="emergency", danger={
            "source_ref": f"synthetic-risk-frame-{when}", "state_id": f"risk-{when}",
            "text": "请停下，前方有阻挡。", "valid_until_mono_ms": when + 300})
        message["data"]["space"]["approved"] = False
        return message

    feed(helper.evidence(100))
    feed(helper.intent("start_guidance", 110))
    first = feed(risk(200))
    danger = next(x for x in first if x["type"] == "guidance.event" and
                  x["data"]["priority"] == "emergency")
    # 导航的取消独立确认；危险首发不依赖它。
    for cancel in [x for x in first if x["type"] == "output.cancel"]:
        feed(helper.cancel_ack(cancel, 201))
    started = helper.playback_status(danger["data"]["event_id"], 210, "started")
    started["data"]["priority"] = "emergency"
    feed(started)
    feed(risk(300))
    feed(risk(400))
    expired = feed({"type": "guidance.tick", "timestamp_mono_ms": 500})
    for cancel in [x for x in expired if x["type"] == "output.cancel"]:
        feed(helper.cancel_ack(cancel, 501))
    for when in (600, 700, 800, 900, 1000, 1100):
        feed(risk(when))

    for kind, items in (("input", inputs), ("output", outputs)):
        (out / f"{args.tag}_{kind}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")
    later = [x for x in outputs if x["type"] == "guidance.event" and
             x["data"]["priority"] == "emergency" and x["data"]["issued_mono_ms"] > 500]
    summary = {"evidence_mode": "synthetic", "controller_sha256": hashlib.sha256((here / "control.py").read_bytes()).hexdigest(),
               "input_sha256": hashlib.sha256((out / f"{args.tag}_input.jsonl").read_bytes()).hexdigest(),
               "first_danger_event_id": danger["data"]["event_id"],
               "emergency_events_after_cancel": len(later),
               "later_event_ids": [x["data"]["event_id"] for x in later]}
    if args.tag == "after":
        test = subprocess.run([sys.executable, "-m", "unittest", "-v",
                               "test_danger.DangerDeliveryTest", "test_delivery.DeliveryTest",
                               "test_control.ControlTest"],
                              cwd=here, capture_output=True, text=True, encoding="utf-8")
        (out / "after_test_output.txt").write_text(test.stdout + test.stderr, encoding="utf-8")
        if test.returncode:
            raise RuntimeError("danger regression failed; see after_test_output.txt")
        summary["regression"] = "passed"
        summary["test_count"] = next((int(line.split()[1]) for line in test.stderr.splitlines()
                                      if line.startswith("Ran ")), None)
        summary["test_source_sha256"] = hashlib.sha256((here / "test_danger.py").read_bytes()).hexdigest()
        summary["contract_sha256"] = hashlib.sha256((here.parents[1] /
            "Big_idea/语音交互任务下达/02-主控与交互接口合同.md").read_bytes()).hexdigest()
    (out / f"{args.tag}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
