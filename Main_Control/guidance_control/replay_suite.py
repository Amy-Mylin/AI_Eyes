"""一次性保存合成逻辑回归和已有真实资料拒绝回放。"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from control import GuidanceControl
from test_control import ControlTest


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results" / "replay_suite_20261109"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    helper = ControlTest()
    helper.setUp()
    control = GuidanceControl(instance_id="suite-main", fixture_mode=True)
    inputs, outputs = [], []

    def feed(message):
        inputs.append(message)
        result = control.handle(message)
        outputs.extend(result)
        return result

    feed(helper.evidence())
    start = feed(helper.intent("start_guidance"))
    assert any(x["type"] == "guidance.event" for x in start)
    repeated = feed(helper.intent("repeat_guidance", 120))
    pause = feed(helper.intent("pause_guidance", 130))
    assert next(x for x in pause if x["type"] == "control.result")["data"]["operation_state"] == "pending"
    assert not [x for x in pause if x["type"] == "guidance.event"]
    for item in [*repeated, *pause]:
        if item["type"] == "output.cancel":
            feed(helper.cancel_ack(item, 131))
    assert control.output_stop == "confirmed"
    feed(helper.evidence(160))
    feed(helper.intent("resume_guidance", 170))
    danger = helper.evidence(180)
    danger["data"].update(priority="emergency", danger={"source_ref": "synthetic-danger",
                            "state_id": "danger-1", "text": "请停下",
                            "valid_until_mono_ms": 300})
    danger["data"]["space"]["approved"] = False
    feed(danger)
    second = helper.evidence(190)
    second["data"].update(priority="emergency", danger={"source_ref": "synthetic-danger",
                            "state_id": "danger-2", "text": "请停下",
                            "valid_until_mono_ms": 310})
    second["data"]["space"]["approved"] = False
    stable = feed(second)
    assert not [x for x in stable if x["type"] == "guidance.event"]
    recovery = feed(helper.evidence(200, text="通路恢复，请继续"))
    assert any(x["type"] == "guidance.event" for x in recovery)
    feed(helper.intent("end_guidance", 210))

    # 原始深度记录只有采集摘要，没有空间许可；历史时间不被改成现场时钟。
    depth_path = ROOT / "Big_idea/验证记录/20261109-D435i前方门深度/result.json"
    depth_digest = sha(depth_path)
    raw = json.loads(depth_path.read_text(encoding="utf-8"))
    depth = helper.evidence(300)
    depth["evidence_mode"] = "replay"
    depth["data"]["source_record_time"] = raw.get("frame_monotonic_s")
    depth["data"]["source_record_sha256"] = depth_digest
    depth["data"]["space"].update(schema=raw.get("schema", "raw-depth-record"), approved=False,
                                    movement_permission=raw.get("movement_permission", False),
                                    source_ref=f"{depth_path}#sha256={depth_digest}", text=None)
    feed(depth)
    rejected = feed(helper.intent("start_guidance", 310, req="historical-depth"))
    assert next(x for x in rejected if x["type"] == "control.result")["data"]["reason_code"] == "SPACE_NOT_APPROVED"

    # 真实录音的历史ASR文本只作为负例，下面的意图候选是显式构造的测试输入。
    probe_path = ROOT / "历史归档/Hardware_Validation/验证记录/20261104-CM5唤醒延迟诊断/replay_probe.json"
    wav_path = probe_path.parent / "human-wake-3attempts.wav"
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    finals = [event["text"] for run in probe["asr_runs"] for event in run.get("events", []) if event.get("final")]
    assert sha(wav_path) == probe["wav_sha256"]
    for index, phrase in enumerate(finals):
        candidate = helper.intent("start_guidance", 320 + index, req=f"historical-asr-{index}", transcript=phrase)
        candidate["data"]["source_record_sha256"] = sha(probe_path)
        candidate["data"]["historical_asr_candidate_only"] = True
        result = feed(candidate)
        assert not next(x for x in result if x["type"] == "control.result")["data"]["accepted"]

    for name, items in (("input.jsonl", inputs), ("output.jsonl", outputs)):
        (OUT / name).write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")
    verified_file = OUT / "cli_verified_output.jsonl"
    cli_run = subprocess.run([sys.executable, "cli.py", "--fixture", "--instance-id", "suite-main",
                              "--input", str(OUT / "input.jsonl"), "--output", str(verified_file)],
                             cwd=HERE, capture_output=True, text=True, encoding="utf-8")
    if cli_run.returncode != 0:
        raise RuntimeError(f"fixture CLI failed: {cli_run.stderr}")
    verified = [json.loads(line) for line in verified_file.read_text(encoding="utf-8").splitlines()]
    if any(item["type"] == "guidance.input_error" for item in verified):
        raise RuntimeError("fixture CLI reported input error; see cli_verified_output.jsonl")
    if not any(item.get("type") == "control.result" and item.get("data", {}).get("operation_state") == "completed"
               and item.get("request_id") == "pause_guidance" for item in verified):
        raise RuntimeError("fixture CLI did not complete pause cancellation")
    summary = {"result": "passed", "evidence": "synthetic logic and historical rejection only",
               "case_count": 3, "controller_instance_id": "suite-main",
               "cli_file_replay": "passed", "source_versions": {
                   "interaction_contract_sha256": sha(ROOT / "Big_idea/语音交互任务下达/02-主控与交互接口合同.md"),
                   "spatial_check_code_sha256": sha(ROOT / "Main_Control/spatial_check/check.py"),
                   "depth_record_sha256": depth_digest, "asr_probe_sha256": sha(probe_path),
                   "human_audio_sha256": sha(wav_path),
                   "control_code_sha256": sha(HERE / "control.py"),
                   "cli_code_sha256": sha(HERE / "cli.py"),
                   "test_code_sha256": sha(HERE / "test_control.py")},
               "historical_asr_finals": finals,
               "checks": ["synthetic start/repeat/pause ACK/resume/danger dedupe/recovery/end",
                          "historical depth rejected without action event",
                          "historical human ASR text rejected as start candidates"]}
    unit = subprocess.run([sys.executable, "-m", "unittest", "-v", "test_control.py"],
                          cwd=HERE, capture_output=True, text=True, encoding="utf-8")
    (OUT / "unittest_output.txt").write_text(unit.stdout + unit.stderr, encoding="utf-8")
    if unit.returncode != 0:
        raise RuntimeError("unittest failed; see unittest_output.txt")
    summary["unittest_result"] = "passed"
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"result": "passed", "output_dir": str(OUT), "historical_asr_finals": finals}, ensure_ascii=False))


if __name__ == "__main__":
    main()
