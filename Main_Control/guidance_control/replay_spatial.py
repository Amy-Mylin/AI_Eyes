"""把已有空间结果或原始深度记录包装成拒绝路径回放，不补造行动许可。"""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    raw_bytes = args.source.read_bytes()
    raw = json.loads(raw_bytes)
    digest = hashlib.sha256(raw_bytes).hexdigest()
    source_schema = raw.get("schema", "raw-depth-record")
    # 回放时钟只用于测试消息次序，不能改写原始采集时间或变成实时空间依据。
    e = {"type": "guidance.evidence", "timestamp_mono_ms": 100,
         "clock_id": "fixture-replay-clock", "producer": {"role": "test_fixture", "instance_id": "replay-spatial"},
         "evidence_mode": "replay", "data": {
             "clock_id": "fixture-replay-clock", "sequence": 1,
             "observed_mono_ms": 100, "valid_until_mono_ms": 400,
             "source_record_sha256": digest,
             "source_record_time": raw.get("frame_monotonic_s"),
             "space": {"schema": source_schema, "approved": False,
                       "movement_permission": raw.get("movement_permission", False),
                       "state_id": "historical-record", "source_ref": f"{args.source}#sha256={digest}",
                       "coordinate_frame": "camera", "valid_until_mono_ms": 400,
                       "text": None}}}
    intent = {"schema_version": "interaction.v0.1", "type": "control.intent",
              "message_id": "replay-intent", "request_id": "replay-start", "session_id": "replay-session",
              "timestamp_mono_ms": 110, "deadline_mono_ms": 210,
              "clock_id": "fixture-replay-clock",
              "evidence_mode": "synthetic", "producer": {"role": "test_fixture", "instance_id": "replay-spatial"},
              "data": {"action": "start_guidance", "utterance_id": "fixture-utterance",
                       "final_transcript": "开始引导", "asr_stage": "final",
                       "source_kind": "synthetic_fixture", "user_confirmed": True,
                       "target_ref": {"kind": "local"}}}
    print(json.dumps(e, ensure_ascii=False))
    print(json.dumps(intent, ensure_ascii=False))


if __name__ == "__main__":
    main()
