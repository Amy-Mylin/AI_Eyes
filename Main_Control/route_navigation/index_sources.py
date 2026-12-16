"""生成本轮源码与证据哈希索引；不重算或覆盖任何已接纳结果。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
OUT = HERE / "evidence/task_direction_dynamic_v1/source_manifest.json"
SOURCES = ("navigation.py", "task_direction.py", "dynamic_replay.py", "freeze_dynamic_inputs.py",
           "background_pixel_audit.py", "task_direction_demo.py", "replay.py", "failure_replay.py",
           "test_navigation.py", "test_task_direction.py", "verify.py", "index_sources.py")
SNAPSHOTS = ("evidence/baseline_navigation.py", "evidence/candidate_round1_navigation.py",
             "evidence/candidate_round2_navigation.py",
             "evidence/v1_reproduced_20261110/navigation.py",
             "evidence/v1_reproduced_20261110/reproduce_v1.py")
RESULTS = ("evidence/dynamic_input_manifest.json", "evidence/background_pixel_audit.json",
           "evidence/dynamic_baseline_result.json", "evidence/dynamic_candidate_round1_result.json",
           "evidence/dynamic_candidate_round2_result.json", "evidence/dynamic_candidate_round2_safety_result.json",
           "evidence/replay_result.json", "evidence/development_route.json",
           "evidence/v1_reproduced_20261110/reproduced_replay_result.json",
           "evidence/task_direction_dynamic_v1/replay_result.json",
           "evidence/task_direction_dynamic_v1/development_route.json",
           "evidence/task_direction_dynamic_v1/candidate_round2_pre_safety/replay_result.json",
           "evidence/task_direction_dynamic_v1/candidate_round2_pre_safety/development_route.json",
           "evidence/task_direction_dynamic_v1/positive165408_round2_safety/replay_result.json",
           "evidence/task_direction_dynamic_v1/task_direction_result.json",
           "evidence/task_direction_dynamic_v1/validation_result.json",
           "evidence/task_direction_dynamic_v1/failure_replay.json")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    bundle = hashlib.sha256()
    sources = {}
    for name in SOURCES:
        content = (HERE / name).read_bytes()
        sources[name] = hashlib.sha256(content).hexdigest()
        bundle.update(name.encode() + b"\n" + content)
    snapshots = {name: digest(HERE / name) for name in SNAPSHOTS}
    results = {name: digest(HERE / name) for name in RESULTS}
    frozen = json.loads((HERE / "evidence/dynamic_input_manifest.json").read_text(encoding="utf-8"))
    rounds = {"baseline": "evidence/baseline_navigation.py",
              "round1": "evidence/candidate_round1_navigation.py",
              "round2_before_conflict_guard": "evidence/candidate_round2_navigation.py",
              "round2_safety": "navigation.py"}
    for label, source in rounds.items():
        expected = (frozen["source_code_sha256"]["navigation.py"] if label == "baseline" else
                    json.loads((HERE / "evidence" / ("dynamic_candidate_round2_safety_result.json" if label == "round2_safety" else
                                                     f"dynamic_candidate_{label.replace('round2_before_conflict_guard', 'round2')}_result.json")).read_text(encoding="utf-8"))["locator_sha256"])
        actual = sources[source] if source in sources else snapshots[source]
        if actual != expected:
            raise ValueError(f"round_source_hash_mismatch:{label}")
    accepted = json.loads((HERE / "evidence/development_route.json").read_text(encoding="utf-8"))
    if accepted["route_revision"] != "e4727c6dcaf94ebae77afbdb9bb6a6ada059eb5633f19d9fa69db4909767ed38":
        raise ValueError("accepted_route_changed")
    output = {"schema": "route-source-index.v1", "source_bundle_sha256": bundle.hexdigest(),
              "sources": sources, "snapshots": snapshots, "results": results,
              "round_sources": rounds, "accepted_route_revision": accepted["route_revision"],
              "old_replay_json_provenance": "2026-11-10 actual rerun with frozen v1 navigation.py; original first-run JSON unavailable after overwrite"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"source_bundle_sha256": output["source_bundle_sha256"],
                      "accepted_route_revision": output["accepted_route_revision"]}, ensure_ascii=False))
