"""留下合成成功、畸形输入失败和恢复的同一输出目录原始快照。"""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from test_check_design import PACKAGE, SCRIPT, fixture


def main():
    evidence = PACKAGE / "results" / "regression_evidence"
    sources = evidence / "synthetic_sources"
    sources.mkdir(parents=True, exist_ok=True)
    data = fixture(sources)
    live_input = evidence / "live_input.json"
    current = evidence / "current"
    stages = []
    tool_sha256 = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    original_part = data["parts"][0]
    for number, name, replacement, expected, transition in (
        (1, "success", original_part, 0, "initial_success"),
        (2, "malformed_record", "bad-record", 1, "prior_success_revoked"),
        (3, "recovered", original_part, 0, "success_restored"),
    ):
        data["parts"][0] = replacement
        live_input.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        proc = subprocess.run([sys.executable, str(SCRIPT), "--input", str(live_input), "--out", str(current)],
                              capture_output=True, text=True)
        if proc.returncode != expected:
            raise RuntimeError(f"{name}: exit={proc.returncode}, expected={expected}, stderr={proc.stderr}")
        stage = evidence / f"{number:02d}_{name}"
        stage.mkdir(parents=True, exist_ok=True)
        for source, target in ((live_input, stage / "input.json"),
                               (current / "readiness.json", stage / "readiness.json"),
                               (current / "review.md", stage / "review.md")):
            shutil.copy2(source, target)
        report = json.loads((stage / "readiness.json").read_text(encoding="utf-8"))
        if (report["evidence_kind"] != "synthetic_fixture"
                or report["tool_version"] != "1.1.0"
                or report["check_design_sha256"] != tool_sha256
                or not report["generated_at_utc"]
                or any(report[key] for key in ("manufacturing_release", "balance_verified", "wearing_verified"))):
            raise RuntimeError(f"{name}: 合成来源、工具版本或放行边界不一致")
        if (number == 2 and (report["software_status"] != "failed" or report["mass"] is not None)):
            raise RuntimeError(f"{name}: 旧成功结果未被撤销")
        if (number != 2 and (report["software_status"] != "passed" or report["mass"] is None)):
            raise RuntimeError(f"{name}: 合成成功结果未恢复")
        stages.append({"stage": name, "exit_code": proc.returncode,
                       "transition_result": transition,
                       "run_id": report["run_id"], "software_status": report["software_status"],
                       "design_status": report["design_status"],
                       "tool_version": report["tool_version"],
                       "check_design_sha256": report["check_design_sha256"],
                       "generated_at_utc": report["generated_at_utc"],
                       "evidence_kind": report["evidence_kind"],
                       "mass_present": report["mass"] is not None,
                       "mass_note": report["mass"]["note"] if report["mass"] is not None else None,
                       "manufacturing_release": report["manufacturing_release"],
                       "balance_verified": report["balance_verified"],
                       "wearing_verified": report["wearing_verified"]})
    (evidence / "summary.json").write_text(json.dumps({"evidence_kind": "synthetic_fixture",
                                                        "stages": stages}, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    print(json.dumps(stages, ensure_ascii=False))


if __name__ == "__main__":
    main()
