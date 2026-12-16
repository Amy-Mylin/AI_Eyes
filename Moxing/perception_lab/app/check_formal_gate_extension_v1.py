"""只验证正式准入新增边界，单独保存结果，不改既有smoke审计历史。"""
import copy
import json

from training_gate_v1 import ROOT, CONFIG, audit, independent_evidence_errors, read, save, self_test, sha

OUT = ROOT / "results/training_preflight_v1"


def main():
    record = {"source_family": "fixture_family", "location": "fixture_location",
              "capture_batch": "fixture_complete_batch", "capture_date": "fixture_date"}
    evidence = {"kind": "independent_capture_record", "verified": True, "reviewer": "SYNTHETIC ONLY",
                "recording_family": record["source_family"], "location": record["location"],
                "full_batch": record["capture_batch"], "capture_date": record["capture_date"], "sample_ids": ["F0"]}
    tests = [{"case": "positive_matching_capture_evidence", "pass": independent_evidence_errors(evidence, record, "F0") == []}]
    for field in ("recording_family", "location", "full_batch", "capture_date"):
        modified = dict(evidence)
        modified[field] = "different_nonempty_value"
        codes = independent_evidence_errors(modified, record, "F0")
        tests.append({"case": "nonempty_but_mismatched_" + field,
                      "expected_code": "independent_capture_provenance_mismatch", "observed": codes,
                      "pass": "independent_capture_provenance_mismatch" in codes})
    codes = independent_evidence_errors(evidence, record, "OTHER")
    tests.append({"case": "evidence_does_not_cover_sample", "observed": codes,
                  "pass": "independent_capture_sample_not_covered" in codes})
    result = audit(ROOT, read(CONFIG), purpose="formal_train")
    save(OUT / "formal_extension_current_audit.json", result)
    tests.append({"case": "smoke_contract_cannot_authorize_formal_train", "pass": any(
        x["code"] == "formal_contract_purpose_mismatch" for x in result["blockers"])})
    regression = self_test()
    save(OUT / "gate_regression_after_formal_extension.json", regression)
    summary = {"all_pass": all(x["pass"] for x in tests) and regression["all_pass"], "cases": tests,
               "full_regression_pass": regression["all_pass"], "full_regression_case_count": len(regression["cases"]),
               "gate_source_sha256": sha(ROOT / "app/training_gate_v1.py"),
               "historical_smoke_audits_modified": False, "model_forward_calls": 0, "optimizer_steps": 0}
    save(OUT / "formal_extension_checks.json", summary)
    print(json.dumps({"all_pass": summary["all_pass"], "new_cases": len(tests),
                      "regression_cases": len(regression["cases"])}, ensure_ascii=False))
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
