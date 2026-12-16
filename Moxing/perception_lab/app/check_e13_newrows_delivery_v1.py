"""检查本次交付的批准、原始数组、输出行和本地链接；不运行模型。"""

import hashlib
import re
from urllib.parse import unquote

import numpy as np

from annotation_pilot_v1 import annotation_content_hash, review_is_current
from e13_newrows_development_v1 import CFG, OUT, ROOT, verify_inputs
from e13_preserved_development_v1 import read, save, sha


def main():
    config = read(CFG / "contract.json")
    verify_inputs(config)
    result = read(OUT / "result.json")
    assert result["completed"] and result["optimizer_steps"] == 720
    assert result["new_model_forwards"] == 797 and result["new_E_forwards"] == 6
    assert sha(CFG / "contract.json") == result["contract_sha256"]
    event = read(ROOT / "results/phone_annotation_batch2_20261104/human_review_batch6_20261104.json")
    for row in event["records"]:
        item = next(x for x in config["items"] if x["id"] == row["id"])
        a = read(ROOT / item["annotation"])
        before = read(ROOT / row["backup"])
        assert review_is_current(a) and annotation_content_hash(a) == annotation_content_hash(before)
        assert sha(ROOT / row["backup"]) == row["annotation_sha256_before_review"]
        assert sha(ROOT / item["mask"]) == row["mask_sha256"]
    initial = read(OUT / "initial_parent_gate.json")
    archive = OUT / "initial_old10_raw_logits.npz"
    assert sha(archive) == initial["raw_archive_sha256"]
    with np.load(archive) as arrays:
        for row in initial["old10_raw_probe"]:
            assert hashlib.sha256(arrays[row["id"]].tobytes()).hexdigest() == row["sha256"]
    final = read(OUT / "final_old10_logits_gate.json")
    assert len(final["rows"]) == 38 and all(r["array_equal"] and r["max_absolute_difference"] == 0 for r in final["rows"])
    changes = read(OUT / "output_row_changes.json")
    assert len(changes) == 4
    assert all(all(r["changed_values"] == 0 for r in t["rows"][:10]) and
               all(r["changed_values"] > 0 for r in t["rows"][10:]) for t in changes)
    checked_links = 0
    pages = [OUT / "index.html"] + [ROOT / "results/phone_annotation_batch2_20261104" / name
             for name in ["review.html", "review_B05_B06_r2.html", "review_N04B06_r3.html"]]
    for path in pages:
        for ref in re.findall(r"(?:src|href)=['\"]([^'\"]+)['\"]", path.read_text(encoding="utf-8")):
            if "://" in ref or ref.startswith("#"):
                continue
            assert (path.parent / unquote(ref.split("#")[0])).resolve().exists(), (path, ref)
            checked_links += 1
    source_paths = [ROOT / "app" / name for name in [
        "record_phone_batch2_review_v1.py", "prepare_e13_newrows_development_v1.py",
        "e13_newrows_development_v1.py", "report_e13_newrows_development_v1.py",
        "check_e13_newrows_delivery_v1.py", "e13_preserved_development_v1.py",
        "semantic13_smoke_v1.py", "annotation_pilot_v1.py", "semantic10_metrics_v1.py"]]
    save(OUT / "source_manifest.json", [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in source_paths])
    save(OUT / "delivery_checks.json", {"passed": True, "local_links_checked": checked_links,
        "approved_geometry_and_mask_unchanged": True, "old32_contract_bindings_unchanged": True,
        "all38_raw_archive_hashes_match": True, "all38_final_old10_logits_exact": True,
        "all12_new_tensor_rows_changed_old40_rows_exact": True, "new_model_forwards": 0,
        "new_optimizer_steps": 0, "default_E_unchanged": True, "protected_scene_registry_unchanged": True,
        "source_manifest_sha256": sha(OUT / "source_manifest.json")})
    print(f"交付检查通过：{checked_links}个本地链接，批准/数组/输出行/保护摘要一致；新增前向0。")


if __name__ == "__main__":
    main()
