"""记录用户明确的四图批准并准备固定低LR训练；不自行替代真人判断。"""

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/eyeview_structure_batch_v1"
OUT = ROOT / "results/eyeview_structure_batch_v1"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    proof_path = OUT / "human_review_four_20261105.json"
    assert not proof_path.exists(), "批准记录不覆盖"
    manifest = read(DATA / "manifest.json")
    assert not manifest["training_allowed"] and len(manifest["items"]) == 4
    checks = read(OUT / "technical_checks.json")
    assert checks["all_passed"]
    records = []
    for item in manifest["items"]:
        annotation_path = ROOT / item["annotation"]
        annotation = read(annotation_path)
        assert sha(annotation_path) == item["annotation_sha256"]
        assert sha(ROOT / item["mask"]) == item["mask_sha256"]
        before = sha(annotation_path)
        original_regions = copy.deepcopy(annotation["regions"])
        annotation["human_review"] = {"status": "approved", "date": "2026-11-05",
            "source": "request_user_input_async call_04f84efe7c284fa3823620534fce0835",
            "statement": "4张均通过（已看过）", "reviewer": "user_single_reviewer"}
        annotation["training_allowed"] = True
        annotation["is_human_ground_truth"] = True
        annotation["provenance"]["human_review_source"] = annotation["human_review"]["source"]
        for region in annotation["regions"]:
            region["review_status"] = "approved_by_user"
        assert all({k: v for k, v in a.items() if k != "review_status"} ==
                   {k: v for k, v in b.items() if k != "review_status"}
                   for a, b in zip(original_regions, annotation["regions"]))
        save(annotation_path, annotation)
        labelme_path = DATA / "labelme" / f"{item['id']}.json"
        labelme = read(labelme_path)
        labelme["flags"] = {"user_reviewed": True}
        save(labelme_path, labelme)
        records.append({"id": item["id"], "annotation_sha256_before_review": before,
            "annotation_sha256_after_review": sha(annotation_path),
            "mask_sha256": sha(ROOT / item["mask"]), "geometry_changed": False})
        item.update(human_review="approved", training_allowed=True,
                    annotation_sha256=sha(annotation_path), approval=str(proof_path.relative_to(ROOT)),
                    split="train", group="user_confirmed_same_round_20261104")
    save(proof_path, {"date": "2026-11-05", "reviewer": "user_single_reviewer",
        "source": "request_user_input_async call_04f84efe7c284fa3823620534fce0835",
        "statement": "4张均通过（已看过）", "scope": "four shown partial annotations and ignore regions only",
        "records": records})
    for item in manifest["items"]:
        item["binding"] = {k: sha(ROOT / item[k]) for k in ("image", "mask", "annotation", "approval")}
    manifest.update(human_approved=4, training_allowed=True)
    save(DATA / "manifest.json", manifest)
    page = (OUT / "review.html").read_text(encoding="utf-8")
    page = page.replace("助手草稿，待本人复核", "助手起草、用户已看过并通过（2026-11-05）")
    page = page.replace("仍待真人确认", "四图已获用户单人复核，掩膜和轮廓未改")
    (OUT / "review.html").write_text(page, encoding="utf-8")
    save(OUT / "post_review_checks.json", {"approved": 4, "training_allowed": True,
        "mask_geometry_unchanged": True, "draft_technical_checks_preserved": True,
        "proof_sha256": sha(proof_path)})
    job = read(ROOT / "configs/native_person_ab_v1/data49_job.json")
    for item in manifest["items"]:
        assert item["id"] not in {x["id"] for x in job["items"]}
        job["items"].append({k: copy.deepcopy(item[k]) for k in
            ("id", "split", "image", "mask", "annotation", "approval", "binding", "group")})
    source = ROOT / "models/native_person_data49_v1/fitted_state.pt"
    assert read(ROOT / "results/native_person_data49_v1/result.json")["completed"]
    job.update(purpose="approved_eyeview_structure4_lowLR_refinement", expected_train=51,
        epochs=20, max_steps=1020, evaluate_every=1020, max_real_forwards=1074,
        resume_checkpoint={"path": str(source.relative_to(ROOT)), "sha256": sha(source)},
        resume_steps=940, start_epoch=100,
        config_directory="configs/eyeview_structure53_v1",
        result_directory="results/eyeview_structure53_v1", weight_directory="models/eyeview_structure53_v1",
        added_structure_ids=["S01", "S02", "O01", "O02"],
        causal_scope="same n/13/960, resume data49 model and optimizer, add4 approved same-round frames and20 lowLR exposures; data/order/updates differ together; no independent evaluation",
        new_labels_source={"path": str((DATA / "manifest.json").relative_to(ROOT)), "sha256": sha(DATA / "manifest.json")})
    job_path = ROOT / "configs/native_person_ab_v1/eyeview53_job.json"
    assert not job_path.exists()
    save(job_path, job)
    print({"approved_unique_images": 53, "train": 51, "seen": 2,
           "independent_test": 0, "job": str(job_path.relative_to(ROOT))})


if __name__ == "__main__":
    main()
