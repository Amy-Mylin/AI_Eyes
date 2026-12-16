"""第二批关键坐标、首批批准内容及文件完整性检查；不代替真人判断。"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from annotation_pilot_v1 import DATA, RESULTS, review_is_current, write_json

ANCHORS = {
    "X04": [(200,550,1),(665,344,7),(435,336,6)],
    "X05": [(450,620,0),(430,400,5),(160,350,255),(450,545,3)],
    "X06": [(450,600,0),(590,480,6),(450,471,5),(850,590,5)],
    "X07": [(450,600,0),(735,450,6),(320,435,6),(500,100,255)],
    "X13": [(460,580,1),(202,440,5),(440,649,5),(625,570,6)],
    "X14": [(430,540,0),(50,510,3),(230,470,8),(20,640,255),(128,430,5)],
}


def main():
    coordinates, shapes, artifacts = [], [], []
    approval_files = sorted(RESULTS.glob("human_review_*.json"))
    evidence_samples = {}
    for path in approval_files:
        evidence = json.loads(path.read_text(encoding="utf-8"))
        for sample in evidence["samples"]:
            if sample["id"] in evidence_samples:
                raise ValueError(f"存在重复批准来源：{sample['id']}")
            evidence_samples[sample["id"]] = sample
    for ident, values in ANCHORS.items():
        annotation = json.loads((DATA / "annotations" / f"{ident}.json").read_text(encoding="utf-8"))
        mask_image = Image.open(DATA / "masks" / f"{ident}.png")
        mask = np.asarray(mask_image)
        cw,ch = annotation["drafting_preview_wh"]
        h,w = mask.shape
        for x,y,expected in values:
            px,py = round(x/cw*(w-1)), round(y/ch*(h-1))
            actual = int(mask[py,px])
            coordinates.append({"sample":ident,"drafting_xy":[x,y],"mask_xy":[px,py],
                                "expected":expected,"actual":actual,"pass":actual == expected})
        all_points = []
        for item in annotation["regions"] + annotation["risk_regions"]:
            all_points.extend(item["points"])
            for field in ("holes","width_probes","edge_lines"):
                for part in item.get(field,[]):
                    all_points.extend(part)
        shapes.append({"id":ident, "channel_dtype_pass":mask_image.mode == "L" and mask.dtype == np.uint8,
                       "all_nested_coordinates_in_bounds":all(0 <= v <= 1000 for pt in all_points for v in pt),
                       "review_matches_evidence":review_is_current(annotation) == (ident in evidence_samples)})
        for path in [DATA/"annotations"/f"{ident}.json", DATA/"working_images"/f"{ident}.png",
                     DATA/"masks"/f"{ident}.png", RESULTS/"overlays"/f"{ident}.jpg"]:
            artifacts.append({"path":str(path),"bytes":path.stat().st_size,
                              "sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    protected = []
    for sample in evidence_samples.values():
        ident = sample["id"]
        annotation = json.loads((DATA/"annotations"/f"{ident}.json").read_text(encoding="utf-8"))
        changed = copy.deepcopy(annotation)
        changed["regions"][0]["points"][0][0] += 0.1
        protected.append({"id":ident, "approval_current":review_is_current(annotation),
                          "mask_unchanged":hashlib.sha256((DATA/"masks"/f"{ident}.png").read_bytes()).hexdigest() == sample["mask_sha256_at_approval"],
                          "edited_copy_approval_rejected":not review_is_current(changed)})
    checks = json.loads((RESULTS/"checks.json").read_text(encoding="utf-8"))
    risk_rows = json.loads((RESULTS/"risk_visibility.json").read_text(encoding="utf-8"))
    empty_risks = [r for r in risk_rows if r["sample_id"] in ANCHORS and r["working_expected_pixels"] == 0]
    result = {
        "scope":"文件、坐标和批准完整性，不证明标签语义正确或模型准确率",
        "coordinate_anchors":coordinates, "shape_checks":shapes,
        "approved_annotation_protection":protected, "artifact_files":artifacts,
        "empty_selected_risks":empty_risks,
        "pass":checks["technical_checks_pass"] and all(r["pass"] for r in coordinates)
               and all(all(v for k,v in r.items() if k != "id") for r in shapes+protected)
               and not empty_risks,
        "human_reviewed":len(protected),"pending_human_review":len(checks["samples"])-len(protected),"training_started":False,
    }
    write_json(RESULTS/"batch2_validation.json",result)
    print(json.dumps({"pass":result["pass"],"anchors":len(coordinates),
                      "failed_anchors":[r for r in coordinates if not r["pass"]],
                      "empty_selected_risks":len(empty_risks),"protected_annotations":protected},ensure_ascii=False))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
