"""核对已批准四图的绑定、真实训练变换、页面引用，保留批准几何不动。"""

import re

import numpy as np
from PIL import Image

from e13_preserved_development_v1 import ROOT, read, save, sha
from eyeview_structure_batch_v1 import PALETTE, render
from semantic13_smoke_v1 import pair


def main():
    data = ROOT / "data/eyeview_structure_batch_v1"
    out = ROOT / "results/eyeview_structure_batch_v1"
    manifest = read(data / "manifest.json")
    assert manifest["human_approved"] == 4 and manifest["training_allowed"]
    records = []
    for item in manifest["items"]:
        assert all(sha(ROOT / item[k]) == v for k,v in item["binding"].items())
        annotation = read(ROOT / item["annotation"])
        mask = np.asarray(Image.open(ROOT / item["mask"]))
        image = Image.open(ROOT / item["image"])
        assert np.array_equal(render(annotation["regions"], image.size), mask)
        array, target, tx = pair(item)
        assert target.shape == (544, 960) and array.shape == (1, 3, 544, 960)
        rgb = (array[0].transpose(1, 2, 0) * 255).round().astype(np.uint8)
        colors = np.full(rgb.shape, 145, np.uint8)
        for c,color in PALETTE.items():
            colors[target == c] = color
        valid = target != 255
        rgb[valid] = (rgb[valid] * .52 + colors[valid] * .48).astype(np.uint8)
        Image.fromarray(rgb).save(out / f"{item['id']}_960.png")
        Image.fromarray(target).save(out / f"{item['id']}_960_mask.png")
        records.append({"id": item["id"], "approved_binding_passed": True,
            "canonical_geometry_mask_exact": True, "actual_training_transform": tx,
            "network_class_pixels": {str(c): int((target == c).sum()) for c in np.unique(target)},
            "network_mask_sha256": sha(out / f"{item['id']}_960_mask.png"),
            "network_preview_source": "same cv2/PyTorch pair() as actual training, not PIL resizing"})
    page = out / "review.html"
    refs = re.findall(r'(?:src|href)="([^"]+)"', page.read_text(encoding="utf-8"))
    assert all((page.parent / p).resolve().is_file() for p in refs)
    save(out / "approved_geometry_and_input_checks.json", {"records": records,
         "local_references_passed": len(refs), "all_passed": True,
         "no_model_forwards": True, "mask_geometry_unchanged": True})
    print({"approved": len(records), "references": len(refs), "passed": True})


if __name__ == "__main__":
    main()
