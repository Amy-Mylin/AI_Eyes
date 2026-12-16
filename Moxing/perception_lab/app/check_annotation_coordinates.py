"""核查草稿坐标与栅格化意图，不对标注语义正确性作人工验收。"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/xiamen_annotation_pilot_v1"
OUT = ROOT / "results/xiamen_annotation_pilot_v1"
CANVASES = {"X01": (596, 900), "X08": (674, 900), "X17": (900, 600), "X22": (675, 900)}
ANCHORS = {
    "X01": [(120, 750, 1), (470, 820, 0), (281, 840, 5)],
    # 320,460落在已注明的轨道/缝隙歧义带；另取300,460核查杆件孔洞内的地面。
    "X08": [(300, 460, 0), (320, 460, 255), (100, 447, 5)],
    "X17": [(430, 500, 3)],
    "X22": [(430, 595, 3)],
}

checks = []
for ident, values in ANCHORS.items():
    arr = np.asarray(Image.open(DATA / "masks" / f"{ident}.png"))
    height, width = arr.shape
    cw, ch = CANVASES[ident]
    for x, y, expected in values:
        px, py = round(x / cw * (width - 1)), round(y / ch * (height - 1))
        actual = int(arr[py, px])
        checks.append({"sample": ident, "drafting_xy": [x, y], "mask_xy": [px, py],
                       "expected_draft_class": expected, "actual": actual, "pass": actual == expected})
result = {"scope": "仅栅格化与草稿意图一致性；非人工真值验证", "items": checks, "pass": all(x["pass"] for x in checks)}
(OUT / "coordinate_anchor_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False))
