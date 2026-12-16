"""核对四张封存PNG与缓存绑定；只读文件，不启动模型或设备。"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/nx_consistency_resume_20261110/regression_refs"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    frozen = json.loads((OUT / "frozen_selection.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT / "artifact_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 4
    assert sha(OUT / "frozen_selection.json") == manifest["frozen_selection_sha256"]
    for key, path_key in (("source_video_sha256", "source_video"),
                          ("cached_observations_sha256", "cached_observations"),
                          ("source_timeline_sha256", "source_timeline")):
        assert sha(ROOT / frozen[path_key]) == frozen[key] == manifest[key]
    cached = {row["tick"]: line for line in (ROOT / frozen["cached_observations"]).read_text(encoding="utf-8").splitlines()
              if (row := json.loads(line))}
    for item in manifest["frames"]:
        png = ROOT / item["png"]
        frame = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        assert frame is not None and frame.dtype == np.uint8 and list(frame.shape[:2]) == item["image_hw"]
        assert frame.shape[2] == 3 and frame.flags.c_contiguous
        assert sha(png) == item["png_sha256"]
        assert hashlib.sha256(frame.tobytes(order="C")).hexdigest() == item["bgr_contiguous_sha256"]
        assert hashlib.sha256(cached[item["tick"]].encode("utf-8")).hexdigest() == item["cached_row_sha256_utf8_without_newline"]
    print(json.dumps({"verified_frames": 4, "input_and_png_sha": "pass", "bgr_pixel_sha": "pass",
                      "cached_rows": "pass", "new_model_forwards": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()
