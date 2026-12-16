"""用已有真实图片和类别图比较叠加实现；不重新运行模型。"""

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(args.threads)
    config = json.loads((ROOT / "configs/cm5_pipeline_v1/config.json").read_text())
    palette = np.asarray(config["colors_rgb"], np.uint8)
    lut = np.zeros((256, 1, 3), np.uint8)
    lut[:len(palette), 0] = palette[:, ::-1]
    rows = []
    for sample in config["samples"]:
        image = cv2.imdecode(np.fromfile(ROOT / sample["path"], np.uint8), cv2.IMREAD_COLOR)
        mask = cv2.imdecode(np.fromfile(ROOT / sample["pc_mask"], np.uint8), cv2.IMREAD_GRAYSCALE)
        assert mask.dtype == np.uint8 and mask.shape == image.shape[:2] and mask.max() < len(palette)
        colors_old = palette[mask][:, :, ::-1]
        colors_new = cv2.applyColorMap(mask, lut)
        overlay_old = cv2.addWeighted(image, 0.5, colors_old, 0.5, 0)
        overlay_new = cv2.addWeighted(image, 0.5, colors_new, 0.5, 0)
        timing = {"numpy_ms": [], "opencv_lut_ms": []}
        # 交替顺序只检查叠加成本，不混入文件读取或模型前向。
        for repeat in range(14):
            for method in (("numpy", "opencv_lut") if repeat % 2 == 0 else ("opencv_lut", "numpy")):
                begin = time.perf_counter()
                colors = np.asarray(config["colors_rgb"], np.uint8)[mask][:, :, ::-1] if method == "numpy" else cv2.applyColorMap(mask, lut)
                overlay = cv2.addWeighted(image, 0.5, colors, 0.5, 0)
                elapsed = (time.perf_counter() - begin) * 1000
                if repeat >= 2:
                    timing[method + "_ms"].append(elapsed)
                del colors, overlay
        row = {"id": sample["id"], "shape": list(image.shape),
               "colors_identical": bool(np.array_equal(colors_old, colors_new)),
               "overlay_identical": bool(np.array_equal(overlay_old, overlay_new)),
               "different_overlay_bytes": int(np.count_nonzero(overlay_old != overlay_new)),
               "timing": {key: {"p50": float(np.median(values)), "p95": float(np.percentile(values, 95))} for key, values in timing.items()}}
        rows.append(row)
    result = {"machine": platform.machine(), "opencv": cv2.__version__, "numpy": np.__version__, "threads": args.threads,
              "scope": "已有4图/19类mask的叠加字节一致性；不是模型准确率或ARM性能推算",
              "rows": rows, "all_identical": all(r["colors_identical"] and r["overlay_identical"] for r in rows)}
    (args.out / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    if not result["all_identical"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
