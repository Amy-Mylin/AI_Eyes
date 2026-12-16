"""固定已知 PNG 分段计时；真实模型同图 6 次，首轮单列。"""

import json
from pathlib import Path
import statistics
import time

import cv2

from measure_file_10min import load_config, make_predictor, module_path, sha256, to_candidates


def main():
    config_path, config = load_config()
    weight = module_path(config["weight"])
    if sha256(weight) != config["weight_sha256"]:
        raise RuntimeError("权重摘要不符")
    image_path = Path(__file__).resolve().parents[2] / "results/nx_v1_trace_20261110/pc_decoded.png"
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("固定 PNG 缺失")
    predictor, torch, ultralytics = make_predictor(weight, config)
    stages = {}

    def wrap(name):
        original = getattr(predictor, name)

        def measured(*args, **kwargs):
            torch.cuda.synchronize(0)
            started = time.perf_counter_ns()
            result = original(*args, **kwargs)
            torch.cuda.synchronize(0)
            stages[name] = (time.perf_counter_ns() - started) / 1e6
            return result

        setattr(predictor, name, measured)

    for name in ("preprocess", "inference", "postprocess"):
        wrap(name)
    rows = []
    for index in range(6):
        started = time.perf_counter_ns()
        result = predictor(source=image)[0]
        torch.cuda.synchronize(0)
        predict_ms = (time.perf_counter_ns() - started) / 1e6
        started = time.perf_counter_ns()
        candidates = to_candidates(result, image.shape[:2])
        contour_ms = (time.perf_counter_ns() - started) / 1e6
        rows.append({"index": index, "predict_ms": predict_ms, "contour_ms": contour_ms,
                     "candidate_count": len(candidates), **stages})
    print(json.dumps({"input_sha256": sha256(image_path),
                      "weight_sha256": config["weight_sha256"],
                      "config_sha256": sha256(config_path),
                      "device": str(predictor.model.device),
                      "rows": rows,
                      "median_warm_ms": {key: statistics.median(row[key] for row in rows[1:])
                                         for key in ("predict_ms", "preprocess", "inference",
                                                     "postprocess", "contour_ms")}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
