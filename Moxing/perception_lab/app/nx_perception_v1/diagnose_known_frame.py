"""在固定原片已知椅子帧上核盒端模型输出，限单帧两次前向。"""

import json
import time

import cv2

from measure_file_10min import load_config, make_predictor, module_path, sha256


def summary(result):
    boxes = result.boxes
    return {"count": len(boxes),
            "top": [{"class_id": int(cls), "confidence": float(conf)}
                    for cls, conf in zip(boxes.cls[:10].tolist(), boxes.conf[:10].tolist())]}


def main():
    config_path, config = load_config()
    source = module_path(config["source"])
    weight = module_path(config["weight"])
    if sha256(source) != config["source_sha256"] or sha256(weight) != config["weight_sha256"]:
        raise RuntimeError("固定输入摘要不符")
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError("固定原片无法打开")
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, 7231)
        ok, image = capture.read()
        if not ok:
            raise RuntimeError("目标时间帧解码失败")
        pts_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
    finally:
        capture.release()
    predictor, torch, ultralytics = make_predictor(weight, config)
    t0 = time.perf_counter()
    selected = predictor(source=image)[0]
    torch.cuda.synchronize(0)
    selected_ms = (time.perf_counter() - t0) * 1000
    predictor.args.classes = None
    t0 = time.perf_counter()
    unfiltered = predictor(source=image)[0]
    torch.cuda.synchronize(0)
    all_ms = (time.perf_counter() - t0) * 1000
    result = {"source_sha256": config["source_sha256"],
              "weight_sha256": config["weight_sha256"],
              "config_sha256": sha256(config_path), "source_pts_s": pts_s,
              "image_hw": list(image.shape[:2]), "device": str(predictor.model.device),
              "torch": torch.__version__, "ultralytics": ultralytics.__version__,
              "selected": summary(selected), "selected_ms": selected_ms,
              "unfiltered": summary(unfiltered), "unfiltered_ms": all_ms,
              "cuda_allocated_mib": torch.cuda.memory_allocated(0) / 1048576}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
