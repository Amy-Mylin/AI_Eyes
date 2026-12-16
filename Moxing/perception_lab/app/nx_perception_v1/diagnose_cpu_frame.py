"""固定已知椅子帧的盒端 CPU 对照；只核模型类别输出，不作性能验收。"""

import json
import os
from pathlib import Path
import time

import cv2
import torch

from measure_file_10min import load_config, module_path, sha256


def main():
    path, config = load_config()
    source = module_path(config["source"])
    weight = module_path(config["weight"])
    if sha256(source) != config["source_sha256"] or sha256(weight) != config["weight_sha256"]:
        raise RuntimeError("原片或权重摘要不符")
    root = Path(__file__).resolve().parents[2]
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      YOLO_CONFIG_DIR=str(root / ".cache/ultralytics"),
                      TORCH_HOME=str(root / ".cache/torch"),
                      XDG_CACHE_HOME=str(root / ".cache/xdg"))
    from ultralytics import YOLOE
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    from ultralytics.nn.tasks import YOLOEModel

    def reject_text(*args, **kwargs):
        raise RuntimeError("免提示词模式不加载文本编码器")

    YOLOEModel.get_text_pe = reject_text
    torch.jit.load = reject_text
    torch.set_num_threads(4)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError("原片无法打开")
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, 7231)
        ok, image = capture.read()
        if not ok:
            raise RuntimeError("已知帧无法读取")
        pts_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
    finally:
        capture.release()
    model = YOLOE(str(weight))
    settings = config["predictor"]
    predictor = SegmentationPredictor(overrides=dict(
        imgsz=settings["imgsz"], quantize=32, device="cpu", batch=1,
        conf=settings["conf"], iou=settings["iou"], max_det=settings["max_det"],
        retina_masks=settings["retina_masks"], classes=settings["classes"],
        rect=True, nms=True, agnostic_nms=True, augment=False, compile=False,
        save=False, verbose=False, task="segment", mode="predict",
    ))
    predictor.setup_model(model=model.model, verbose=False)
    predictor.done_warmup = True
    t0 = time.perf_counter()
    result = predictor(source=image)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(json.dumps({"source_pts_s": pts_s, "config_sha256": sha256(path),
                      "weight_sha256": config["weight_sha256"],
                      "device": str(predictor.model.device), "torch": torch.__version__,
                      "classes": [int(value) for value in result.boxes.cls.tolist()],
                      "confidences": [float(value) for value in result.boxes.conf.tolist()],
                      "elapsed_ms": elapsed_ms}, ensure_ascii=False))


if __name__ == "__main__":
    main()
