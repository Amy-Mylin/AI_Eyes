"""固定源帧与同图模型链诊断；结果仅写独立测试目录。"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(array):
    value = np.ascontiguousarray(array)
    return {"shape": list(value.shape), "dtype": str(value.dtype),
            "sha256": sha(value.tobytes()), "min": float(value.min()),
            "max": float(value.max()), "mean": float(value.mean()),
            "samples": value.reshape(-1)[:12].astype(float).tolist()}


def get_frame(source, frame_index):
    cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError("无法打开固定视频")
    try:
        meta = cap.get(cv2.CAP_PROP_ORIENTATION_META)
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        auto = cap.get(cv2.CAP_PROP_ORIENTATION_AUTO)
        if meta and auto != 1:
            raise RuntimeError("无法按视频元数据恢复方向")
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, image = cap.read()
        if not ok:
            raise RuntimeError("固定帧读取失败")
        return image, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, cap.getBackendName(), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), meta, auto
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--frame-index", type=int, default=217)
    parser.add_argument("--input-png", type=Path)
    parser.add_argument("--weight", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--half", action="store_true", help="仅诊断候选FP16，不改变固定运行配置")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("输出目录已存在")
    args.out.mkdir(parents=True)
    data = {"frame_index": args.frame_index, "cv2": cv2.__version__}
    if args.source:
        image, pts, backend, count, meta, auto = get_frame(args.source, args.frame_index)
        data.update(source_sha256=sha(args.source.read_bytes()), pts_s=pts,
                    backend=backend, source_frame_count=count,
                    orientation_meta_deg=meta, orientation_auto=auto,
                    frame=digest(image))
        cv2.imwrite(str(args.out / "decoded.png"), image, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    elif args.input_png:
        image = cv2.imread(str(args.input_png), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("PNG 无法读取")
        data.update(input_png_sha256=sha(args.input_png.read_bytes()), frame=digest(image))
    else:
        parser.error("须提供 --source 或 --input-png")
    if args.weight:
        os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
        import torch
        import ultralytics
        from ultralytics import YOLOE
        from ultralytics.models.yolo.segment.predict import SegmentationPredictor
        from ultralytics.nn.tasks import YOLOEModel

        def reject_text(*a, **kw):
            raise RuntimeError("禁止文本编码器")

        YOLOEModel.get_text_pe = reject_text
        torch.jit.load = reject_text
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cv2.setNumThreads(2)
        model = YOLOE(str(args.weight))
        predictor = SegmentationPredictor(overrides=dict(
            imgsz=960, quantize=32, device=args.device, batch=1, conf=.25,
            iou=.7, max_det=50, retina_masks=True, classes=[821, 741],
            rect=True, nms=True, agnostic_nms=True, augment=False,
            compile=False, save=False, verbose=False, half=args.half,
            task="segment", mode="predict"))
        predictor.setup_model(model=model.model, verbose=False)
        predictor.done_warmup = True
        trace = {}
        original_preprocess = predictor.preprocess
        from ultralytics.models.yolo.detect import predict as detect_predict
        original_nms = detect_predict.nms.non_max_suppression

        def preprocess(*a, **kw):
            tensor = original_preprocess(*a, **kw)
            trace["preprocess"] = digest(tensor.detach().float().cpu().numpy())
            return tensor

        def first_tensor(value):
            if isinstance(value, torch.Tensor):
                return value
            if isinstance(value, (tuple, list)):
                for part in value:
                    found = first_tensor(part)
                    if found is not None:
                        return found
            return None

        def head_hook(_module, _inputs, output):
            raw = first_tensor(output)
            if raw is None:
                return
            values = raw.detach().float().cpu().numpy()
            trace["raw_head"] = digest(values)
            if values.ndim == 3 and values.shape[1] > 822:
                class_scores = values[0, 4:, :]
                for cls in (821, 741):
                    scores = class_scores[cls]
                    best = int(np.argmax(scores))
                    trace[f"class_{cls}"] = {"max": float(scores[best]), "index": best,
                                               "top5": sorted(scores.tolist(), reverse=True)[:5]}

        def nms(*a, **kw):
            raw = first_tensor(a[0])
            if raw is not None:
                trace["nms_input"] = digest(raw.detach().float().cpu().numpy())
            result = original_nms(*a, **kw)
            trace["nms_output"] = [digest(item.detach().float().cpu().numpy()) if item.numel()
                                   else {"shape": list(item.shape), "empty": True} for item in result]
            return result

        predictor.preprocess = preprocess
        hook = predictor.model.model.register_forward_hook(head_hook)
        detect_predict.nms.non_max_suppression = nms
        result = predictor(source=image)[0]
        hook.remove()
        detect_predict.nms.non_max_suppression = original_nms
        if args.device != "cpu":
            torch.cuda.synchronize(0)
        trace["result"] = {"classes": result.boxes.cls.int().cpu().tolist(),
                           "confidences": result.boxes.conf.cpu().tolist(),
                           "boxes": result.boxes.xyxy.cpu().tolist(),
                           "mask_nonzero": [int(mask.count_nonzero()) for mask in result.masks.data]
                           if result.masks is not None else []}
        if result.masks is not None:
            for index, mask in enumerate(result.masks.data):
                cv2.imwrite(str(args.out / f"mask_{index}.png"),
                            mask.byte().cpu().numpy() * 255)
        trace["versions"] = {"torch": torch.__version__, "ultralytics": ultralytics.__version__,
                             "device": str(predictor.model.device), "fp16": bool(predictor.model.fp16),
                             "weight_sha256": sha(args.weight.read_bytes())}
        data["trace"] = trace
    (args.out / "trace.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"pts_s": data.get("pts_s"), "frame": data["frame"]["sha256"],
                      "result": data.get("trace", {}).get("result")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
