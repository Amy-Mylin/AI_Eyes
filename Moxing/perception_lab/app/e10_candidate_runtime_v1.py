"""E十类开发适配与perception_result.v1；计算有效不等于质量或通行通过。"""
import hashlib
import json
import math
from pathlib import Path
import time
import uuid

import cv2
import numpy as np
import torch
from runtime import ROOT, imwrite, overlay
from pretrain_source_R1_v1 import prepare
from development_pilot_cpu_v1 import restore
from semantic10_metrics_v1 import schema_signature

WEIGHT = ROOT / "models/head_warmup_development_v1/stage_E/last_epoch20.pt"
WEIGHT_SHA = "202c739f050442052dee588ee700e433df4203f09e77cc7439c55672686d4cdc"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_options(args):
    if getattr(args, "model", "yolo") != "yolo":
        raise ValueError("e10-dev固定选择E的n架构，--model只能为yolo，不能静默忽略pidnet/both")
    if args.backend != "torch" or args.precision != "fp32" or args.size != 960:
        raise ValueError("e10-dev只支持 --backend torch --precision fp32 --size 960；不自动回退")
    if not args.source.is_file():
        raise ValueError("e10-dev只接受存在的本地图片/视频文件，不开启摄像头")
    if getattr(args, "loop", False):
        raise ValueError("e10-dev当前不支持循环，避免把回放时间当连续采集时间")


class Semantic10E:
    def __init__(self, postprocess="opencv"):
        if postprocess not in ("opencv", "cuda"):
            raise ValueError("未知E恢复方式")
        if postprocess == "cuda":
            selection = ROOT / "results/perception_latency_v1/selection.json"
            if not selection.exists() or not json.loads(selection.read_text())["adopt_gpu"]:
                raise ValueError("CUDA恢复未通过本轮固定门槛，保留OpenCV")
        self.postprocess = postprocess
        started = time.perf_counter()
        config = json.loads((ROOT / "configs/perception_candidate_v1/e10-dev.json").read_text(encoding="utf-8"))
        if config["checkpoint_sha256"] != WEIGHT_SHA or config["label_schema_version"] != "pilot-v0.2":
            raise ValueError("e10-dev显式配置与固定权重不符")
        if sha(WEIGHT) != WEIGHT_SHA:
            raise ValueError("E权重SHA不匹配")
        if not torch.cuda.is_available():
            raise RuntimeError("e10-dev当前是明确的CUDA Torch FP32开发路径，无CPU静默回退")
        checkpoint = torch.load(WEIGHT, map_location="cpu", weights_only=False)
        schema_signature(checkpoint["schema"])
        if (checkpoint["artifact_role"] != "development_pilot_only" or checkpoint["stage"] != "E"
                or checkpoint["epoch"] != 20 or checkpoint["trained_optimizer_steps"] != 520):
            raise ValueError("不是E末轮开发权重")
        self.names = {int(k): v for k, v in checkpoint["names"].items()}
        if self.names != {r["id"]: r["name"] for r in checkpoint["schema"]["classes"]}:
            raise ValueError("权重names与十类schema不一致")
        from ultralytics.nn.tasks import SemanticSegmentationModel
        self.model = SemanticSegmentationModel(checkpoint["yaml"], ch=3, nc=10, verbose=False).float()
        loaded = self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        if loaded.missing_keys or loaded.unexpected_keys or len(self.model.state_dict()) != 364:
            raise ValueError("E strict state不完整")
        self.model.names = dict(self.names)
        self.model.eval()
        self.model.model[-1].export = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        self.model.to("cuda:0")  # 不融合、不半精度，先维持已核验E参考行为。
        self.colors = np.array([r["rgb"] for r in checkpoint["schema"]["classes"]], np.uint8)
        self.label = "e10-dev / E末轮 / 十类开发候选，质量未验收"
        self.info = {"profile": "e10-dev", "model_id": "E_last20", "weight_path": str(WEIGHT.relative_to(ROOT)),
            "weight_sha256": WEIGHT_SHA, "label_schema_version": checkpoint["schema"]["version"],
            "names": self.names, "colors_RGB": self.colors.tolist(), "precision": "fp32", "backend": "torch",
            "device": "cuda:0", "fused": False, "postprocess": postprocess,
            "model_ms_scope": "forward plus raw D2H" if postprocess == "opencv" else "forward only; mask D2H in postprocess", "strict_state_items": 364, "quality_accepted": False,
            "static5_language_limit": "只称静态实体，不能据此补造椅子/纸箱名称"}
        self.load_ms = (time.perf_counter()-started)*1000

    @torch.inference_mode()
    def infer(self, bgr):
        torch.cuda.synchronize()
        start = time.perf_counter()
        array, tx = prepare(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        prepared = time.perf_counter()
        tensor = torch.from_numpy(array).to("cuda:0")
        torch.cuda.synchronize()
        copied = time.perf_counter()
        raw = self.model(tensor)
        if self.postprocess == "opencv":
            raw = raw.cpu().numpy()
        torch.cuda.synchronize()
        forwarded = time.perf_counter()
        if self.postprocess == "cuda":
            from e10_cuda_restore_v1 import cuda_restore
            mask = cuda_restore(raw, tx)
        else:
            mask = restore(raw, tx)
        if mask.shape != bgr.shape[:2] or mask.dtype != np.uint8 or np.any(mask > 9):
            raise RuntimeError("E输出不是原图坐标二维十类mask")
        ended = time.perf_counter()
        tx = {**tx, "original_hw": tx["reference_hw"], "resized_hw": tx["valid_hw"],
              "original_to_tensor": tx["reference_to_input"]}
        return mask, {"preprocess_ms": (prepared-start)*1000, "copy_normalize_ms": (copied-prepared)*1000,
            "model_ms": (forwarded-copied)*1000, "postprocess_ms": (ended-forwarded)*1000,
            "pipeline_ms": (ended-start)*1000, "forward_restore_ms": (ended-copied)*1000}, tx


def decoder_timestamp(cap, previous):
    value = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
    valid = math.isfinite(value) and value >= 0 and (previous is None or value > previous)
    return {"source_pts_seconds": value if valid else None,
        "source_pts_raw_seconds": value if math.isfinite(value) else None,
        "source_pts_valid": valid, "source_pts_source": "OpenCV_"+(cap.getBackendName() if hasattr(cap, "getBackendName") else "decoder")+"_CAP_PROP_POS_MSEC_after_read" if valid else None,
        "source_time_domain": "media_presentation", "is_exposure_time": False,
        "decoder_frame_index_reported": max(0, round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1)}


from perception_result_v1 import result_record


def image_profile(args):
    validate_options(args)
    from runtime import imread
    from video import annotate
    target = args.out or ROOT / "results" / time.strftime("e10_image_%Y%m%d_%H%M%S")
    target.mkdir(parents=True, exist_ok=False)
    model = Semantic10E()
    image = imread(args.source)
    received = time.monotonic_ns()
    mask, timing, tx = model.infer(image)
    completed = time.monotonic_ns()
    imwrite(target / "mask.png", mask)
    shown = overlay(image, mask, colors=model.colors)
    shown = annotate(shown, [model.label, "5=静态实体；不是椅子/纸箱命名", "深度/距离/通行不可用"])
    imwrite(target / "overlay.jpg", shown)
    source = {"source_id": sha(args.source)[:16], "path": str(args.source.resolve()), "kind": "local_image", "sha256": sha(args.source)}
    record = result_record(model, source, target.name+"_"+uuid.uuid4().hex[:8], 0, received, completed,
        {"source_pts_seconds": None, "source_pts_source": None, "source_pts_valid": False, "source_time_domain": None,
         "is_exposure_time": False, "reason": "静态文件没有媒体PTS或已校准曝光时间"}, timing, tx, mask, "mask.png", mask_file_sha256=sha(target / "mask.png"))
    (target / "perception_result.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    (target / "measurement.json").write_text(json.dumps({"model": model.info, "load_ms": model.load_ms,
        "timing": timing, "new_training_steps": 0}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(target / "overlay.jpg", flush=True)
    if args.show:
        cv2.imshow("e10-dev", shown)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
