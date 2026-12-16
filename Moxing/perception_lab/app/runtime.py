"""同一全视场变换、模型常驻与原图坐标输出；不推断距离或通行。"""
import os
import sys
import time
import importlib.metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
import torch
import torch.nn.functional as F

cv2.setNumThreads(2)
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = True

CITY_NAMES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
              "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
              "truck", "bus", "train", "motorcycle", "bicycle"]
CITY_COLORS = np.array([[128,64,128],[244,35,232],[70,70,70],[102,102,156],
                        [190,153,153],[153,153,153],[250,170,30],[220,220,0],
                        [107,142,35],[152,251,152],[70,130,180],[220,20,60],
                        [255,0,0],[0,0,142],[0,0,70],[0,60,100],[0,80,100],
                        [0,0,230],[119,11,32]], dtype=np.uint8)


def imread(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片: {path}")
    return image


def imwrite(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"无法保存图片: {path}")
    encoded.tofile(str(path))


class Segmentor:
    def __init__(self, model="yolo", size=960, precision="fp16", backend="torch"):
        started = time.perf_counter()
        self.name, self.size, self.precision, self.backend = model, size, precision, backend
        self.label = ("YOLO26n-sem / ultralytics "+importlib.metadata.version("ultralytics")
                      if model=="yolo" else "PIDNet-S / source 4c158cf")
        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        self.device = "cuda:0"
        if not torch.cuda.is_available():
            raise RuntimeError("本配置需要已验证可运行算子的CUDA GPU")
        if backend == "torch":
            if model == "yolo":
                from ultralytics import YOLO
                wrapper = YOLO(str(ROOT / "models/yolo26n-sem.pt"), task="semantic")
                if wrapper.task != "semantic":
                    raise RuntimeError(f"实际任务错误: {wrapper.task}")
                self.model = wrapper.model.eval().float().fuse(verbose=False)
                self.info = {"task": wrapper.task, "class": type(self.model).__name__,
                             "head": type(self.model.model[-1]).__name__,
                             "names": self.model.names}
            elif model == "pidnet":
                sys.path.insert(0, str(ROOT / "third_party/PIDNet"))
                from models.pidnet import get_pred_model
                self.model = get_pred_model("pidnet-s", 19).eval()
                checkpoint = torch.load(ROOT / "models/PIDNet_S_Cityscapes_val.pt",
                                        map_location="cpu", weights_only=True)
                checkpoint = checkpoint.get("state_dict", checkpoint)
                expected = self.model.state_dict()
                converted = {}
                for key, value in checkpoint.items():
                    # 作者权重常带model.前缀；必须覆盖全部推理参数，拒绝随机缺项。
                    target = key[6:] if key.startswith("model.") else key
                    if target in expected and value.shape == expected[target].shape:
                        converted[target] = value
                missing = set(expected) - set(converted)
                if missing:
                    raise RuntimeError(f"PIDNet权重不完整: {sorted(missing)[:12]}")
                self.model.load_state_dict(converted, strict=True)
                self.info = {"task": "semantic", "class": "PIDNet-S", "loaded_keys": len(converted),
                             "extra_training_keys": len(checkpoint) - len(converted)}
            else:
                raise ValueError(model)
            self.model.to(self.device, dtype=self.dtype)
            self.info["parameters"] = sum(p.numel() for p in self.model.parameters())
        elif backend == "ort":
            import onnxruntime as ort
            ort.preload_dlls()
            options = ort.SessionOptions()
            options.enable_profiling = os.environ.get("LAB_ORT_PROFILE") == "1"
            options.profile_file_prefix = str(ROOT / "results/ort_profile")
            options.intra_op_num_threads = 4
            path = ROOT / f"models/{model}_{size}_{precision}.onnx"
            self.session = ort.InferenceSession(str(path), sess_options=options,
                                                providers=["CUDAExecutionProvider"])
            if self.session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("ORT没有启用CUDA，拒绝静默CPU回退")
            self.info = {"providers": self.session.get_providers(), "model_file": str(path)}
        else:
            raise ValueError(backend)
        torch.cuda.synchronize()
        self.info["label"] = self.label
        self.load_ms = (time.perf_counter() - started) * 1000

    def finish_profile(self):
        if self.backend == "ort" and os.environ.get("LAB_ORT_PROFILE") == "1":
            return self.session.end_profiling()
        return None

    def prepare(self, bgr):
        h, w = bgr.shape[:2]
        scale = self.size / max(h, w)
        nh, nw = round(h * scale), round(w * scale)
        ph, pw = (nh + 31) // 32 * 32, (nw + 31) // 32 * 32
        top, left = (ph - nh) // 2, (pw - nw) // 2
        rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR),
                           cv2.COLOR_BGR2RGB)
        rgb = cv2.copyMakeBorder(rgb, top, ph-nh-top, left, pw-nw-left,
                                 cv2.BORDER_CONSTANT, value=(114,114,114))
        array = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        transform = {"original_hw": [h,w], "resized_hw": [nh,nw], "tensor_hw": [ph,pw],
                     "pad_top_left": [top,left], "original_to_tensor":
                     [[nw/w,0,left],[0,nh/h,top],[0,0,1]]}
        return array, transform

    @torch.inference_mode()
    def infer(self, bgr):
        torch.cuda.synchronize()
        start = time.perf_counter()
        array, tx = self.prepare(bgr)
        prep_done = time.perf_counter()
        tensor = torch.from_numpy(array).to(self.device, dtype=self.dtype).div_(255)
        if self.name == "pidnet":
            mean = tensor.new_tensor([0.485,0.456,0.406])[None,:,None,None]
            std = tensor.new_tensor([0.229,0.224,0.225])[None,:,None,None]
            tensor.sub_(mean).div_(std)
        torch.cuda.synchronize()
        copy_done = time.perf_counter()
        if self.backend == "torch":
            logits = self.model(tensor)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
        else:
            # 输入/输出都绑定GPU张量，避免每帧把logits复制到CPU。
            expected = self.session.get_inputs()[0].shape
            if list(tensor.shape) != expected:
                raise ValueError(f"当前ONNX固定输入{expected}，本图变换后{list(tensor.shape)}；请使用torch后端保留完整画幅")
            shape = self.session.get_outputs()[0].shape
            output = torch.empty(shape, device=self.device, dtype=self.dtype)
            binding = self.session.io_binding()
            element = np.float16 if self.dtype == torch.float16 else np.float32
            binding.bind_input(self.session.get_inputs()[0].name, "cuda", 0, element,
                               tuple(tensor.shape), tensor.data_ptr())
            binding.bind_output(self.session.get_outputs()[0].name, "cuda", 0, element,
                                tuple(output.shape), output.data_ptr())
            self.session.run_with_iobinding(binding)
            logits = output
        if logits.ndim != 4 or logits.shape[1] != 19:
            raise RuntimeError(f"不是19类语义logits: {logits.shape}")
        torch.cuda.synchronize()
        model_done = time.perf_counter()
        # 先恢复到输入画布、去除补边，再在原图坐标内比较连续logits。
        logits = F.interpolate(logits, size=tx["tensor_hw"], mode="bilinear", align_corners=False)
        top, left = tx["pad_top_left"]
        nh, nw = tx["resized_hw"]
        logits = logits[:, :, top:top+nh, left:left+nw]
        logits = F.interpolate(logits, size=tx["original_hw"], mode="bilinear", align_corners=False)
        mask = logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
        torch.cuda.synchronize()
        end = time.perf_counter()
        timings = {"preprocess_ms": (prep_done-start)*1000,
                   "copy_normalize_ms": (copy_done-prep_done)*1000,
                   "model_ms": (model_done-copy_done)*1000,
                   "postprocess_ms": (end-model_done)*1000,
                   "pipeline_ms": (end-start)*1000}
        return mask, timings, tx


def overlay(image, mask, colors=None):
    # 新候选显式传入自己的RGB色表；旧默认仍使用Cityscapes。
    color = (CITY_COLORS if colors is None else colors)[mask][:,:,::-1]
    return cv2.addWeighted(image, 0.5, color, 0.5, 0)
