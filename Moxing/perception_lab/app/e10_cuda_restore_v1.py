"""唯一CUDA恢复候选：两次连续FP32双线性与原pad裁切，最后才argmax。"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def cuda_restore(raw, tx, retain_logits=False):
    if raw.ndim != 4 or tuple(raw.shape[:2]) != (1, 10) or raw.dtype != torch.float32:
        raise ValueError("CUDA候选只接受1x10连续FP32 logits")
    if not bool(torch.isfinite(raw).all()):
        raise ValueError("原始logits非有限")
    ih, iw = tx["tensor_hw"]
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    full = F.interpolate(raw, size=(ih, iw), mode="bilinear", align_corners=False)
    full = full[:, :, top:top+nh, left:left+nw]
    full = F.interpolate(full, size=tx["reference_hw"], mode="bilinear", align_corners=False)
    if not bool(torch.isfinite(full).all()):
        raise ValueError("CUDA原图连续logits非有限")
    mask = full.argmax(1)[0].to(torch.uint8).cpu().numpy()
    return (mask, full) if retain_logits else mask


def reference_with_logits(raw, tx):
    # 检查器保留最终连续数组；与原OpenCV恢复相同，不增加第二个候选。
    values = raw.detach().cpu().numpy()
    if values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("OpenCV参考输入无效")
    ih, iw = tx["tensor_hw"]
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    full = cv2.resize(values[0].transpose(1, 2, 0), (iw, ih), interpolation=cv2.INTER_LINEAR)
    if not np.isfinite(full).all():
        raise ValueError("参考第一次恢复非有限")
    full = cv2.resize(full[top:top+nh, left:left+nw], tuple(reversed(tx["reference_hw"])), interpolation=cv2.INTER_LINEAR)
    if not np.isfinite(full).all():
        raise ValueError("参考原图logits非有限")
    return full.argmax(2).astype(np.uint8), full
