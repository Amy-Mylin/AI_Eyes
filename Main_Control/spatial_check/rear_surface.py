"""固定机位下观察中央窗口的深度回波，仅用于解释当前画面。"""
import numpy as np


def rear_surface(raw, scale, source_ref):
    # 使用原生深度坐标。框内须有占多数、距离相近的回波才显示距离。
    roi = [312, 288, 336, 312]
    result = dict(sourceRef=source_ref, roi=roi, distanceM=None, state='unknown')
    if raw.shape != (480, 640) or not scale or not np.isfinite(scale) or scale <= 0:
        return result
    x0, y0, x1, y1 = roi
    patch = raw[y0:y1, x0:x1]
    depth = patch.astype(np.float32) * scale
    valid = depth[(patch != 65535) & (depth >= .3) & (depth <= 8)]
    if valid.size < .65 * patch.size:
        return result
    center = float(np.median(valid))
    if np.count_nonzero(np.abs(valid - center) <= .30) >= .65 * patch.size:
        result.update(distanceM=round(center, 2), state='surface')
    return result
