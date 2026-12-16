"""合并房间已确认分段时保留根段细节，其他分段补足未覆盖表面。"""
import numpy as np
from scipy.spatial import cKDTree


def merge_surfaces(parts, radius=.012):
    if not parts:
        return np.empty((0,8),np.float32)
    result=parts[0].copy()
    for points in parts[1:]:
        if not len(points):continue
        if not len(result):
            result=points.copy()
            continue
        nearest,_=cKDTree(result[:,:3]).query(points[:,:3],distance_upper_bound=radius,workers=1)
        novel=points[np.isinf(nearest)]
        result=np.vstack((result,novel))
    return result
