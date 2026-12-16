"""镜头视角变化与停稳门；只撤旧依据，不估计世界坐标。"""

import math
from itertools import combinations

import cv2
import numpy as np


class ViewStability:
    """在160×120灰度图上检查相邻帧和上一稳定视角的平移。"""

    SETTLE_FRAMES = 8  # 本阶段连续静止开发门，仍需佩戴场景验证。

    def __init__(self):
        self.clear()

    def clear(self):
        self.previous = None
        self.anchor = None
        self.moving = False
        self.stable_count = 0

    def _unreliable(self):
        changed = not self.moving
        self.previous = None
        self.anchor = None
        self.moving = True
        self.stable_count = 0
        return dict(moving=True, changed=changed, settled=False,
                    associationReliable=False)

    @staticmethod
    def _compare(a, b):
        shift, response = cv2.phaseCorrelate(a, b)
        values = (shift[0], shift[1], response)
        if not all(math.isfinite(value) for value in values) or response < .15:
            return None
        return shift

    @classmethod
    def _tile_shifts(cls, a, b):
        return [tile for y in (0, 60) for x in (0, 80)
                if (tile := cls._compare(a[y:y + 60, x:x + 80],
                                         b[y:y + 60, x:x + 80])) is not None]

    @classmethod
    def _coherent_shift(cls, a, b, shift, *, cumulative):
        # 分区只核镜头整体平移；局部人/箱移动不能凭全图相关峰改变视角。
        tolerance = max(.75, .2 * math.hypot(*shift)) if cumulative else .75
        return sum(math.dist(tile, shift) <= tolerance
                   for tile in cls._tile_shifts(a, b)) >= 3

    @classmethod
    def _incoherent_local_change(cls, a, b):
        tiles = cls._tile_shifts(a, b)
        if len(tiles) < 3:
            return False
        return not any(all(math.dist(left, right) <= 1.5
                           for left, right in combinations(group, 2))
                       for group in combinations(tiles, 3))

    def observe(self, color_bgr):
        if (not isinstance(color_bgr, np.ndarray) or color_bgr.ndim != 3
                or color_bgr.shape[2] != 3 or color_bgr.shape[0] < 2
                or color_bgr.shape[1] < 2 or not np.isfinite(color_bgr).all()):
            return self._unreliable()
        try:
            gray = cv2.resize(cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY),
                              (160, 120)).astype('float32')
        except cv2.error:
            return self._unreliable()
        if float(gray.std()) < 1:
            return self._unreliable()
        if self.previous is None:
            self.previous = self.anchor = gray
            return dict(moving=self.moving, changed=False, settled=False,
                        associationReliable=False)
        adjacent = self._compare(self.previous, gray)
        cumulative = self._compare(self.anchor, gray)
        if adjacent is None:
            return self._unreliable()
        adjacent_magnitude = math.hypot(*adjacent)
        if cumulative is None:
            if (adjacent_magnitude <= .25
                    and self._incoherent_local_change(self.anchor, gray)):
                # 相邻帧仍稳、旧锚点仅局部物体变化时重建图像锚点。
                self.anchor = gray
                cumulative = (0.0, 0.0)
            else:
                return self._unreliable()
        changed_view = (adjacent_magnitude > .75
                        and self._coherent_shift(self.previous, gray, adjacent,
                                                 cumulative=False))
        if not changed_view and math.hypot(*cumulative) > 5:
            changed_view = self._coherent_shift(self.anchor, gray, cumulative,
                                                cumulative=True)
        self.previous = gray
        if not self.moving and changed_view:
            self.moving = True
            self.stable_count = 0
            return dict(moving=True, changed=True, settled=False,
                        associationReliable=True)
        if self.moving:
            self.stable_count = self.stable_count + 1 if adjacent_magnitude <= .25 else 0
            if self.stable_count >= self.SETTLE_FRAMES:
                self.moving = False
                self.anchor = gray
                self.stable_count = 0
                return dict(moving=False, changed=False, settled=True,
                            associationReliable=True)
            return dict(moving=True, changed=False, settled=False,
                        associationReliable=True)
        return dict(moving=False, changed=False, settled=False,
                    associationReliable=True)
