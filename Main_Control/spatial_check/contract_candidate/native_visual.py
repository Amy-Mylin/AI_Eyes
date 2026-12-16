"""本轮候选的同数学彩深投影，缺原生库时保留原NumPy实现。"""
import ctypes
from pathlib import Path

import numpy as np

from navigation import VisualMap, _calibration


class NativeVisualMap(VisualMap):
    def __init__(self, max_features=1600, library=None):
        super().__init__(max_features)
        self.backend = 'numpy'
        self.native = None
        path = Path(library) if library else Path(__file__).with_name('librgb_projection.so')
        if not path.is_file():
            return
        self.library = ctypes.CDLL(str(path))
        project = self.library.project_z16
        array = np.ctypeslib.ndpointer
        project.argtypes = [array(np.uint16, ndim=2, flags='C_CONTIGUOUS'),
            ctypes.c_int, ctypes.c_int, array(np.float32, ndim=2, flags='C_CONTIGUOUS'),
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
            *[array(np.float64, flags='C_CONTIGUOUS')]*4]
        project.restype = None
        self.native = project
        self.backend = 'native_exact_projection'

    def project_depth(self, frame):
        if self.native is None:
            return super().project_depth(frame)
        depth_k, colour_k, rotation, translation, scale = _calibration(frame)
        raw = np.ascontiguousarray(frame.depth)
        result = np.zeros(frame.rgb.shape[:2], dtype=np.float32)
        self.native(raw, *raw.shape, result, *result.shape, scale,
            *[np.ascontiguousarray(value, dtype=np.float64)
              for value in (depth_k, colour_k, rotation, translation)])
        return result
