"""候选专用原深度射线计数出口；只替换私有check模块的同签名函数。"""

import ctypes
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np


def moving_scope_reader(spec, base, *, input_reader):
    """只对由当前深度光心平移的私有查询窗借用原check完整输入门。"""
    scope = spec.get('scope') or {}
    query = scope.get('moving_query')
    if query is None:
        return input_reader(spec, base)
    if not isinstance(query, dict):
        raise ValueError('随动查询窗来源格式无效')
    base_scope = query.get('base_scope')
    matrix = np.asarray((spec.get('camera_to_world') or {}).get('matrix'), dtype=float)
    if (query.get('mode') != 'fixed_ground_translation_only' or
            not isinstance(base_scope, dict) or matrix.shape != (4, 4) or
            not np.isfinite(matrix).all() or
            not isinstance(query.get('source'), str) or not query['source']):
        raise ValueError('随动地面查询窗缺当前深度光心来源')
    x, z = float(matrix[0, 3]), float(matrix[2, 3])
    expected = {'left_m': base_scope['left_m'] + x,
                'right_m': base_scope['right_m'] + x,
                'near_m': base_scope['near_m'] + z,
                'far_m': base_scope['far_m'] + z}
    if (not isinstance(query.get('camera_foot_xz_m'), list) or
            len(query['camera_foot_xz_m']) != 2 or
            abs(query['camera_foot_xz_m'][0] - x) > 1e-6 or
            abs(query['camera_foot_xz_m'][1] - z) > 1e-6 or
            any(abs(scope[name] - value) > 1e-6 for name, value in expected.items()) or
            any(scope.get(name) != base_scope.get(name) for name in
                ('cell_m', 'measurement_height_m', 'cell_source'))):
        raise ValueError('随动查询窗与当前原深度位姿不一致')
    old = dict(spec, scope=base_scope)
    raw, scale, intr, pose, _, body, path = input_reader(old, base)
    return raw, scale, intr, pose, scope, body, path


def make_counter(shared_library, workers):
    path = Path(shared_library).resolve()
    if not path.is_file() or not isinstance(workers, int) or isinstance(workers, bool) or not 1 <= workers <= 4:
        raise ValueError('本地射线库或工作线程数无效')
    native = ctypes.CDLL(str(path))
    fn = native.count_rays
    source = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS')
    target = np.ctypeslib.ndpointer(dtype=np.int32, ndim=4, flags='C_CONTIGUOUS')
    fn.argtypes = [source, source, source, ctypes.c_size_t,
                   *([ctypes.c_double] * 7), *([ctypes.c_int] * 4), target]
    fn.restype = None

    def count_free_rays(x, y, z, valid, pose, intr, scope, height, rows, cols):
        cell = float(scope['cell_m'])
        levels = math.ceil(height / cell)
        rays = np.zeros((levels, rows, cols, 3), dtype=np.int32)
        xyz = [np.ascontiguousarray(item, dtype=np.float64) for item in (x, y, z)]
        if len(x) != len(y) or len(y) != len(z) or np.count_nonzero(valid) != len(z):
            raise ValueError('原反投影点与有效像素数不一致')
        fn(*xyz, len(z), *pose[:3, 3], scope['left_m'], scope['near_m'],
           cell, height, levels, rows, cols, workers, rays)
        return rays

    return count_free_rays


def private_inspector(shared_library=None, workers=2, *, channels_only=False):
    """从原check.py载入独立模块；正式模块的全局函数和服务不受影响。"""
    if shared_library is None:
        adjacent = Path(__file__).with_name('libconnected_bypass_rays.so')
        if not adjacent.is_file():
            from check import inspect, count_free_rays, read_input
            if channels_only:
                from connected_bypass_channels import inspect_channels
                return (lambda spec, base: inspect_channels(
                    spec, base, ray_counter=count_free_rays, array_channels=True,
                    input_reader=lambda s, b: moving_scope_reader(
                        s, b, input_reader=read_input)),
                        'python_original_channels')
            return inspect, 'python_original'
        shared_library = adjacent
    path = Path(__file__).with_name('check.py')
    spec = importlib.util.spec_from_file_location('_eyes_connected_bypass_private_check', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.count_free_rays = make_counter(shared_library, workers)
    if channels_only:
        from connected_bypass_channels import inspect_channels
        return (lambda spec, base: inspect_channels(
            spec, base, ray_counter=module.count_free_rays,
            input_reader=lambda s, b: moving_scope_reader(
                s, b, input_reader=module.read_input),
            array_channels=True),
            f'native_rays_{workers}workers_channels')
    return module.inspect, f'native_rays_{workers}workers'
