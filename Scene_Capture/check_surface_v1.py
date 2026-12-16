"""三态与冻结边界逻辑检查；合成输入仅验证内核，不作为真实验收。"""
import numpy as np
from surface_v1 import SurfaceV1

c = np.zeros((2, 2, 3), np.uint8)
f = SurfaceV1((2, 2))
near = np.ones((2, 2), np.float32)
far = near * 2
empty = near * 0
f.update(near, c, frame_id=1, timestamp_s=1, raw_timestamp_ms=1000)
u = f.update(empty, c, frame_id=2, timestamp_s=1.3, raw_timestamp_ms=1300)
assert not u.current.any() and u.historical_unknown.all() and not u.cleared.any()
u = f.update(far, c, frame_id=3, timestamp_s=1.6, raw_timestamp_ms=1600)
assert not u.cleared.any()
u = f.update(far, c, frame_id=4, timestamp_s=1.9, raw_timestamp_ms=1900)
assert not u.cleared.any()
u = f.update(far, c, frame_id=5, timestamp_s=2.2, raw_timestamp_ms=2200)
assert u.cleared.all() and u.current.all() and not u.historical_unknown.any()
assert all(e['old_depth_m'] == 1 and e['new_depth_m'] == 2 and e['old_frame_id'] == 1 for e in u.clear_events)
assert all(e['old_raw_depth_timestamp_ms'] == 1000 and e['confirm_raw_depth_timestamp_ms'] == 2200 for e in u.clear_events)
u = f.update(empty, c, frame_id=6, timestamp_s=2.5, raw_timestamp_ms=2500)
assert u.historical_unknown.all() and not u.cleared.any() and len(f.events) == 4
u = f.update(near, c, frame_id=7, timestamp_s=2.8, raw_timestamp_ms=2800)
assert not u.current.any() and not u.cleared.any()
f.update(near, c, frame_id=8, timestamp_s=3.1, raw_timestamp_ms=3100)
u = f.update(near, c, frame_id=9, timestamp_s=3.4, raw_timestamp_ms=3400)
assert not u.cleared.any() and u.current.all()
u = f.update(far, c, frame_id=10, timestamp_s=4.7, raw_timestamp_ms=4700)
assert not u.cleared.any()  # 长间隔不能延续旧确认票数
u = f.freeze()
assert not u.current.any() and u.historical_unknown.all()
u = f.update(far, c, frame_id=11, timestamp_s=5.0, pose_valid=False)
assert not u.current.any() and not u.cleared.any()
epoch = f.epoch
f.reset()
assert f.epoch == epoch + 1 and not f.surface.any() and not f.events
u = f.update(far, c, frame_id=12, timestamp_s=5.3, raw_timestamp_ms=5300)
assert u.current.all() and not u.cleared.any()
duplicate = f.update(near, c, frame_id=12, timestamp_s=5.3)
assert duplicate.reason == 'non_monotonic_time_or_frame' and not duplicate.current.any()
assert np.all(f.surface == far)
bad_time = f.update(near, c, frame_id=13, timestamp_s=float('nan'))
assert bad_time.reason == 'invalid_time_or_frame' and np.all(f.surface == far)
raw_replay = f.update(near, c, frame_id=13, timestamp_s=5.6, raw_timestamp_ms=5300)
assert raw_replay.reason == 'non_monotonic_raw_timestamp' and np.all(f.surface == far)
bad_raw = f.update(near, c, frame_id=14, timestamp_s=5.9, raw_timestamp_ms=float('nan'))
assert bad_raw.reason == 'invalid_raw_timestamp' and np.all(f.surface == far)
# 确认后的背景变近，但仍落在stable容差：当前清空上界必须随本帧收缩。
h = SurfaceV1((2, 2))
for i, z0 in enumerate((1, 2, 2, 2), 1):
    h.update(np.full((2, 2), z0, np.float32), c, frame_id=i, timestamp_s=i*.2, raw_timestamp_ms=i*200)
old_end = h.current_clear_end_m.copy()
h.update(np.full((2, 2), 1.94, np.float32), c, frame_id=5, timestamp_s=1.0, raw_timestamp_ms=1000)
assert np.all(h.current_clear_end_m < old_end) and np.all(h.current_clear_end_m < 1.94)
# 原时间缺失时仍可观察新表面，但不能累计清空三票。
i = SurfaceV1((2, 2))
i.update(near, c, frame_id=1, timestamp_s=1, raw_timestamp_ms=1000)
for fid in (2, 3, 4):
    v = i.update(far, c, frame_id=fid, timestamp_s=1+fid*.2)
assert not v.cleared.any() and not i.events
g = SurfaceV1((8, 8))
cc = np.zeros((8, 8, 3), np.uint8)
for i in range(3):
    g.update(np.full((8, 8), 2, np.float32), cc, frame_id=i+1, timestamp_s=i*.2+1)
lag = g.update(np.full((8, 8), 1, np.float32), cc, frame_id=4, timestamp_s=1.6)
assert not lag.current.any() and lag.historical_unknown.all() and not lag.cleared.any()
print('surface_v1 synthetic checks passed: unknown, confirmed interval, reoccupation, gap, freeze, reset')
