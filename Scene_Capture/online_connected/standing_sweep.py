"""原地水平环扫。用重叠实拍估计朝向，将各方向的实测深度放到同一观察点。"""
import math
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np


FIRST = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
VERTEX = np.dtype([('xyz', '<f4', 3), ('rgb', 'u1', 3)])


class Heading:
    def __init__(self, calibration):
        scale = 480 / calibration['width']
        self.size = (480, round(calibration['height'] * scale))
        self.focal = np.array([calibration['fx'], calibration['fy']]) * scale
        self.center = (np.array([calibration['ppx'], calibration['ppy']]) + .5) * scale - .5
        self.orb = cv2.ORB_create(750, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.anchors = {}
        self.last = None
        self.previous = None
        self.start = None

    def match(self, current, reference):
        points, desc = current
        past, old_desc, orientation = reference
        pairs = self.matcher.knnMatch(desc, old_desc, k=2)
        matches = [(a.queryIdx, a.trainIdx) for a, b in pairs if a.distance < .75*b.distance]
        if len(matches) < 15:
            return None
        i, j = np.asarray(matches).T
        p, q = points[i], past[j]
        _, mask = cv2.findHomography(p, q, cv2.RANSAC, 3., maxIters=500)
        if mask is None or mask.sum() < 15:
            return None
        p, q = p[mask.ravel() != 0], q[mask.ravel() != 0]
        def rays(pixels):
            v = np.column_stack(((pixels-self.center)/self.focal, np.ones(len(pixels))))
            return v / np.linalg.norm(v, axis=1, keepdims=True)
        a, b = rays(p), rays(q)
        u, _, vt = np.linalg.svd(b.T @ a)
        u[:, -1] *= np.linalg.det(u @ vt)
        rotation = u @ vt
        projected = a @ rotation.T
        residual = np.linalg.norm(projected[:, :2] / np.maximum(projected[:, 2:], .01) * self.focal + self.center - q, axis=1)
        keep = residual < 4.
        if keep.sum() < max(15, .55*len(p)) or np.any(np.ptp(p[keep], axis=0) < np.array(self.size)*.18):
            return None
        return orientation @ rotation

    def update(self, image, filled):
        grey = cv2.cvtColor(cv2.resize(image, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        keys, desc = self.orb.detectAndCompute(grey, None)
        if desc is None or len(keys) < 20:
            return None
        current = (np.float32([k.pt for k in keys]), desc)
        if self.last is None:
            rotation = np.eye(3)
        else:
            # 首选固定参照，避免每帧累加微小旋转误差。失跟后只从见过的方向重新匹配。
            rotation = self.match(current, self.last)
            if rotation is None and self.previous is not self.last:
                rotation = self.match(current, self.previous)
                if rotation is not None:
                    self.last = self.previous
            if rotation is None:
                candidates = []
                for ref in self.anchors.values():
                    other = self.match(current, ref)
                    if other is not None:
                        candidates.append(other)
                if not candidates or any(np.dot(candidates[0][:, 2], r[:, 2]) < .97 for r in candidates[1:]):
                    return None
                rotation = candidates[0]
        yaw = math.degrees(math.atan2(rotation[0, 2], rotation[2, 2])) % 360
        sector = int((yaw + 15) // 30) % 12
        level = abs(rotation[1, 2]) < .45
        reference = (*current, rotation)
        self.previous = reference
        if self.start is None:
            self.start = reference
        if level and sector not in self.anchors:
            self.anchors[sector] = reference
        if self.last is None or np.dot(self.last[2][:, 2], rotation[:, 2]) < .976:
            self.last = reference
        closed = False
        if len(filled) == 12 and level and min(yaw, 360-yaw) < 20:
            first_match = self.match(current, self.start)
            closed = first_match is not None and float(first_match[2, 2]) > math.cos(math.radians(12))
        return rotation, sector, level, closed


def cloud_part(frame, rotation):
    from scan_session import registered_frame
    color, depth, k = registered_frame(frame, 480)
    yy, xx = np.nonzero(depth[::4, ::4] > 0)
    if len(xx) < 100:
        return None
    x, y = xx*4, yy*4
    z = depth[y, x]
    xyz = np.column_stack(((x-k['ppx'])*z/k['fx'], (y-k['ppy'])*z/k['fy'], z))
    part = np.empty(len(z), dtype=VERTEX)
    part['xyz'] = xyz @ (FIRST @ rotation).T
    part['rgb'] = color[y, x, ::-1]
    return part


def save_cloud(folder, parts, poses, number, stamp, atomic_json):
    points = np.concatenate(list(parts.values()))
    header = ('ply\nformat binary_little_endian 1.0\nelement vertex '+str(len(points))+
              '\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    name = f'cloud-{len(parts)}.ply'
    with (folder / (name+'.partial')).open('wb') as stream:
        stream.write(header.encode('ascii'))
        stream.write(points.tobytes())
    (folder / (name+'.partial')).replace(folder / name)
    graph = dict(revision=len(parts), nodes=len(parts), frame=number, first_camera=poses[0][1], poses=poses,
                 points=len(points), cloud=name, capture_wall_s=stamp, published_wall_s=time.time())
    atomic_json(folder/'graph.json', graph)
    return graph


def run_sweep(mode, output, capture, seconds, stop):
    from scan_session import atomic_json, box_rgbd_scan, recorded_frames
    output.mkdir(parents=True, exist_ok=False)
    live = mode == 'live'
    if live:
        devices = list(Path('/dev').glob('video*'))
        if devices and subprocess.run(['fuser', *map(str, devices)], capture_output=True).returncode == 0:
            raise RuntimeError('相机正被使用，请先结束当前采集')
        box_rgbd_scan.out = output
        source = box_rgbd_scan.frames_live(output/'room_rgbd.db3', (1280, 720), 15, serial='045322072127')
    else:
        source = recorded_frames(capture, full=True, with_clock=True)
    state = dict(phase='running', source_mode=mode, folder=output.name, frames=0, tracked=0,
                 sweep_bins=[], sweep_closed=False, message='对准一处有纹理的固定物，开始原地转身')
    atomic_json(output/'progress.json', state)
    cv2.setNumThreads(2)
    parts, poses = {}, []
    heading = first_ms = graph = None
    last_write = 0.
    started = time.monotonic()
    try:
        for frame, domains in source:
            if first_ms is None:
                first_ms = frame.rgb_timestamp_ms
                heading = Heading(frame.calibration['color'])
            elapsed = time.monotonic()-started if live else (frame.rgb_timestamp_ms-first_ms)/1000
            if stop.is_set() or elapsed > seconds:
                break
            if (frame.clock != frame.depth_clock or abs(frame.rgb_timestamp_ms-frame.depth_timestamp_ms) > 40):
                continue
            result = heading.update(frame.rgb, parts)
            number = int(frame.frame_id)
            state.update(frame=number, frames=state['frames']+1, tracking=result is not None)
            changed = False
            if result is None:
                state['message'] = '当前朝向未确认，请回看刚扫过的位置'
            else:
                rotation, sector, level, closed = result
                state['tracked'] += 1
                state['sweep_closed'] = closed
                state['message'] = '继续原地转身' if level else '请平视，继续原地转身'
                if level and sector not in parts:
                    part = cloud_part(frame, rotation)
                    if part is None:
                        state['message'] = '这侧有效深度太少，请扫向墙边或桌椅'
                    else:
                        parts[sector] = part
                        pose = np.eye(4)
                        pose[:3, :3] = FIRST @ rotation
                        poses.append([number, pose.ravel().tolist()])
                        graph = save_cloud(output, parts, poses, number, frame.rgb_timestamp_ms/1000, atomic_json)
                        state['sweep_bins'] = sorted(parts)
                        changed = True
                if len(parts) == 12 and not closed:
                    state['message'] = '12个方向已扫到，请对准起始位置核对一圈'
            now = time.monotonic()
            if changed or now-last_write > .25 or state['sweep_closed']:
                cv2.imwrite(str(output/'preview-next.jpg'), cv2.resize(frame.rgb, (640, 360)))
                (output/'preview-next.jpg').replace(output/'camera.jpg')
                atomic_json(output/'progress.json', state)
                last_write = now
            if state['sweep_closed']:
                break
    finally:
        source.close()
    if graph:
        shutil.copyfile(output/graph['cloud'], output/'final.ply')
    state['phase'] = 'finished' if graph else 'error'
    state['message'] = ('一圈已确认，三维点云已保存' if state['sweep_closed'] else
                        '已保存扫到的方向，本次未确认整圈' if graph else '没有取得可建模的彩深帧')
    summary = dict(state, graph=graph, mode=mode, camera_calls=int(live), elapsed_s=time.monotonic()-started,
                   source_capture=None if live else str(capture), coordinate='single observation center')
    atomic_json(output/'summary.json', summary)
    atomic_json(output/'progress.json', state)
    return summary
