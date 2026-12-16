"""已锁单椅的后面与后方横断原Z16证据；无原回波不生成后界。"""

import math

import numpy as np


class RearEvidence:
    def __init__(self):
        self.reset()

    def reset(self):
        self.identity = None
        self.bands = []
        self.cross = {}
        self.floor = {}
        self.recent = []
        self.fixed_plane = None

    def _accumulate(self, record, *, plane, x0, x1, ground_y_task, now_s):
        if now_s >= record['valid_until_s']:
            return
        points = record['points']
        depth = record['depth']
        camera = record['camera']
        possible = ((points[:, 2]-plane)*(camera[2]-plane) < 0)
        candidate = points[possible]
        candidate_depth = depth[possible]
        dz = candidate[:, 2]-camera[2]
        factor = np.zeros(len(dz), dtype=float)
        usable = np.abs(dz) > 1e-6
        factor[usable] = (plane-camera[2])/dz[usable]
        dp = factor*candidate_depth
        crossing = usable & (dp > .1) & (dp < candidate_depth-.01)
        cross_x = camera[0] + factor*(candidate[:, 0]-camera[0])
        cross_y = (camera[1] + factor*(candidate[:, 1]-camera[1]) -
                   ground_y_task)
        lateral = ((cross_x-x0)/(x1-x0)*15).astype(int)
        heights = np.floor(cross_y/.125).astype(int)
        support = (crossing & (cross_x >= x0) & (cross_x < x1) &
                   (lateral >= 0) & (lateral < 15) &
                   (cross_y >= 0) & (cross_y <= 1.78) &
                   (heights >= 0) & (heights < 15))
        for index in np.unique(heights[support]*15+lateral[support]):
            self.cross[int(index//15), int(index%15)] = (
                record['valid_until_s'], record['frame_id'], record['raw_sha256'])
        height = points[:, 1]-ground_y_task
        floor_support = ((height >= -.04) & (height <= .04) &
                         (points[:, 2] >= plane-.0625) &
                         (points[:, 2] <= plane+.0625) &
                         (points[:, 0] >= x0) & (points[:, 0] < x1))
        floor_x = ((points[:, 0]-x0)/(x1-x0)*15).astype(int)
        for value in np.unique(floor_x[floor_support & (floor_x >= 0) &
                                              (floor_x < 15)]):
            self.floor[int(value)] = (record['valid_until_s'],
                                      record['frame_id'], record['raw_sha256'])
        slab = ((np.abs(points[:, 2]-plane) <= .0625) &
                (points[:, 0] >= x0) & (points[:, 0] < x1))
        slab_x = np.floor((points[:, 0]-x0)/(x1-x0)*15).astype(int)
        slab_height = np.floor(height/.125).astype(int)
        intruding = slab & (height >= .06) & (height <= 1.78)
        for h, x in zip(slab_height[intruding], slab_x[intruding]):
            if 0 <= h < 15 and 0 <= x < 15:
                self.cross.pop((int(h), int(x)), None)
        for x in slab_x[slab & (height < -.08)]:
            if 0 <= x < 15:
                self.floor.pop(int(x), None)

    def update(self, *, frame, depth_to_task, obstacle_id, obstacle_bounds, scene,
               reference_epoch, observed_s, raw_sha256,
               ground_y_task=0., cell_m=.125):
        identity = (frame.session_id, scene['id'], obstacle_id, reference_epoch,
                    frame.calibration.get('device_serial'))
        if self.identity != identity:
            self.reset()
            self.identity = identity
        if not 0 < observed_s < scene['valid_until_s']:
            return None
        raw = np.asarray(frame.depth)
        transform = np.asarray(depth_to_task, dtype=float)
        intr = frame.calibration['depth']
        scale = frame.calibration['depth_scale_m']
        if (raw.dtype != np.uint16 or raw.ndim != 2 or
                transform.shape != (4, 4) or not np.isfinite(transform).all() or
                not 0 < scale < .02):
            return None
        yy, xx = np.nonzero((raw > 0) & (raw < 65535))
        z = raw[yy, xx].astype(float)*scale
        valid = (z > .1) & (z < 8.)
        yy, xx, z = yy[valid], xx[valid], z[valid]
        if len(z) < 1000:
            return None
        camera = np.column_stack(((xx-intr['cx'])*z/intr['fx'],
                                  (yy-intr['cy'])*z/intr['fy'], z))
        points = camera @ transform[:3, :3].T + transform[:3, 3]
        expiry = min(observed_s+10., scene['valid_until_s'])
        self.recent.append({'points': points.astype(np.float32),
            'depth': z.astype(np.float32), 'camera': transform[:3, 3].copy(),
            'frame_id': frame.frame_id, 'raw_sha256': raw_sha256,
            'valid_until_s': expiry})
        self.recent = [record for record in self.recent
                       if observed_s < record['valid_until_s']]
        self.recent = self.recent[-10:]  # 更早视角不被伪续；不足则保持未知。
        height = points[:, 1] - ground_y_task
        x0, x1, z0, z1 = obstacle_bounds
        roi = ((points[:, 0] >= x0-cell_m) & (points[:, 0] <= x1+cell_m) &
               (points[:, 2] >= z1-.4) & (points[:, 2] <= z1+cell_m) &
               (height >= .05) & (height <= 1.3))
        candidate = points[roi]
        band = None
        if len(candidate) >= 100:
            z_bins = np.floor(candidate[:, 2]/.02).astype(int)
            for number in sorted(np.unique(z_bins), reverse=True):
                layer = candidate[z_bins == number]
                if (len(layer) >= 100 and
                        np.ptp(layer[:, 0]) >= .7*(x1-x0) and
                        np.ptp(layer[:, 1]) >= .25):
                    band = {'rear_z_upper_m': float(layer[:, 2].max()),
                            'frame_id': frame.frame_id,
                            'depth_frame_id': frame.depth_frame_id,
                            'raw_sha256': raw_sha256,
                            'observed_s': observed_s,
                            'valid_until_s': min(observed_s+10.,
                                                 scene['valid_until_s']),
                            'camera_z_m': float(transform[2, 3]),
                            'x_span_m': float(np.ptp(layer[:, 0])),
                            'y_span_m': float(np.ptp(layer[:, 1]))}
                    break
        if band is not None and band['camera_z_m'] > band['rear_z_upper_m'] + .05:
            self.bands.append(band)
        self.bands = [row for row in self.bands
                      if observed_s < row['valid_until_s']]
        independent = [a for a in self.bands if any(
            b['frame_id'] != a['frame_id'] and
            abs(b['camera_z_m']-a['camera_z_m']) >= .08 and
            abs(b['rear_z_upper_m']-a['rear_z_upper_m']) <= .06
            for b in self.bands)]
        if not independent:
            return {'status': 'rear_surface_candidate', 'bands': len(self.bands)}
        if self.fixed_plane is None:
            rear_upper = max(row['rear_z_upper_m'] for row in independent) + .02
            plane = rear_upper + cell_m
            self.fixed_plane = rear_upper, plane, x0, x1
            for record in self.recent:
                self._accumulate(record, plane=plane, x0=x0, x1=x1,
                                 ground_y_task=ground_y_task, now_s=observed_s)
        else:
            rear_upper, plane, x0, x1 = self.fixed_plane
            self._accumulate(self.recent[-1], plane=plane, x0=x0, x1=x1,
                             ground_y_task=ground_y_task, now_s=observed_s)
        self.cross = {key: value for key, value in self.cross.items()
                      if observed_s < value[0]}
        self.floor = {key: value for key, value in self.floor.items()
                      if observed_s < value[0]}
        if len(self.cross) == 225 and len(self.floor) == 15:
            sources = sorted({value[1] for value in self.cross.values()} |
                             {value[1] for value in self.floor.values()})
            return {'status': 'rear_and_cross_section_observed',
                'rear_z_upper_m': rear_upper,
                'rear_source_frame_ids': sorted({v['frame_id'] for v in independent}),
                'rear_raw_sha256': sorted({v['raw_sha256'] for v in independent}),
                'cross_source_frame_ids': sources,
                'cross_raw_sha256': sorted({v[2] for v in self.cross.values()} |
                                            {v[2] for v in self.floor.values()}),
                'cross_bins': len(self.cross), 'floor_bins': len(self.floor),
                'valid_until_s': min([v['valid_until_s'] for v in independent] +
                    [v[0] for v in self.cross.values()] +
                    [v[0] for v in self.floor.values()]),
                'plane_z_m': plane}
        return {'status': 'rear_partial', 'rear_z_upper_m': rear_upper,
            'cross_bins': len(self.cross), 'floor_bins': len(self.floor)}
