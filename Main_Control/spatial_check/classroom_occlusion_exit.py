"""85厘米两椅试验：已见遮挡表面退出的局部事实，不推导通行许可。"""

from collections import deque

import cv2
import numpy as np


AGE_NS = 500_000_000


def largest(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), 8)
    if count <= 1:
        return np.zeros_like(mask, dtype=bool), 0
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == index, int(stats[index, cv2.CC_STAT_AREA])


class OcclusionExit:
    def __init__(self, baseline, roi, session, epoch):
        self.base = baseline[roi[1]:roi[3], roi[0]:roi[2]]
        self.roi = roi
        self.session, self.epoch = session, epoch
        self.reference = np.isfinite(self.base)
        self.denominator = int(self.reference.sum())
        if self.denominator <= 0:
            raise ValueError('原ROI没有可用参考射线')
        self.history = deque(maxlen=3)
        self.footprint = None
        self.surface = None
        self.surface_sources = None
        self.risk_count = self.narrow_count = 0
        self.last_seq = self.last_observed_ns = -1
        self.b_count = 0
        self.b_start_ns = None
        self.b_last_deadline_ns = None
        self.restored_requested = False

    def update(self, mm, *, seq, observed_ns, now_ns, raw_metrics, pair,
               baseline_gap_px):
        if seq <= self.last_seq or observed_ns <= self.last_observed_ns:
            raise ValueError('重复、倒退的原帧不得续期')
        if self.last_observed_ns >= 0 and observed_ns >= self.last_observed_ns + AGE_NS:
            self.history.clear()
            self.b_count = 0
            self.b_start_ns = self.b_last_deadline_ns = None
            self.restored_requested = False
        self.last_seq, self.last_observed_ns = seq, observed_ns
        deadline = observed_ns + AGE_NS
        valid_source = now_ns < deadline
        crop = mm[self.roi[1]:self.roi[3], self.roi[0]:self.roi[2]]
        valid = (crop >= 300) & (crop <= 8000)
        near = self.reference & valid & ((self.base - crop) > 300)
        main_near, near_area = largest(near)
        near_fraction = near_area / self.denominator
        self.risk_count = self.risk_count + 1 if raw_metrics['new_near_fraction'] >= .12 else 0
        self.narrow_count = self.narrow_count + 1 if pair and pair['gap_px'] <= .65 * baseline_gap_px else 0
        confirmed_risk = self.risk_count >= 3 or self.narrow_count >= 3
        pair_matches = bool(pair and .80 * baseline_gap_px <= pair['gap_px'] <= 1.25 * baseline_gap_px)
        if self.footprint is None:
            if confirmed_risk and valid_source and near_fraction >= .04:
                self.history.append({'seq': seq, 'observed_ns': observed_ns,
                                     'deadline_ns': deadline, 'mask': main_near,
                                     'depth': crop.copy()})
                if len(self.history) == 3 and now_ns < min(x['deadline_ns'] for x in self.history):
                    overlap = self.history[0]['mask'] & self.history[1]['mask'] & self.history[2]['mask']
                    footprint, area = largest(overlap)
                    if area / self.denominator >= .04:
                        self.footprint = footprint
                        self.surface = np.median(np.stack([x['depth'] for x in self.history]), axis=0)
                        self.surface_sources = [{key: x[key] for key in ('seq', 'observed_ns', 'deadline_ns')}
                                                for x in self.history]
            else:
                self.history.clear()
        a = False
        far_fraction = residual_fraction = unknown_fraction = 0.0
        residual_component = unknown_component = 0.0
        if self.footprint is not None:
            count = int(self.footprint.sum())
            far = self.footprint & valid & (crop > self.surface + 300)
            residual = self.footprint & valid & ~far
            unknown = self.footprint & ~valid
            far_fraction = float(far.sum() / count)
            residual_fraction = float(residual.sum() / count)
            unknown_fraction = float(unknown.sum() / count)
            residual_component = largest(residual)[1] / self.denominator
            unknown_component = largest(unknown)[1] / self.denominator
            a = (valid_source and far_fraction >= .75
                 and residual_component < .04 and unknown_component < .04)
        raw_clear = (raw_metrics['new_near_fraction'] < .06
                     and raw_metrics['current_valid_fraction'] >= .75
                     and near_fraction < .04 and not confirmed_risk and pair_matches)
        b = a and raw_clear
        if b and (self.b_last_deadline_ns is None or observed_ns < self.b_last_deadline_ns):
            self.b_count += 1
            if self.b_count == 5:
                self.b_start_ns = observed_ns
        elif b:
            self.b_count = 1
            self.b_start_ns = None
        else:
            self.b_count = 0
            self.b_start_ns = None
            # 撤销后的恢复必须重新取得五帧和两秒新证据，才可再请求。
            self.restored_requested = False
        self.b_last_deadline_ns = deadline if b else None
        request = (b and self.b_start_ns is not None
                   and observed_ns - self.b_start_ns >= 2_000_000_000
                   and valid_source and not self.restored_requested)
        if request:
            self.restored_requested = True
        return {'schema': 'classroom-occlusion-exit.v1', 'session': self.session,
                'epoch': self.epoch, 'seq': seq, 'observed_ns': observed_ns,
                'evaluation_ns': now_ns, 'deadline_ns': deadline,
                'reference_pixels': self.denominator,
                'surface_sources': self.surface_sources,
                'footprint_pixels': int(self.footprint.sum()) if self.footprint is not None else 0,
                'near_component_fraction': near_fraction,
                'a_local_behind_surface_visible': a,
                'a_far_fraction': far_fraction,
                'a_old_surface_residual_fraction': residual_fraction,
                'a_unknown_fraction': unknown_fraction,
                'a_residual_component_fraction_original': residual_component,
                'a_unknown_component_fraction_original': unknown_component,
                'b_visible_gap_reappeared': b,
                'b_count': self.b_count, 'b_fifth_ticket_start_ns': self.b_start_ns,
                'b_source_span_ns': observed_ns - self.b_start_ns if self.b_start_ns is not None else None,
                'restored_semantic_request_only': request,
                'raw_metrics': raw_metrics, 'pair': pair,
                'movement_permission': False}
