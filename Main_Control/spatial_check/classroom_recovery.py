"""固定85厘米教室回放的同射线恢复票；原全ROI指标与风险门不改。"""

from collections import deque
import warnings

import cv2
import numpy as np


AGE_NS = 500_000_000


def reference_quality(baseline, roi, ten, five):
    """原10帧只分稳定/不稳；后5帧仅作整ROI独立质量报告。"""
    x0, y0, x1, y1 = roi
    base = baseline[y0:y1, x0:x1]
    reference = np.isfinite(base)
    initial = np.stack([item['mm'][y0:y1, x0:x1] for item in ten])
    follow = np.stack([item['mm'][y0:y1, x0:x1] for item in five])
    initial_valid = (initial >= 300) & (initial <= 8000)
    follow_valid = (follow >= 300) & (follow <= 8000)
    deviations = np.where(initial_valid, np.abs(initial - base), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mad = np.nanmedian(deviations, axis=0)
    stable = reference & (initial_valid.sum(axis=0) >= 6) & (mad <= 180)
    denominator = max(int(reference.sum()), 1)
    follow_report = [{'valid_fraction': float((reference & valid).sum() / denominator),
                      'return_fraction': float((reference & valid &
                          (np.abs(sample - base) < 180)).sum() / denominator)}
                     for sample, valid in zip(follow, follow_valid)]
    return {'mask': stable, 'reference_pixels': int(reference.sum()),
            'stable_reference_pixels': int(stable.sum()),
            'unstable_reference_pixels': int((reference & ~stable).sum()),
            'confirmation_whole_roi': follow_report,
            'reference_sources': [item['id'] for item in ten],
            'confirmation_sources': [item['id'] for item in five]}


class RecoveryVotes:
    def __init__(self, baseline, roi, quality):
        self.baseline, self.roi, self.quality = baseline, roi, quality
        self.history = deque(maxlen=3)

    def update(self, mm, *, seq, epoch, observed_ns, now_ns, raw_metrics, pair, blocked):
        x0, y0, x1, y1 = self.roi
        base = self.baseline[y0:y1, x0:x1]
        current = mm[y0:y1, x0:x1]
        valid = (current >= 300) & (current <= 8000)
        current_near = np.isfinite(base) & valid & ((base - current) > 300)
        _, _, stats, _ = cv2.connectedComponentsWithStats(current_near.astype('uint8'), 8)
        biggest = int(stats[1:, cv2.CC_STAT_AREA].max()) if len(stats) > 1 else 0
        denom = max(self.quality['reference_pixels'], 1)
        connected = biggest / denom
        deadline = observed_ns + AGE_NS
        if (not self.history or epoch != self.history[-1]['epoch']
                or seq != self.history[-1]['seq'] + 1
                or observed_ns <= self.history[-1]['observed_ns']
                or observed_ns >= self.history[-1]['deadline_ns']):
            self.history.clear()
        self.history.append({'seq': seq, 'epoch': epoch, 'observed_ns': observed_ns,
                             'deadline_ns': deadline, 'crop': current.copy()})
        sources = [{key: item[key] for key in ('seq', 'epoch', 'observed_ns', 'deadline_ns')}
                   for item in self.history]
        earliest = min(item['deadline_ns'] for item in self.history)
        result = {'schema': 'classroom-recovery-vote.v1', 'sources': sources,
                  'earliest_deadline_ns': earliest, 'reference_pixels': self.quality['reference_pixels'],
                  'stable_reference_pixels': self.quality['stable_reference_pixels'],
                  'unstable_reference_pixels': self.quality['unstable_reference_pixels'],
                  'raw_metrics': raw_metrics, 'largest_current_near_component_fraction': connected,
                  'voted_return_fraction': None, 'voted_near_fraction': None,
                  'eligible': False, 'reason': '三帧同源新鲜观察不足'}
        if len(self.history) != 3 or now_ns >= earliest:
            if now_ns >= earliest:
                result['reason'] = '最早原观察已到期'
            return result
        crops = np.stack([item['crop'] for item in self.history])
        valid3 = (crops >= 300) & (crops <= 8000)
        reference = np.isfinite(base)
        stable = reference & self.quality['mask']
        unstable = reference & ~self.quality['mask']
        in_place = valid3 & (np.abs(crops - base) < 180)
        stable_return = stable & valid & (in_place.sum(axis=0) >= 2)
        unstable_return = unstable & valid & in_place[-1] & in_place[:2].any(axis=0)
        returned = stable_return | unstable_return
        nearer = reference & valid & ((valid3 & ((base - crops) > 300)).sum(axis=0) >= 2)
        result['stable_return_pixels'] = int(stable_return.sum())
        result['unstable_return_pixels'] = int(unstable_return.sum())
        result['voted_return_fraction'] = float(returned.sum() / denom)
        result['voted_near_fraction'] = float(nearer.sum() / denom)
        result['eligible'] = True
        if (raw_metrics['new_near_fraction'] >= .06 or raw_metrics['current_valid_fraction'] < .60
                or pair is None or blocked or connected >= .04):
            result['reason'] = '当前原始风险、缺测、两侧丢失或近物连片否决'
        elif result['voted_near_fraction'] < .04 and result['voted_return_fraction'] >= .75:
            result['reason'] = '恢复票满足原清楚阈值'
        else:
            result['reason'] = '恢复票仍不足'
        return result


class RecoveryTrend:
    """合格票推进源趋势；弱票只持有未过期的原证据，不刷新截止。"""

    def __init__(self):
        self.held = None
        self.qualified_count = 0
        self.trend_start_ns = None

    def clear(self):
        self.held = None
        self.qualified_count = 0
        self.trend_start_ns = None

    def update(self, vote, *, observed_ns, now_ns, raw_metrics, pair_matches,
               current_risk, had_confirmed_risk):
        current_sources = vote['sources']
        voted_near = vote['voted_near_fraction']
        strong = (raw_metrics['new_near_fraction'] >= .06
                  or raw_metrics['current_valid_fraction'] < .60
                  or raw_metrics['current_valid_fraction'] < .75
                  or vote['largest_current_near_component_fraction'] >= .04
                  or voted_near is not None and voted_near >= .04
                  or not pair_matches or current_risk)
        positive = (not strong and vote['eligible']
                    and vote['reason'] == '恢复票满足原清楚阈值'
                    and now_ns < vote['earliest_deadline_ns'])
        weak = (not strong and vote['eligible']
                and vote['reason'] == '恢复票仍不足')
        prior_output_gap = self.held is not None and now_ns >= self.held['deadline_ns']
        reason = '当前风险/缺测/近物/几何否决'
        if strong:
            self.clear()
        elif self.held and observed_ns >= self.held['deadline_ns']:
            self.clear()
            reason = '原采集已越上一合格票截止'
        if positive:
            self.qualified_count += 1
            if self.qualified_count == 5:
                self.trend_start_ns = observed_ns
            self.held = {'sources': current_sources,
                         'deadline_ns': vote['earliest_deadline_ns']}
            reason = '当前新合格票'
        elif weak and self.held:
            reason = '弱票中性，保留原合格票来源与截止'
        elif weak:
            reason = '弱票尚无可持有的合格来源'
        elif not strong and not weak:
            self.clear()
            reason = '无有效新票且非中性弱票'
        held_valid = self.held is not None and now_ns < self.held['deadline_ns']
        ready = (positive and had_confirmed_risk and self.trend_start_ns is not None
                 and observed_ns - self.trend_start_ns >= 2_000_000_000)
        return {'schema': 'classroom-recovery-trend.v1', 'new_qualified': positive,
                'neutral_weak': weak and self.held is not None and not positive,
                'qualified_count': self.qualified_count,
                'fifth_ticket_start_ns': self.trend_start_ns,
                'source_span_ns': observed_ns - self.trend_start_ns
                    if self.trend_start_ns is not None else None,
                'ready_new_vote': ready, 'had_confirmed_risk': had_confirmed_risk,
                'current_vote_sources': current_sources,
                'held_sources': self.held['sources'] if self.held else [],
                'held_deadline_ns': self.held['deadline_ns'] if self.held else None,
                'held_output_valid_at_eval': held_valid,
                'output_gap': prior_output_gap or self.held is not None and not held_valid,
                'reason': reason}
