"""原型 P1：只替换 S1.3 的运动依据和证据期限，空间网格、选侧、接回、话术、撤销逻辑原样保留。

改动（均标“A①改”）：
1. 方向：不用相邻两帧深度差，也不把每帧位姿当作各自独立 ±35 毫米。用过去 window 秒的支点弦，
   相对误差 = 2×sigma + frac×弦长（量级取自 E4：OpenVINS 去趋势残差 P95 约 1.9 毫米）。
   停步检查角域 = 弦方向 ± [误差角 + ω×(窗长/2 + 反应时域/2)]，ω 为人体最大转向角速度（待实测参数）。
   静止或方向未定时，与 S1.3 相同查正向 ±45°。
2. 期限：停步扫掠和各条路径只要求证据在“现在 + 停步全过程（停步时间+提示时间+本帧间隔）”内有效，
   不再用速度下界推算整段通过时间。慢走不再因“速度下界变小”被拒。证据真的到期时，下一帧停步检查失败即停。
3. 定位连续性：相邻两段速度之差超过 a_lim×间隔＋噪声余量，视为定位故障，撤旧并停（不当作静止）。
人体半径、停步距离（按 0.75 米/秒最大速度）、尽头墙与箱体场景、15/30 帧节拍全部沿用 S1.3。
所有“可通行”都是离线决策，不是行走许可。
"""
import math
from collections import deque
from math import hypot, atan2, sin, cos, ceil, radians

import numpy as np
from 共用 import D, Layers, SpatialEngine, cloud
from corridor.space import reference, pivot
from corridor.decision import path, nearest, option
from types import SimpleNamespace


class HoldLayers(Layers):
    """A①改：路径检查只要求每格证据在 now+hold 之前有效，不推算整段通过时间。"""
    hold = 1.2

    def sweep(self, a, b, travelled=0.):
        radius = self.limits.radius
        visited = set()
        states = np.where(self.block, '受阻', np.where(self.inside & (self.deadline > self.now+self.hold),
                                                      '已观测', '未知'))
        status, reason = SpatialEngine.sweep(a, b, states, self.grid, radius, radius, visited)
        result = dict(start=a, end=b, status=status, reason=reason, cells=len(visited))
        if visited:
            r, c = np.array(sorted(visited)).T
            if status != '受阻':
                i = self.deadline[r, c].argmin()
                idx = r[i], c[i]
                layer = int(self.expiry[idx].argmin())
                result.update(weakest=[int(r[i]), int(c[i]), layer], frame=int(self.frames[idx][layer]))
                if status == '已观测':
                    deadline = float(self.deadline[idx])
                    result.update(last_s=float(self.when[idx][layer]), expires_s=deadline,
                                  issue_before_s=deadline-self.hold,
                                  sources=np.unique(self.frames[r, c]).tolist())
            else:
                hit = np.argwhere(self.occupied[r, c])[0]
                i, layer = hit
                result.update(hit=[int(r[i]), int(c[i]), int(layer)],
                              frame=int(self.hit_frame[r[i], c[i], layer]))
        return result


class Prototype(D.Corridor):
    def __init__(self, limits, intr, scale, *, omega_deg=20., window=.6, sigma=.003, frac=.02, a_lim=4.,
                 short=None):
        """short=None：P1（只用长窗，另加长窗滞后项 ω×窗长/2）。
        short=0.13：P1b（短窗与长窗方向取并集，不再加滞后项；未来转向仍加 ω×时域/2）。"""
        self.omega, self.window, self.sigma, self.frac, self.a_lim = radians(omega_deg), window, sigma, frac, a_lim
        self.short = short
        super().__init__(limits, intr, scale)

    def reset(self):
        super().reset()
        self.track = deque()

    # ------------------------------------------------------------ A①改：窗口方向 + 转向上限
    def chord_start(self, t, window=None):
        """窗口起点：与 trend.py 的 past() 相同，只在已收到的两次观测之间线性取点，不外推。"""
        cut = t-(self.window if window is None else window)
        tr = list(self.track)
        if tr[0][0] >= cut:
            return tr[0]
        for a, b in zip(tr, tr[1:]):
            if b[0] >= cut:
                f = (cut-a[0])/(b[0]-a[0])
                return (cut, a[1]+f*(b[1]-a[1]), a[2]+f*(b[2]-a[2]))
        return tr[-1]

    def envelope(self, m, start, budget, t, dt, motion):
        horizon = self.limits.stop_time+self.limits.warning_time+max(0., dt)
        if self.short is not None:
            # P1b：短窗（不短于本帧间隔）和长窗分别求方向与误差角，取并集，再加未来转向余量。
            angles = []
            for w in (max(self.short, dt), self.window):
                first = self.chord_start(t, w)
                span = t-first[0]
                cx, cz = start[0]-first[1], start[1]-first[2]
                chord = hypot(cx, cz)
                rel = 2*self.sigma+self.frac*chord
                if span >= w/2-1e-9 and chord > max(.02, 3*rel):
                    a, d = atan2(cx, cz), atan2(rel, chord)
                    angles.append((a-d, a+d))
            if angles:
                lo = min(a for a, _ in angles)-self.omega*horizon/2
                hi = max(b for _, b in angles)+self.omega*horizon/2
                basis = '短窗与长窗方向'
            else:
                lo, hi, basis = -math.pi/4, math.pi/4, '静止或方向未定'
            chord = span = None
            return self._probe(m, start, budget, lo, hi, basis, motion)
        first = self.chord_start(t)
        span = t-first[0]
        cx, cz = start[0]-first[1], start[1]-first[2]
        chord = hypot(cx, cz)
        rel = 2*self.sigma+self.frac*chord
        if span >= self.window/2-1e-9 and chord > max(.04, 3*rel) and cz > 0:
            theta = atan2(cx, cz)
            delta = atan2(rel, chord)+self.omega*(span/2+horizon/2)
            lo, hi, basis = theta-delta, theta+delta, '窗口方向'
        else:
            lo, hi, basis = -math.pi/4, math.pi/4, '静止或方向未定'
        motion.update(chord_m=chord, window_s=span)
        return self._probe(m, start, budget, lo, hi, basis, motion)

    def _probe(self, m, start, budget, lo, hi, basis, motion):
        n = max(1, ceil((hi-lo)*budget/(.5*m.step)))
        probes = sorted({lo+(hi-lo)*i/n for i in range(n+1)})
        tests = [m.sweep(start, (start[0]+budget*sin(a), start[1]+budget*cos(a))) for a in probes]
        limiting = min(tests, key=lambda s: ({'受阻': 0, '未知': 1, '已观测': 2}[s['status']],
                                             s.get('issue_before_s', 0)))
        motion.update(checked_range=[lo, hi], envelope_basis=basis)
        return dict(limiting, probes=[dict(end=c['end'], status=c['status'], hit=c.get('hit')) for c in tests])

    def consume(self, *, seq, t, now, deadline, key, raw, pose, up, confirmed, scene_until,
                digest, active=True, intent=None, stationary_review=False):
        row = dict(seq=seq, t=t, now=now, deadline=deadline, key=key, tracking=False,
                   status='未知', side=None, proposal=None, priority='navigation',
                   along=False, passed=False, rejoined=False, permission=False,
                   risk_id=(*key, 'observation_lost'))
        if self.ended:
            return dict(row, reason='会话已结束')
        if intent == 'end':
            self.ended = True
            self.reset()
            return dict(row, reason='结束')
        if intent == 'pause' or (self.paused and intent != 'resume'):
            if not self.paused:
                row['proposal'] = '已暂停。'
            self.paused = True
            self.reset()
            return dict(row, reason='主动暂停')
        if self.paused:
            self.paused = self.stopped = False
            self.last_t = -1
        if (not np.isfinite([t, now, deadline, scene_until]).all() or
                t <= self.last_t or seq <= self.last_seq or not t <= now < deadline or
                deadline > t+.500001 or now >= scene_until):
            return self.reject(row, '来源过期、倒序或时钟不符')
        dt = t-self.last_t
        self.last_t, self.last_seq = t, seq
        if self.key is not None and key != self.key:
            self.key = key
            return self.reject(row, '来源或坐标段变化')
        self.key = key
        if (raw is None or pose is None or up is None or np.shape(up) != (3,) or
                np.shape(pose) != (4, 4) or not np.isfinite(up).all()):
            return self.reject(row, '深度、定位或重力缺失')
        try:
            center = pivot(pose, self.limits)
            if self.transform is None:
                self.transform, walls = reference(cloud(raw, self.k, self.scale, pose), center, up, confirmed)
                self.space = HoldLayers(walls, self.limits)            # A①改
                self.until = scene_until
            elif dt > .5 or np.linalg.norm(self.transform[1, :3]-up) > .04:
                return self.reject(row, '断帧或重力不一致')
            self.until = min(self.until, scene_until)
            m = self.space
            transform = self.transform@pose
            point = pivot(transform, self.limits)
            start = x, z = (float(point[0]), float(point[2]))
            dx = dz = 0.
            if self.position is not None:
                dx, dz = x-self.position[0], z-self.position[1]
                if hypot(dx, dz) > self.limits.max_speed*dt+2*self.limits.error or dz < -.10:
                    return self.reject(row, '位姿跳变或倒退')
                # A①改：定位连续性。相邻两段速度差超过人体加速度上限与噪声余量，按定位故障处理。
                if len(self.track) >= 2:
                    (t1, x1, z1), (t2, x2, z2) = self.track[-2], self.track[-1]
                    v_prev = ((x2-x1)/(t2-t1), (z2-z1)/(t2-t1))
                    v_now = (dx/dt, dz/dt)
                    allow = self.a_lim*(dt+(t2-t1))/2+4*math.sqrt(2)*self.sigma*(1/dt+1/(t2-t1))
                    if hypot(v_now[0]-v_prev[0], v_now[1]-v_prev[1]) > allow:
                        return self.reject(row, '定位不连续（超过人体加速度上限）')
            self.position = start
            self.track.append((t, x, z))                                   # A①改
            while self.track and self.track[0][0] < t-2.:
                self.track.popleft()
            rad = self.limits.radius
            mid = sum(m.walls)/2
            half = min(.25, (m.walls[1]-m.walls[0])/2-rad)
            motion = self.trend.update(t, start, self.limits.error, mid, half)
            review = stationary_review and self.stopped and motion['still']
            m.observe(raw, self.k, self.scale, transform, seq, t, stationary_review=review)
            # A①改：不再调用 verify_planes 与 RangeMotion（逐帧深度差），也不据此推速度下界。
            motion.update(depth_step=None, position_pair_error_m=2*self.sigma)
            if review:
                self.bounds = self.selected = self.target = self.rear_proof = None
                self.merging = self.returned = False
                self.rear.reset()
        except ValueError as error:
            return self.reject(row, str(error))
        layers = m.evaluate(now, self.until)
        self.verified += 1
        travel = self.limits.stopping
        if dt > 0 and self.verified >= 2:
            travel += self.limits.max_speed*max(0., dt+now-t-self.limits.warning_time)
        m.stopping = travel
        m.hold = self.limits.stop_time+self.limits.warning_time+max(0., min(dt, .5))   # A①改
        m.progress_speed = self.limits.speed
        row.update(progress_speed_m_s=None, speed_basis='固定时域，不用速度下界')     # A①改
        motion['at_rest'] = None
        inside = abs(x-mid)+self.limits.error <= half
        if abs(x-mid)-self.limits.error > half:
            self.left_zone = True
        stop = self.envelope(m, start, travel, t, dt, motion)                       # A①改
        straight = path(m, [start, (x, z+travel+.38)])
        merge = path(m, [start, (mid, z+max(.65, abs(x-mid)*1.5)),
                         (mid, z+max(.65, abs(x-mid)*1.5)+travel)])
        row.update(tracking=True, center=start, walls=m.walls, reference=[mid-half, mid+half],
                   stop_budget_m=travel, interval_s=dt if self.verified > 1 else None,
                   wall_reserve_m=[x-m.walls[0]-rad, m.walls[1]-x-rad],
                   radius_m=rad, error_m=self.limits.error, body_heading=None,
                   delta=[dx, dz], stable=motion['stable'], trend=motion, layers=layers, stop=stop,
                   position_returned=bool(self.left_zone and inside and motion['zone_stable']),
                   continuation_verified=straight['status'] == '已观测',
                   straight=straight, merge=merge, static_until=self.until)
        if not active:
            return dict(row, reason='模拟历史观察，未启动引导')
        if stop['status'] == '受阻' and m.sweep(start, start)['status'] == '受阻':
            row['urgency'] = 'body_occupied'
            return self.halt(row, '受阻', '当前人体占用范围内有阻挡')
        # A①改：删除“深度运动与定位不相容”“无重叠固定表面”两项（不再依赖深度差）。
        if self.verified < 2 or stop['status'] != '已观测':
            return self.halt(row, stop['status'] if stop['status'] != '已观测' else '未知', '停步空间或复查不足')
        if self.safe_since is None:
            self.safe_since = t
        row['stationary_review'] = review
        obj = nearest(m, x, z, mid)
        if obj is not None and self.selected is None and not self.merging:
            self.bounds = obj['bounds']
        bounds = self.bounds
        if bounds:
            row['observed_bounds'] = bounds
            frame = SimpleNamespace(session_id=key[0], frame_id=str(seq), depth_frame_id=seq,
                                    calibration=dict(depth=self.k, depth_scale_m=self.scale, device_serial=key[1]),
                                    depth=raw)
            proof = self.rear.update(frame=frame, depth_to_task=transform, obstacle_id='observed',
                                     obstacle_bounds=bounds, scene=dict(id=key[2], valid_until_s=self.until),
                                     reference_epoch=key[2], observed_s=t, raw_sha256=digest)
            row['rear'] = proof
            if proof and proof['status'] == 'rear_and_cross_section_observed':
                self.rear_proof = proof
            if not proof or proof['status'] != 'rear_and_cross_section_observed':
                self.rear_proof = None
            rear = self.rear_proof
            row['passed'] = bool(rear and now < rear['valid_until_s'] and
                                 z-rad > rear['rear_z_upper_m'] and straight['status'] == '已观测')
        if self.selected and abs(x-self.target) <= .14 and z > bounds[2]-rad-.2:
            self.merging = True
        if self.merging:
            row['along'] = motion['stable'] and straight['status'] == '已观测'
            if not inside and z > bounds[3]+rad and merge['status'] == '已观测':
                self.returned = True
                self.return_until = merge['issue_before_s']
                return self.allow(row, '斜回及接续已核实', merge, '向左前方逐渐接回。' if x > mid else '向右前方逐渐接回。')
            if straight['status'] == '已观测':
                row['rejoined'] = bool(self.returned and inside and self.left_zone and motion['zone_stable']
                                       and now < self.return_until)
                if row['rejoined']:
                    self.selected = self.bounds = self.target = None
                    self.merging = self.returned = self.left_zone = False
                return self.allow(row, '当前侧可继续' if not row['rejoined'] else '模拟位置进入参考区且走向稳定', straight)
            return self.halt(row, straight['status'], '当前侧前进无依据且无法接回')
        if bounds:
            sides = {side: option(m, start, bounds, sign, self.target if side == self.selected else None)
                     for side, sign in [('左', -1), ('右', 1)]}
            row['sides'] = sides
            good = [k for k, c in sides.items() if c['status'] == '已观测']
            if self.selected and self.selected not in good:
                self.selected = self.target = None
                return self.halt(row, '未知', '原选侧失效，先撤销')
            if not good:
                status = '受阻' if all(a['status'] == '受阻' for a in sides.values()) else '未知'
                return self.halt(row, status, '无完整旁路')
            if not self.selected:
                if not obj or obj['repeats'] < 2:
                    return self.halt(row, '未知', '障碍边缘待复查')
                self.selected = max(good, key=lambda k: (sides[k]['clearance_m'], -sides[k]['length_m']))
                self.target = sides[self.selected]['waypoint']
            row['side'] = self.selected
            action = bounds[2]-z <= travel+2*rad+self.limits.max_speed*self.limits.warning_time
            text = (f'现在向{self.selected}前方绕。' if action
                    else f'前方有障碍，准备从{self.selected}侧绕。')
            return self.allow(row, '到点' if action else '提前告知', sides[self.selected], text)
        if straight['status'] != '已观测':
            return self.halt(row, straight['status'], '直行空间不足')
        if not inside or abs(x+dx/dt*self.limits.stop_time-mid) > half:
            if merge['status'] != '已观测':
                return self.halt(row, '未知', '将偏出参考区且回接未核实')
            return self.allow(row, '偏出趋势', merge, '向左前方调整。' if x+dx/dt*self.limits.stop_time > mid else '向右前方调整。')
        return self.allow(row, '参考区内，无需横移', straight)
