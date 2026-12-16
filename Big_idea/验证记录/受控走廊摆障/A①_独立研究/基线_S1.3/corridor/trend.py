"""从同一定位段的支点轨迹估计近期方向，时间单位秒。"""
from collections import deque
from math import atan2, ceil, cos, hypot, sin, radians, pi

import numpy as np


class Trend:
    def __init__(self):
        self.history = deque()
        self.planes = deque()

    def update(self, t, point, error, mid, half):
        h = self.history
        h.append((t,*point))
        while len(h)>2 and h[1][0]<=t-1.:
            h.popleft()

        def past(seconds):
            # 只在已经收到的两次观测之间取时间窗边界。
            cut = t-seconds
            if cut<=h[0][0]:
                return h[0]
            for a,b in zip(h,list(h)[1:]):
                if b[0]>=cut:
                    f = (cut-a[0])/(b[0]-a[0])
                    return cut,a[1]+f*(b[1]-a[1]),a[2]+f*(b[2]-a[2])
            return h[-1]

        x,z = point
        def chord(seconds):
            start,u,v = past(seconds)
            return (t-start,x-u,z-v)

        # 短窗及时响应转向，较长窗抑制单帧抖动。低采样时使用最近一整段。
        gap = t-h[-2][0] if len(h)>1 else 0.
        short = chord(max(.14,gap))
        recent = chord(max(.28,gap))
        dt,dx,dz = recent
        net = hypot(dx,dz)
        # 位置误差已纳入扫掠半径。窗间转向差和实际偏离直线的幅度另作方向不确定性。
        # 沿轨迹减速不会让人更靠近侧墙。角度误差取垂直于轨迹的偏差。
        residual = max((abs((px-x)*dz-(pz-z)*dx)/net
                        for s,px,pz in h if net>0 and t-dt<=s),default=0.)
        reliable = (len(h)>=3 and dt>=.18 and net>2*error and residual<=error and
                    hypot(*short[1:])>error and dz>=0)
        if reliable:
            a = atan2(dx,dz)
            b = atan2(short[1],short[2])
            spread = atan2(residual,net)
            angles = [a,b,min(a,b)-spread,max(a,b)+spread]
        else:
            # 未定向时同时核对前方和左右斜向，近期有偏移再查实际偏移方向。
            angles = [0.,radians(-45),radians(45)]
            for _,u,v in (short,recent,chord(.5)):
                if hypot(u,v)>error:
                    angles.append(atan2(u,v))

        # 仅在连续等向的实测片段上扩大估计基线。任何新偏转、停顿或断段都截断旧历史。
        # 误差仍按两端计，不因采样点多而缩小。所有局部角度的极值也要扫到。
        baseline,span = net,dt
        if reliable and dt<.8:
            support = []
            for prev,cur in zip(reversed(list(h)[:-1]),reversed(h)):
                if t-prev[0]>.8+1e-8:
                    break
                sx,sz = cur[1]-prev[1],cur[2]-prev[2]
                length = hypot(sx,sz)
                if (length<1e-8 or sx*dx+sz*dz<=0 or
                        abs(sx*dz-sz*dx)>.025*net*length):
                    break
                support.append(atan2(sx,sz))
                dist = hypot(x-prev[1],z-prev[2])
                if t-prev[0]>dt and dist>baseline:
                    baseline,span = dist,t-prev[0]
            if baseline>net:
                angles.extend([min(support),max(support)])
        # 用等时段检查持续性，密集帧不获得额外票数。停住或横穿参考区不能记接回。
        duration,u,v = chord(.8)
        # 以 10 Hz 检查窗内方向变化，避免 0.2 秒均值掩盖刚结束的横移。
        # 插值只用于取窗，净位移与定位可信度仍按原观测独立限制。
        samples = [past(i/10) for i in range(8,-1,-1)]
        sustained = all(b[2]>a[2] and abs(b[1]-a[1])<.25*(b[2]-a[2])
                        for a,b in zip(samples,samples[1:]))
        window = [(px,pz) for s,px,pz in h if s>=t-.8-1e-8]+[(x-u,z-v)]
        lateral = max(px for px,_ in window)-min(px for px,_ in window)
        # 即时停步与持续行进分判。较长窗口要越过原定位界，最近半窗也须确有推进。
        _,tail_x,tail_z = chord(.4)
        lx,lz = (x-h[-2][1],z-h[-2][2]) if gap else (0.,0.)
        last = hypot(lx,lz)
        stable = (sustained and duration>=.8-1e-8 and v>4*error and tail_z>2*error
                  and abs(tail_x)<.25*tail_z and lateral<.25*v
                  and lz>0 and abs(lx)<.25*lz and all(pz<=z+error for _,pz in window))
        # 保留最近位移，不用多个历史样本把新方向平均掉。
        latest = atan2(lx,lz) if last>1e-8 else None
        speed = last/gap if gap else 0.
        tail_speed = hypot(tail_x,tail_z)/max(1e-9,min(.4,duration))
        in_zone = all(abs(px-mid)+error<=half for px,_ in window)
        # 受控移除复查还需独立停稳信号；站定后整窗支点漂移不得超过定位界。
        start,px,pz = past(.4)
        still = (t-start>=.4-1e-8 and hypot(x-px,z-pz)<=error
                 and all(hypot(x-u0,z-v0)<=error for s,u0,v0 in h if s>=start))
        return dict(from_s=t-dt,span_s=dt,net_m=net,dx=dx,dz=dz,residual_m=residual,still=still,
                    reliable=reliable,angles=list(dict.fromkeys(round(a,9) for a in angles)),
                    latest_rad=latest,latest_m=last,latest_speed=speed,tail_speed=tail_speed,
                    heading_baseline_m=baseline,heading_span_s=span,
                    window_net_m=hypot(u,v),
                    relative_bound_m=2*error,plane_check=False,
                    stable=stable,zone_stable=stable and in_zone,window_s=duration,
                    forward_m=v,lateral_span_m=lateral)

    def verify_planes(self, trend, points, t, walls, scale, error):
        """从当前原深度的连续侧墙和尽头横墙核对相对位移。仅限理想量化的离线场景。"""
        x,y,z = points[::8].T
        upper = (y>1.2)&(y<2.)
        end = upper & (x>walls[0]+.35)&(x<walls[1]-.35)
        estimates = {}
        if end.sum()>=200 and np.ptp(x[end])>1.2:
            plane = float(np.median(z[end]))
            # 用同一长平面的原回波核对，出现离群、换面或支撑不足时不缩小误差界。
            if np.max(abs(z[end]-plane))<=scale:
                for index,wall in enumerate(walls):
                    side = upper & (abs(x-wall)<2*error)&(z<plane-.10)
                    if side.sum()<150 or np.ptp(z[side])<.8:
                        continue
                    offset = float(np.median(x[side]))-wall
                    if abs(offset)<=error and np.max(abs(x[side]-wall-offset))<=scale:
                        estimates[index] = (offset,plane)
        self.planes.append((t,estimates))
        while len(self.planes)>2 and self.planes[1][0]<=trend['from_s']+1e-8:
            self.planes.popleft()
        if not trend['reliable'] or self.planes[0][0]>trend['from_s']+1e-8:
            return
        shared = set.intersection(*(set(v) for _,v in self.planes))
        if shared:
            # 平面在锚系内的移动是相对位姿误差。对两端各计半个 Z16 单位，
            # 采用最坏方向投影，绝对人体定位界和占用半径完全不变。
            ranges = []
            for i in shared:
                values = np.array([v[i] for _,v in self.planes])
                ranges.append(float(np.linalg.norm(np.ptp(values,axis=0))))
            bound = max(ranges)+scale*2**.5
            if bound<2*error:
                trend.update(plane_check=True,relative_bound_m=bound,plane_ids=sorted(shared))

    @staticmethod
    def stop(space,start,budget,trend):
        angles = list(trend['angles'])
        lo,hi = min(angles),max(angles)
        measured = trend.get('depth_step') or {}
        # 历史值只补充观察方向。最后一步无条件单独检查，包括被定位误差压回旧方向的情况。
        if not trend.get('at_rest'):
            latest = trend['latest_rad']
            if latest is not None:
                angles.append(latest)
            if 'directions' in measured:
                angles.extend(measured['directions'])
            else:
                # 无法从最近观测排除偏转时，按完整相对误差约束，不能靠长窗继续走。
                length = trend['latest_m']
                error = trend.get('position_pair_error_m',trend['relative_bound_m'])
                if length<=error or latest is None:
                    angles.extend([-pi/2,pi/2])
                else:
                    extra = atan2(error,(length**2-error**2)**.5)
                    angles.extend([latest-extra,latest+extra])
        lo,hi = min(angles),max(angles)
        uncertainty = (hi-lo)/2
        # 同查中间角，末端间距不大于半格。保留两端和原方向的完整扫掠。
        n = max(1,ceil((hi-lo)*budget/(.5*space.step)))
        probes = sorted(set(angles+[lo+(hi-lo)*i/n for i in range(n+1)]))
        trend.update(uncertainty_rad=uncertainty,checked_range=[lo,hi])
        tests = [space.sweep(start,(start[0]+budget*sin(a),start[1]+budget*cos(a)))
                 for a in probes]
        limiting = min(tests,key=lambda s:({'受阻':0,'未知':1,'已观测':2}[s['status']],
                                         s.get('issue_before_s',0)))
        return dict(limiting,probes=[dict(end=c['end'],status=c['status'],hit=c.get('hit'))
                                     for c in tests])
