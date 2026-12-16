"""单轮局部候选，仅离线生成拟发指令。所有放行分支都必须有连续扫掠依据。"""
from math import hypot
from types import SimpleNamespace

import cv2
import numpy as np
from rear_evidence import RearEvidence

from .space import Layers, cloud, reference, pivot
from .trend import Trend
from .depth_motion import RangeMotion


def incomplete(*,surface,missing):
    """实录缺通路输入时保留近物告警，并阻止把局部深度或里程当作放行依据。"""
    return dict(passage='未知',side=None,widths_m=None,reason='缺少'+'、'.join(missing),
                proposed='停下' if surface=='blocked' else '原地补看',movement_permission=False,
                along=False,passed=False,rejoined=False)


def path(space, points):
    checks = []
    length = 0.
    for a,b in zip(points,points[1:]):
        checks.append(space.sweep(a,b,length))
        length += hypot(b[0]-a[0],b[1]-a[1])
    status = next((s for s in ('受阻','未知') if any(c['status']==s for c in checks)),'已观测')
    return dict(status=status,segments=checks,length_m=length,
                issue_before_s=min(c['issue_before_s'] for c in checks) if status=='已观测' else None)


def nearest(space, x,z, mid):
    """只给出实见的占用范围，未知的背面不作为后界。"""
    mask = (space.block & space.inside).astype(np.uint8)
    _,labels = cv2.connectedComponents(mask, connectivity=8)
    radius = space.limits.radius
    target = mask.astype(bool)&(space.z>z-radius-.05)&(space.z<z+2.85)
    target &= (abs(space.x-x)<=radius+.05)|(abs(space.x-mid)<=radius+.05)
    if not target.any():
        return None
    component = labels == labels[target][np.argmin(space.z[target])]
    xx,zz = space.x[component],space.z[component]
    return dict(bounds=[float(xx.min()-.05),float(xx.max()+.05),
                        float(zz.min()-.05),float(zz.max()+.05)],
                repeats=int(space.count[component].max()))


def option(space, start, bounds, sign, locked_x=None):
    x,z = start
    low,high,front,visible_end = bounds
    rad = space.limits.radius
    wall = space.walls[int(sign>0)]
    edge = high if sign>0 else low
    width = max(0.,sign*(wall-edge))
    # 留足转入区、平行段、转折和出口停步空间。这里只规划到实证范围，不猜箱长。
    entry = max(z,front-rad-.16)
    alongside = max(entry,visible_end+.12)
    turn = alongside+.22
    end = max(turn+space.stopping,z+space.stopping)
    center = (wall+edge)/2
    result = dict(observed_gap_m=width,required_m=2*rad,
                  order=['转入','沿侧','转折','出口及停步'])
    if width<2*rad:
        return dict(result,status='受阻',reason='实见边缘至墙面已不足')
    targets = [locked_x] if locked_x is not None else [center,center-.1,center+.1,center-.2,center+.2]
    candidates = []
    for xx in targets:
        clearance = min(sign*(xx-edge),sign*(wall-xx))-rad
        if clearance < 0:
            continue
        if entry<=z+.01 and abs(x-xx)>.12:
            continue
        # 当前位置已经到侧道时，核查余段，不要求瞬间横移到旧瞄准点。
        if entry<=z+.01:
            xx = x
        check = path(space,[start,(xx,entry),(xx,alongside),(xx,turn),(xx,end)])
        candidates.append(dict(result,**check,waypoint=xx,clearance_m=clearance))
        if check['status']=='已观测':
            return candidates[-1]
    if not candidates:
        return dict(result,status='未知',reason='转入距离不足或旧路径已失效')
    return next((c for c in candidates if c['status']=='未知'), candidates[0])


class Corridor:
    def __init__(self, limits, intr, scale):
        self.limits,self.k,self.scale = limits,intr,scale
        self.last_t = self.last_seq = -1
        self.key = None
        self.paused = self.ended = self.stopped = False
        self.reset()

    def reset(self):
        self.transform = self.space = self.position = self.bounds = None
        self.selected = self.target = None
        self.rear = RearEvidence()
        self.rear_proof = None
        self.trend = Trend()
        self.ranges = RangeMotion()
        self.safe_since = None
        self.last_hazard = None
        self.verified = 0
        self.left_zone = self.merging = self.returned = False
        self.return_until = -1.

    def reject(self, row, reason):
        self.reset()
        self.stopped = True
        row.update(status='未知',reason=reason,proposal='停下，暂时看不清。',priority='emergency',
                   side=None,tracking=False)
        return row

    def consume(self, *, seq,t,now,deadline,key,raw,pose,up,confirmed,scene_until,
                digest,active=True,intent=None,stationary_review=False):
        row = dict(seq=seq,t=t,now=now,deadline=deadline,key=key,tracking=False,
                   status='未知',side=None,proposal=None,priority='navigation',
                   along=False,passed=False,rejoined=False,permission=False,
                   risk_id=(*key,'observation_lost'))
        if self.ended:
            return dict(row,reason='会话已结束')
        if intent=='end':
            self.ended = True
            self.reset()
            return dict(row,reason='结束')
        if intent=='pause' or (self.paused and intent!='resume'):
            if not self.paused:
                row['proposal'] = '已暂停。'
            self.paused = True
            self.reset()
            return dict(row,reason='主动暂停')
        if self.paused:
            self.paused = self.stopped = False
            self.last_t = -1
        if (not np.isfinite([t,now,deadline,scene_until]).all() or
                t<=self.last_t or seq<=self.last_seq or not t<=now<deadline or
                deadline>t+.500001 or now>=scene_until):
            return self.reject(row,'来源过期、倒序或时钟不符')
        dt = t-self.last_t
        self.last_t,self.last_seq = t,seq
        if self.key is not None and key!=self.key:
            self.key = key
            return self.reject(row,'来源或坐标段变化')
        self.key = key
        if (raw is None or pose is None or up is None or np.shape(up)!=(3,) or
                np.shape(pose)!=(4,4) or not np.isfinite(up).all()):
            return self.reject(row,'深度、定位或重力缺失')
        try:
            center = pivot(pose,self.limits)
            if self.transform is None:
                self.transform,walls = reference(cloud(raw,self.k,self.scale,pose),center,up,confirmed)
                self.space = Layers(walls,self.limits)
                self.until = scene_until
            elif dt>.5 or np.linalg.norm(self.transform[1,:3]-up)>.04:
                return self.reject(row,'断帧或重力不一致')
            self.until = min(self.until,scene_until)
            m = self.space
            transform = self.transform@pose
            point = pivot(transform,self.limits)
            start = x,z = (float(point[0]),float(point[2]))
            dx = dz = 0.
            if self.position is not None:
                dx,dz = x-self.position[0],z-self.position[1]
                if hypot(dx,dz)>self.limits.max_speed*dt+2*self.limits.error or dz<-.10:
                    return self.reject(row,'位姿跳变或倒退')
            self.position = start
            rad = self.limits.radius
            mid = sum(m.walls)/2
            half = min(.25,(m.walls[1]-m.walls[0])/2-rad)
            motion = self.trend.update(t,start,self.limits.error,mid,half)
            review = stationary_review and self.stopped and motion['still']
            points = m.observe(raw,self.k,self.scale,transform,seq,t,stationary_review=review)
            # 仅理想针孔合成的噪声上界已知，实录不能套用量化误差模型。
            if self.k.get('source')=='S1 synthetic':
                self.trend.verify_planes(motion,points,t,m.walls,self.scale,self.limits.error)
            measured = self.ranges.update(t,points,start,m.walls,self.limits)
            motion.update(depth_step=measured,position_pair_error_m=2*self.limits.error)
            if review:
                self.bounds = self.selected = self.target = self.rear_proof = None
                self.merging = self.returned = False
                self.rear.reset()
        except ValueError as error:
            return self.reject(row,str(error))
        layers = m.evaluate(now,self.until)
        self.verified += 1
        travel = self.limits.stopping
        # 需考虑到下次复查前继续移动的距离，慢更新不能沿用快速回放的预算。
        if dt>0 and self.verified>=2:
            travel += self.limits.max_speed*max(0.,dt+now-t-self.limits.warning_time)
        m.stopping = travel
        # 固定足位信号与时间窗、深度回波一并核对。重启计划不用于给在途慢走加速。
        nominal = self.limits.speed
        no_depth_shift = not measured or measured['lower_speed']<=1e-8
        at_rest = (motion['latest_rad'] is None or (stationary_review and motion['still'])) and no_depth_shift
        motion['at_rest'] = at_rest
        if at_rest:
            speed,basis = nominal,'静止时的重启计划'
        elif measured and not measured['conflict'] and measured.get('directions'):
            # 横向摆动不能抵扣向前要走的距离。朝正向的最小分量用于剩余时限。
            speed = min(nominal,measured['z'][0]/measured['dt'])
            basis = '最近深度前进分量下界'
        else:
            speed,basis = 0.,'无法约束近期前进速度'
        m.progress_speed = speed
        row.update(progress_speed_m_s=speed,speed_basis=basis)
        inside = abs(x-mid)+self.limits.error<=half
        if abs(x-mid)-self.limits.error>half:
            self.left_zone = True
        stop = self.trend.stop(m,start,travel,motion)
        straight = path(m,[start,(x,z+travel+.38)])
        merge = path(m,[start,(mid,z+max(.65,abs(x-mid)*1.5)),
                        (mid,z+max(.65,abs(x-mid)*1.5)+travel)])
        row.update(tracking=True,center=start,walls=m.walls,reference=[mid-half,mid+half],
                   stop_budget_m=travel, interval_s=dt if self.verified>1 else None,
                   wall_reserve_m=[x-m.walls[0]-rad,m.walls[1]-x-rad],
                   radius_m=rad,error_m=self.limits.error,body_heading=None,
                   delta=[dx,dz],stable=motion['stable'],trend=motion,layers=layers,stop=stop,
                   position_returned=bool(self.left_zone and inside and motion['zone_stable']),
                   continuation_verified=straight['status']=='已观测',
                   straight=straight,merge=merge,static_until=self.until)
        if not active:
            return dict(row,reason='模拟历史观察，未启动引导')
        # 新近物本身可能挡住两面墙。身体当前占用区的直接命中优先于运动缺证。
        if stop['status']=='受阻' and m.sweep(start,start)['status']=='受阻':
            row['urgency'] = 'body_occupied'
            return self.halt(row,'受阻','当前人体占用范围内有阻挡')
        if measured and measured['conflict']:
            return self.halt(row,'未知','深度运动和定位不相容')
        if measured and not measured['surfaces'] and not (stationary_review and motion['still']):
            # 仅有平坦地面时，不同水平运动能产生完全相同的观测。
            # 最坏方向可能触墙只说明不能排除危险，不能说已确认本人正撞向墙。
            return self.halt(row,'未知','无重叠固定表面，不能区分近期运动')
        if self.verified<2 or stop['status']!='已观测':
            return self.halt(row,stop['status'] if stop['status']!='已观测' else '未知','停步空间或复查不足')
        if self.safe_since is None:
            self.safe_since = t
        row['stationary_review'] = review
        obj = nearest(m,x,z,mid)
        if obj is not None and self.selected is None and not self.merging:
            self.bounds = obj['bounds']
        bounds = self.bounds
        if bounds:
            row['observed_bounds'] = bounds
            # 保留原多视角后界及完整横断要求。绝不把单帧包围框当成完整物体。
            frame = SimpleNamespace(session_id=key[0],frame_id=str(seq),depth_frame_id=seq,
                                    calibration=dict(depth=self.k,depth_scale_m=self.scale,device_serial=key[1]),
                                    depth=raw)
            proof = self.rear.update(frame=frame,depth_to_task=transform,obstacle_id='observed',
                        obstacle_bounds=bounds,scene=dict(id=key[2],valid_until_s=self.until),
                        reference_epoch=key[2],observed_s=t,raw_sha256=digest)
            row['rear'] = proof
            if proof and proof['status']=='rear_and_cross_section_observed':
                self.rear_proof = proof
            if not proof or proof['status']!='rear_and_cross_section_observed':
                self.rear_proof = None
            rear = self.rear_proof
            row['passed'] = bool(rear and now<rear['valid_until_s'] and
                                 z-rad>rear['rear_z_upper_m'] and straight['status']=='已观测')
        if self.selected and abs(x-self.target)<=.14 and z>bounds[2]-rad-.2:
            self.merging = True
        if self.merging:
            row['along'] = motion['stable'] and straight['status']=='已观测'
            if not inside and z>bounds[3]+rad and merge['status']=='已观测':
                self.returned = True
                self.return_until = merge['issue_before_s']
                return self.allow(row,'斜回及接续已核实',merge,'向左前方逐渐接回。' if x>mid else '向右前方逐渐接回。')
            if straight['status']=='已观测':
                row['rejoined'] = bool(self.returned and inside and self.left_zone and motion['zone_stable']
                                       and now<self.return_until)
                if row['rejoined']:
                    self.selected = self.bounds = self.target = None
                    self.merging = self.returned = self.left_zone = False
                return self.allow(row,'当前侧可继续' if not row['rejoined'] else '模拟位置进入参考区且走向稳定',straight)
            return self.halt(row,straight['status'],'当前侧前进无依据且无法接回')
        if bounds:
            sides = {side:option(m,start,bounds,sign,self.target if side==self.selected else None)
                     for side,sign in [('左',-1),('右',1)]}
            row['sides'] = sides
            good = [k for k,c in sides.items() if c['status']=='已观测']
            if self.selected and self.selected not in good:
                self.selected = self.target = None
                return self.halt(row,'未知','原选侧失效，先撤销')
            if not good:
                status = '受阻' if all(a['status']=='受阻' for a in sides.values()) else '未知'
                return self.halt(row,status,'无完整旁路')
            if not self.selected:
                if not obj or obj['repeats']<2:
                    return self.halt(row,'未知','障碍边缘待复查')
                self.selected = max(good,key=lambda k:(sides[k]['clearance_m'],-sides[k]['length_m']))
                self.target = sides[self.selected]['waypoint']
            row['side'] = self.selected
            action = bounds[2]-z <= travel+2*rad+self.limits.max_speed*self.limits.warning_time
            text = (f'现在向{self.selected}前方绕。' if action
                    else f'前方有障碍，准备从{self.selected}侧绕。')
            return self.allow(row,'到点' if action else '提前告知',sides[self.selected],text)
        if straight['status']!='已观测':
            return self.halt(row,straight['status'],'直行空间不足')
        if not inside or abs(x+dx/dt*self.limits.stop_time-mid)>half:
            if merge['status']!='已观测':
                return self.halt(row,'未知','将偏出参考区且回接未核实')
            return self.allow(row,'偏出趋势',merge,'向左前方调整。' if x+dx/dt*self.limits.stop_time>mid else '向右前方调整。')
        return self.allow(row,'参考区内，无需横移',straight)

    def halt(self,row,status,reason):
        self.stopped = True
        self.returned = False
        self.safe_since = None
        # 区分持续同因受阻、两侧趋墙和观测丧失。帧号与短句均不参与危险编号。
        kind = 'passage_blocked' if status=='受阻' else 'space_unknown'
        hit = row['stop'].get('hit')
        if hit and status=='受阻':
            col = hit[1]
            left,right = row['walls']
            xx = self.space.x[hit[0],col]
            if abs(xx-left)<=self.space.step:
                kind = 'left_wall'
            elif abs(xx-right)<=self.space.step:
                kind = 'right_wall'
        row['risk_id'] = (*row['key'],kind)
        self.last_hazard = row['risk_id']
        return dict(row,status=status,reason=reason,priority='emergency',
                    proposal='停下，前方受阻。' if status=='受阻' else '停下，通路还没看清。')

    def allow(self,row,reason,check,text=None):
        if self.stopped and row['t']-self.safe_since<self.limits.warning_time and not row['stationary_review']:
            self.returned = False
            return dict(row,side=None,status='未知',reason='停步后重新核对趋势',priority='emergency',
                        risk_id=self.last_hazard or row['risk_id'],
                        proposal='停下，通路还没看清。',along=False,rejoined=False)
        if self.stopped and not text:
            text = '通路已重新确认，可以继续。'
        self.stopped = False
        return dict(row,status='可通行',reason=reason,proposal=text,
                    deadline=min(row['deadline'],check['issue_before_s'],row['stop']['issue_before_s']))
