"""把千问在彩色图里选中的对象，和同组三帧的本地立体表面对应。"""
import asyncio
import base64
import json
import re
import time

import cv2
import numpy as np

from cloud_voice import CloudVoice, CloudError
from config import session_config
from floor_obstacle import FloorObstacle

TARGET_OVERLAP = .48
CHAIR_NAMES = ('椅','椅子','办公椅','办公椅子')


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w*h
    return intersection / max(1, (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection)


def surfaces(frame, cal):
    detector = FloorObstacle(cal['depth'])
    items = detector.candidate(frame['raw'], cal['depth_scale_m'], all_surfaces=True) or []
    out = []
    ext, color = cal['depth_to_color'], cal['color']
    rot = np.array(ext['rotation']).reshape(3, 3, order='F')
    for item in items:
        points = item['points']
        xyz = points @ rot.T + ext['translation']
        if np.min(xyz[:, 2]) <= 0:
            continue
        uv = xyz[:, :2]/xyz[:, 2:3]*[color['fx'],color['fy']] + [color['cx'],color['cy']]
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        if (lo < 0).any() or (hi >= [640,480]).any() or (hi-lo < 15).any():
            continue
        x = points[:,0]
        position = 'side'
        if x.min() <= 0 <= x.max():
            position = 'center' if np.count_nonzero(np.abs(x)<.04) >= 6 else 'uncertain'
        out.append(dict(box=[*lo.tolist(),*hi.tolist()], z=item['axialDistanceM'], position=position,
                        depth_box=item['bbox'], band=item['depthBandM'],
                        range_m=float(np.median(np.linalg.norm(xyz, axis=1)))))
    return out


def unique_surface(box, candidates, threshold):
    matches = [s for s in candidates if overlap(box,s['box']) >= threshold]
    return matches[0] if len(matches)==1 else None


def surface_evidence(snapshot, box):
    if not snapshot or not box:
        return None
    scores = [overlap(box, item['box']) for item in snapshot['candidates']]
    return dict(surfaces=len(scores), matching=sum(score >= TARGET_OVERLAP for score in scores),
                best_overlap=round(max(scores, default=0), 3))


def snapshot(batch):
    session, frames, cal = batch
    last = frames[-1]
    rgb = last['rgb']
    ok, jpeg = cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,78])
    if not ok:
        raise ValueError('图像编码失败')
    candidates = []
    if len(frames)==3 and 0 < last['observed_ns']-frames[0]['observed_ns'] < 500_000_000:
        groups = [surfaces(f,cal) for f in frames]
        for current in groups[-1]:
            prior = [unique_surface(current['box'],items,.55) for items in groups[:-1]]
            if all(p and abs(p['z']-current['z'])<.15 and p['position']==current['position'] for p in prior):
                candidates.append(current)
    return dict(session=session, stamp=last['observed_ns'], depth_seq=last['depth_frame'],
                rgb=rgb, raw=last['raw'], scale=cal['depth_scale_m'], jpeg=jpeg.tobytes(), candidates=candidates,
                depth_frames=frames, calibration=cal)


def view_change(a, b, box=None):
    if box:
        x,y,r,s = map(int,box)
        a,b=a[y:s,x:r],b[y:s,x:r]
    a,b=(cv2.resize(im,(32,24),interpolation=cv2.INTER_AREA).astype(np.float32) for im in (a,b))
    return float(np.abs(a-b).mean()/255)


def decide(old, current, selection, *, measure=False):
    now=time.monotonic_ns()
    if (not current or old['session'] != current['session'] or not 0<=now-old['stamp']<8_000_000_000
            or not old['stamp']<=current['stamp']<=now or now-current['stamp']>=500_000_000):
        return 'target_changed'
    if view_change(old['rgb'],current['rgb'])>.055:
        return 'target_changed'
    state = selection['state']
    if state!='found':
        return 'target_which' if state=='ambiguous' else 'target_missing'
    box=selection['box']
    if view_change(old['rgb'],current['rgb'],box)>.065:
        return 'target_changed'
    a=unique_surface(box,old['candidates'],TARGET_OVERLAP)
    b=unique_surface(box,current['candidates'],TARGET_OVERLAP)
    if not a or not b:
        return 'target_uncertain'
    if a['position']!=b['position'] or abs(a['z']-b['z'])>.15 or overlap(a['box'],b['box'])<.60:
        return 'target_changed'
    if measure:
        if old['depth_seq']==current['depth_seq']:
            return 'distance_unknown'
        if abs(a['range_m']-b['range_m']) > .08:
            return 'target_changed'
        return 'distance_measured' if .3 <= b['range_m'] < 9.95 else 'distance_unknown'
    return 'target_'+b['position']


def _depth_in_target(frame, cal, box):
    """将深度点投影到彩图，测量目标框内与两侧背景分离的表面。"""
    raw = frame['raw']
    step = 4
    yy, xx = np.mgrid[:raw.shape[0]:step, :raw.shape[1]:step]
    depths = raw[::step, ::step] * cal['depth_scale_m']
    valid = (depths >= .3) & (depths <= 6)
    py, px, z = yy[valid], xx[valid], depths[valid]
    intr = cal['depth']
    points = np.column_stack(((px-intr['cx'])*z/intr['fx'], (py-intr['cy'])*z/intr['fy'], z))
    ext = cal['depth_to_color']
    color = cal['color']
    rotation = np.asarray(ext['rotation']).reshape(3,3,order='F')
    xyz = points @ rotation.T + ext['translation']
    color_z = xyz[:,2]
    projectable = color_z > 0
    u = xyz[:,0]/np.where(projectable,color_z,1)*color['fx'] + color['cx']
    v = xyz[:,1]/np.where(projectable,color_z,1)*color['fy'] + color['cy']
    x, y, right, bottom = box
    width, height = right-x, bottom-y
    row = projectable & (v >= y+.2*height) & (v <= bottom-.2*height)
    core = row & (u >= x+.2*width) & (u <= right-.2*width)
    min_points = max(30, .25*(.6*width)*(.6*height)/step**2)
    if np.count_nonzero(core) < min_points:
        return None
    center = np.median(color_z[core])
    surface = core & (np.abs(color_z-center) <= .08)
    if np.count_nonzero(surface) < max(min_points,.7*np.count_nonzero(core)):
        return None
    for edge,side in ((x,-1),(right,1)):
        offset = (u-edge)*side
        flank = row & (offset >= .04*width) & (offset <= .25*width)
        if np.count_nonzero(flank) < 12 or np.count_nonzero(flank & (color_z > center+.16)) < .7*np.count_nonzero(flank):
            return None
    return dict(box=box, pixels=(py[surface],px[surface]),
                range_m=float(np.median(np.linalg.norm(xyz[surface],axis=1))))


def target_depth_measurement(old, current, box):
    # 仅在目标已通过彩色定位与画面一致性检查、地面方法缺候选时使用。
    # 前后两组各需连续三帧，且本次至少有一帧来自定位之后。
    if old['depth_seq'] == current['depth_seq']:
        return None
    if any(sum(overlap(box,s['box'])>=TARGET_OVERLAP for s in view['candidates'])>1 for view in (old,current)):
        return None
    measurements = {}
    for view in (old,current):
        frames = view.get('depth_frames', ())
        if len(frames)!=3 or not 0 < frames[-1]['observed_ns']-frames[0]['observed_ns'] < 500_000_000:
            return None
        for frame in frames:
            seq = frame['depth_frame']
            if seq not in measurements:
                observation = _depth_in_target(frame,view['calibration'],box)
                if observation is None:
                    return None
                measurements[seq] = observation
    if len(measurements)<4 or max(m['range_m'] for m in measurements.values()) - min(
            m['range_m'] for m in measurements.values()) > .08:
        return None
    return measurements[current['depth_seq']]


def horizontal_edge(box, image):
    # 框外至少需要有一侧背景采样带的起始位置，才能靠两侧背景分离目标。
    margin = .04 * (box[2]-box[0])
    return box[0] <= margin or box[2] >= image.shape[1]-1-margin


def chair_edge_prompt(boxes, image_width, fallback='distance_edge'):
    # 同侧的彩色定位能支持转动镜头重新取景，即使各把椅子缺深度的原因不同。
    if boxes and all(b[2] <= image_width/2 or
                     (b[0] <= .04*(b[2]-b[0]) and b[2] < image_width*.75) for b in boxes):
        return 'chairs_edge_left'
    if boxes and all(b[0] >= image_width/2 or
                     (b[2] >= image_width-1-.04*(b[2]-b[0]) and b[0] > image_width*.25) for b in boxes):
        return 'chairs_edge_right'
    return fallback


def chair_position(box, boxes, shape):
    """选一个能在当前候选中区分这把椅子的画面位置。"""
    centers = [((b[0]+b[2])/2/shape[1],(b[1]+b[3])/2/shape[0]) for b in boxes]
    index = boxes.index(box)
    x,y = centers[index]
    peers = [p for i,p in enumerate(centers) if i!=index]
    def column(x):
        return 'chair_left' if x < 1/3 else ('chair_right' if x > 2/3 else 'chair_middle')
    if not peers and (y<1/3 or y>2/3):
        return 'chair_upper' if y<1/3 else 'chair_lower'
    if all(column(px)!=column(x) and abs(x-px)>.08 for px,_ in peers):
        return column(x)
    if all(y+.10<py for _,py in peers):
        return 'chair_upper'
    if all(y-.10>py for _,py in peers):
        return 'chair_lower'
    return None


def measure_chairs(first, current, group, mode, noun):
    """同批彩深帧逐把量可见座椅。未量全、读数过近时只报告具体椅子的实测值。"""
    result = dict(selection=dict(state='unmeasured'), prompt='chairs_unmeasured', method=None,
                  surface=None, prefix=None, suffix=None, checks=[], ranking_confirmed=False)
    scene = decide(first,current,dict(state='missing'),measure=True)
    if scene=='target_changed' or group.get('state')=='missing':
        result['prompt'] = scene if scene=='target_changed' else 'target_missing'
        return result
    if group.get('state')!='chairs':
        return result
    items = group['items']
    all_boxes = [i['box'] for i in items]
    measured = []
    for i,chair in enumerate(items):
        box = chair['box']
        check = dict(name=chair['name'],box=box,distance_m=None)
        result['checks'].append(check)
        if not matches_subject(chair['name'],noun,named=True):
            check['reason']='different_object'
            continue
        if any(overlap(box,other)>=TARGET_OVERLAP for j,other in enumerate(all_boxes) if i!=j):
            check['reason']='overlapping_targets'
            continue
        decision = decide(first,current,chair,measure=True)
        if decision=='target_changed':
            result['prompt'] = decision
            return result
        surface = None
        if decision=='distance_measured':
            surface = unique_surface(box,current['candidates'],TARGET_OVERLAP)
            method = 'floor_surface'
        elif decision in ('target_uncertain','distance_unknown'):
            surface = target_depth_measurement(first,current,box)
            method = 'target_depth'
        if surface is None:
            check['reason']='frame_edge' if horizontal_edge(box,current['rgb']) else 'depth_unmatched'
            continue
        check.update(distance_m=round(surface['range_m'],3),method=method)
        position = chair_position(box,all_boxes,current['rgb'].shape)
        measured.append((surface['range_m'],i,surface,method,position))
    if not measured:
        if result['checks'] and all(c.get('reason')=='frame_edge' for c in result['checks']):
            result['prompt']='distance_edge'
        return result
    measured.sort(key=lambda m:(m[0],m[1]))
    # 单个框能给出本把椅子的距离，却没有另一把实测椅子供比较。
    ranked = (group['complete'] and len(measured)==len(items) and len(measured)>=2
              and measured[1][0]-measured[0][0]>.16)
    # 最近和任一能测到的椅子是两个问题。没有参照位置的读数不能指给用户。
    choice = measured[0] if mode=='nearest' else next((m for m in measured if m[4]),measured[0])
    _,index,surface,method,position = choice
    if position is None:
        result['prompt']='target_which'
        return result
    result.update(selection=items[index],prompt='distance_measured',surface=surface,method=method,
                  prefix=position,ranking_confirmed=mode=='nearest' and ranked,
                  suffix='chair_rank_unknown' if mode=='nearest' and not ranked else None)
    return result


def color_snapshot(frame, session):
    stamp,jpeg=frame
    bgr=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape!=(480,640,3):
        return None
    return dict(session=session, stamp=round(stamp*1e9), rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),
                jpeg=jpeg, candidates=[], depth_seq=None)


def same_appearance(reference, current, box):
    # 云端给出的名称只是候选。连续追问还要与用户刚才问到的画面核对。
    rgb, previous_box = reference
    def patch(image, bounds):
        x,y,right,bottom = map(int,bounds)
        pad_x, pad_y = (right-x)//8, (bottom-y)//8
        crop = image[y+pad_y:bottom-pad_y,x+pad_x:right-pad_x]
        return cv2.resize(crop,(16,16),interpolation=cv2.INTER_AREA).astype(np.float32)
    old = patch(rgb,previous_box if previous_box is not None else box)
    new = patch(current,box)
    shift = np.median(new-old,axis=(0,1))
    return (np.ptp(shift)<=42 and np.mean(np.abs(new-old))<=42)


def still_supported(claim, batch, *, measure=False):
    if not batch or batch[0]!=claim[0]['session']:
        return False
    old,item=claim
    latest=batch[1][-1]
    age=time.monotonic_ns()-latest['observed_ns']
    if not 0<=age<500_000_000 or view_change(old['rgb'],latest['rgb'],item['box'])>.065:
        return False
    if measure and 'pixels' in item:
        rows, cols = item['pixels']
        original = old['raw'][rows,cols]*old['scale']
        new = latest['raw'][rows,cols]*old['scale']
        close = (new>=.3) & (np.abs(new-original)<=.08)
        return bool(np.count_nonzero(close)>=.75*len(original)
                    and np.median(np.abs(new[close]-original[close]))<=.06)
    x,y,r,b=item['depth_box']
    original=old['raw'][y:b:4,x:r:4]*old['scale']
    new=latest['raw'][y:b:4,x:r:4]*old['scale']
    lo,hi=item['band']
    valid=(original>=lo)&(original<=hi)
    close = valid & (new>=lo) & (new<=hi) & (np.abs(new-original)<.12)
    if not valid.any() or np.count_nonzero(close)<.65*valid.sum():
        return False
    return not measure or float(np.median(np.abs(new[close]-original[close]))) <= .06


def parse_selection(text):
    m=re.fullmatch(r'\s*(?:```(?:json)?\s*)?(\{.*\})(?:\s*```)?\s*',text,re.S)
    if not m:
        raise ValueError('目标定位格式错误')
    obj=json.loads(m[1])
    state=obj.get('state')
    if state=='chairs':
        items=obj.get('items')
        total=obj.get('total')
        if not isinstance(items,list) or not 1<=len(items)<=6 or type(total) is not int or total<len(items):
            raise ValueError('椅子候选数量无效')
        parsed=[_found(i) for i in items]
        return dict(state=state,items=parsed,complete=total==len(items) and obj.get('complete') is True)
    if state == 'ambiguous':
        result = dict(state=state)
        items = obj.get('choices')
        if (isinstance(items,list) and len(items)==2 and
                all(isinstance(i,dict) and isinstance(i.get('name'),str) and 0<len(i['name'])<=24
                    and i.get('side') in ('left','center','right','other') for i in items)):
            result['choices'] = [dict(name=i['name'],side=i['side']) for i in items]
        return result
    if state == 'missing':
        return dict(state=state)
    if state!='found':
        raise ValueError('目标定位状态无效')
    return _found(obj)


def _found(obj):
    if not isinstance(obj,dict):
        raise ValueError('目标定位无效')
    box=obj.get('bbox')
    name=obj.get('name')
    if (not isinstance(name,str) or not 0<len(name)<=24 or not isinstance(box,list)
            or len(box)!=4 or any(type(n) is not int for n in box)
            or not (0<=box[0]<box[2]<=1000 and 0<=box[1]<box[3]<=1000)):
        raise ValueError('目标定位无效')
    pixel_box=[n*k for n,k in zip(box,(.64,.48,.64,.48))]
    if pixel_box[2]-pixel_box[0]<4 or pixel_box[3]-pixel_box[1]<4:
        raise ValueError('目标太小')
    result = dict(state='found', name=name, box=pixel_box)
    if type(obj.get('chair_count')) is int and obj['chair_count'] >= 0:
        result['chair_count'] = obj['chair_count']
    return result


class MissingFrame(Exception):
    """取图已关闭或当前帧已失效。"""


class MissingDepth(Exception):
    """有彩色画面，但本轮没有可用于测距的深度。"""


def main_subject(description):
    """仅在说明明确区分主体和陪衬时提出指代候选，实体仍由当前画面确认。"""
    parts = re.split(r'[，,。；;]\s*(?:(?:它们?|其)(?:的)?|画面)?'
                     r'(?:旁边|一旁|背景(?:里|中)?|[左右](?:手边|边|侧)|后(?:面|方))'
                     r'(?:还|也|另外)?(?:有|是|放着|摆着|可见|能?看[见到])', description, maxsplit=1)
    if len(parts) != 2:
        return ''
    main = parts[0].strip()
    if not main or re.search(r'[、和与或]|以及|分别|另外|还有|各有|左[边侧]|右[边侧]|没有|看不清',main):
        return ''
    several = re.search(r'(?:[二两三四五六七八九十几多]|[2-9]\d*)[个件把张只台辆堆摞组]',main)
    stack = re.search(r'叠着|叠放|叠在一起|叠起来|堆在一起|摞着|摞在一起|成一摞|一摞',main)
    if several and (not stack or re.search(r'[两二三几多2-9][堆摞组]|分开|分散',main)):
        return ''
    return main


def object_noun(name):
    noun = re.sub(r'(?:堆|组|摞)$', '', name.rsplit('的', 1)[-1])
    noun = re.sub(r'^(?:[一两二三几\d]+[个堆摞层组]|堆叠|叠放)+', '', noun)
    return re.sub(r'^(?:深|浅)?(?:黑|白|棕|褐|黄|红|绿|蓝|灰|橙|紫)色', '', noun)


def matches_subject(name, subject, *, named=False):
    # 不能因陪衬的框也匹配深度，就把它当成此前的主体。
    noun = object_noun(name)
    if named:
        # “纸箱旁边的椅子”点名的是椅子，关系描述中的“纸箱”不能算作匹配。
        head = object_noun(subject)
        if head in ('椅','椅子') and noun.endswith(('椅','椅子')):
            return True
        if head in ('箱子','纸箱子') and noun in ('箱子','纸箱','纸箱子'):
            return True
        return bool(noun and head and (noun==head or (head=='纸箱' and noun in ('箱子','纸箱子'))
                                       or (head=='办公椅' and noun in ('椅子','办公椅子'))))
    return bool(noun and (noun in subject or (noun == '箱子' and '纸箱' in subject)
                          or (noun == '纸箱' and subject == '箱子')
                          or (noun in CHAIR_NAMES and (subject in CHAIR_NAMES or '办公椅' in subject or '椅子' in subject))))


def parallel_targets(description):
    """左右并列、尚未选定其中一个时，“它”没有唯一所指。"""
    return bool(re.search(r'一左一右|左右各|左[边侧].{0,35}[，,；;]\s*(?:而)?右[边侧]|'
                          r'右[边侧].{0,35}[，,；;]\s*(?:而)?左[边侧]', description))


def bare_chair_question(question):
    return bool(re.fullmatch(r'(?:请问|请|帮我|给我|看看|看一下|眼前|正前方)*(?:椅子|办公椅|椅)'
                             r'(?:(?:现在|目前)?(?:(?:距离?|离)(?:我|镜头|相机)|还有)?'
                             r'(?:约|大约|大概|有)?(?:多远|都远|几米|多少米)[啊呀呢吗吧]*)?',question))


def choice_prompt(subject, focus, choices):
    if not choices and parallel_targets(subject):
        return 'target_left_right'
    if not choices and re.search(r'叠|摞|堆在一起',focus):
        return 'target_stack_choice'
    names = '、'.join(item['name'] for item in choices) or subject
    if re.search(r'纸箱|纸盒',names) and '椅' in names:
        return 'target_carton_chair'
    sides = {item['side'] for item in choices}
    if sides == {'left','right'}:
        return 'target_left_right'
    if sides == {'left','center'}:
        return 'target_left_middle'
    if sides == {'center','right'}:
        return 'target_middle_right'
    return 'target_which'


async def locate(http, take_image, question, context, image_sent, *, focus='', chair_group=False):
    # 独立的纯文本识别会话，模型只选对象；声音和空间结论由盒端控制。
    instruction=('仅用当前图片定位用户所问的目标，不判断通行或估计距离。明确名称、方位或上下层时按用户的选择。'
                 'question 来自语音转写。个别字同音或漏字时，结合 prior 和当前图片确认所指；有多个合理对象就澄清。'
                 '他、她、它同音。prior_focus 是上一句明确描述的主体，若提供，请在当前图片中确认它，name 用主体里的简短名词。'
                 '旁边或背景里的其他物体不参与这种指代。上一句把实际相接、叠放的一摞物体当作整体时，'
                 '返回这个整体的紧致外框；用户指定上层或下层则只框指定物体。'
                 '同类物体分开放、同时有几组、并列物体没有唯一指代，或无法确定所指时，返回 {"state":"ambiguous"}；'
                 '如果能指出两个实际可见的候选，加 choices 数组，每个含 name 和 side，side 用 left/center/right/other。'
                 '用户明确说靠前、靠后或最近时，按这个条件辨认。没有给出条件时，不得仅按出现顺序、最近或居中猜选。'
                 '原目标已经不在时，不用旁边的物体替代。'
                 '目标不存在返回 {"state":"missing"}。找到时返回 {"state":"found","name":"物体名称",'
                 '"bbox":[左,上,右,下]}。坐标为整张图归一化到0到1000的整数。只输出JSON。')
    count_chairs = not focus and bare_chair_question(question)
    if count_chairs:
        instruction += ('这次用户只说了椅子，未指定哪一把。请先数清画面中可分辨的椅子，把数量填入 chair_count。'
                        '能区分两把或更多时必须回复 ambiguous。只有明确只有一把时才回复 found 并加 chair_count 为 1。')
    if chair_group:
        instruction = ('找出当前图片中符合 question 所说类别的每一把椅子，包括只露出一部分的。每把单独给一个紧致外框。'
                       '不估计距离，不挑最近，不省略远处或贴边的椅子。只输出 JSON，不得解释。'
                       '没有椅子返回 {"state":"missing"}。有椅子时格式为 {"state":"chairs","total":2,'
                       '"complete":true,"items":[{"name":"椅子","bbox":[左,上,右,下]},'
                       '{"name":"椅子","bbox":[左,上,右,下]}]}。total 填实际可见数量，最多给六个框。'
                       'complete 只在确定所有可辨认的椅子都单独框出时填 true。坐标为整图归一化的 0 到 1000 整数。')
    settings = session_config()
    settings.update(modalities=['text'], instructions=instruction)
    cloud=CloudVoice(http, settings=settings)
    try:
        async with asyncio.timeout(9):
            ws=await cloud._connect()
            await ws.send_json(dict(type='input_audio_buffer.append',audio=base64.b64encode(bytes(6400)).decode()))
            image=await take_image()
            await ws.send_json(dict(type='input_image_buffer.append',image=base64.b64encode(image).decode()))
            await image_sent()
            await ws.send_json(dict(type='input_audio_buffer.commit'))
            await cloud._wait(ws,'input_audio_buffer.committed')
            referent = re.sub(r'^(那(?:么)?)?[他她它](?=会|挡|拦|在|是不是|离|距|有|多|几)',
                              r'\1刚才说的对象', question) if context else question
            request = (dict(question='在当前图中找出 prior_focus 指定的物体或整体。',prior_focus=focus)
                       if focus else dict(question=referent, prior=context))
            if chair_group:
                noun = '办公椅' if '办公椅' in question else '椅子'
                request = dict(question=f'逐一列出图中可辨认的每把{noun}，包括边缘的。请返回总数以及每把椅子的独立外框。')
            await ws.send_json(dict(type='conversation.item.create',item=dict(type='message',role='user',
                content=[dict(type='input_text',text=json.dumps(request,ensure_ascii=False))])))
            await ws.send_json(dict(type='response.create'))
            result=(await cloud._wait(ws,'response.done'))['response']
            usage=(result.get('usage') or {}).get('input_tokens_details') or {}
            if result.get('status')!='completed' or usage.get('video_tokens',0)<=0:
                raise CloudError('目标图片未得到确认')
            answer=''.join(c.get('text','') for item in result.get('output',[]) for c in item.get('content',[]))
            selection = parse_selection(answer)
            if count_chairs and selection['state']=='found' and selection.get('chair_count')!=1:
                return dict(state='ambiguous')
            return selection
    finally:
        await cloud.close()
