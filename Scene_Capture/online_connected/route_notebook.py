"""按扫描批次保存眼镜轨迹、路线地标和有原始深度依据的间距。"""
import hashlib
import bisect
from collections import OrderedDict
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import threading
from datetime import datetime, timezone
import uuid

import cv2
import numpy as np


SCHEMA = 5
EDIT_LOCK = threading.RLock()
ROUTES=OrderedDict()
SESSION = re.compile(r'[0-9]{8}_[0-9]{6}_(?:live|paced_replay|shared_replay|pc_refined)_[0-9a-f]{8}')


class RevisionConflict(ValueError):
    pass


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def session_folder(root, name):
    if not isinstance(name, str) or not SESSION.fullmatch(name):
        raise ValueError('扫描编号无效')
    base = Path(root).resolve()
    folder = (base / name).resolve()
    if folder.parent != base or not (folder / 'summary.json').is_file():
        raise ValueError('找不到已保存的扫描记录')
    return folder


def movement_support(points):
    """用同段位置变化估计位移方向。视线和位移方向各自保存。"""
    for index,point in enumerate(points):
        start=index
        while start>0 and points[start-1].get('trace_segment',points[start-1]['segment'])==point.get('trace_segment',point['segment']) and point['stamp_s']-points[start-1]['stamp_s']<=1.65:
            start-=1
        window=points[start:index+1]
        point['movement']='位移依据不足'
        point['travel_direction']=None
        if len(window)<3:continue
        dt=window[-1]['stamp_s']-window[0]['stamp_s']
        locations=np.asarray([p['xyz_m'] for p in window])
        delta=locations[-1]-locations[0]
        distance=np.linalg.norm(delta)
        path=np.linalg.norm(np.diff(locations,axis=0),axis=1).sum()
        turn=math.degrees(math.acos(float(np.clip(np.dot(window[0]['look'],point['look']),-1.,1.))))
        if dt>=.65 and distance>=.22 and distance>=.68*path and distance/dt<2.5:
            point.update(movement='连续位移估计',travel_direction=(delta/distance).tolist())
        elif distance<.12 and turn>=12:
            point['movement']='视线转动，平移较小'


def observed_track(nodes,world,rows):
    """在两个已优化机位间保存实际定位成功的原帧。只平滑地图坐标校正，机位来自本帧视觉。"""
    root={p['frame']:p for p in nodes}
    times=[p['stamp_s'] for p in nodes]
    raw={r['frame']:np.asarray(r['pose']).reshape(4,4) for r in rows if r.get('tracking') and r.get('pose') is not None}
    corrections={n:world[n]@np.linalg.inv(raw[n]) for n in world if n in raw}
    known={}
    for i,(a,b) in enumerate(zip(nodes,nodes[1:])):
        na,nb=a['frame'],b['frame']
        if na not in corrections or nb not in corrections or a['segment']!=b['segment'] or b['stamp_s']-a['stamp_s']>2:continue
        left,right=corrections[na],corrections[nb]
        vector=cv2.Rodrigues(left[:3,:3].T@right[:3,:3])[0]
        if np.linalg.norm(vector)>math.radians(5):continue
        known[i]=(left,right,vector)
    trace=[];segment=0;first=nodes[0]['stamp_s']-nodes[0]['elapsed_s']
    for row in rows:
        n=row['frame'];t=row['source_stamp_s']
        if n in root:
            point=dict(root[n],pose_source='优化机位',anchor_frames=[n])
        else:
            if n not in raw or row.get('inliers',0)<25:continue
            i=bisect.bisect_left(times,t)-1
            if i not in known:continue
            a,b=nodes[i:i+2];left,right,vector=known[i];pose=raw[n]
            pl=left@pose;pr=right@pose
            residual=float(np.linalg.norm(pl[:3,3]-pr[:3,3]))
            if residual>.10:continue
            alpha=(t-times[i])/(times[i+1]-times[i])
            transform=np.eye(4);transform[:3,:3]=left[:3,:3]@cv2.Rodrigues(alpha*vector)[0]
            transform[:3,3]=(1-alpha)*left[:3,3]+alpha*right[:3,3]
            fixed=transform@pose
            point=dict(frame=n,stamp_s=t,elapsed_s=t-first,xyz_m=fixed[:3,3].tolist(),look=fixed[:3,2].tolist(),
                       up=(-fixed[:3,1]).tolist(),segment=a['segment'],pose_source='实拍帧视觉定位',
                       anchor_frames=[a['frame'],b['frame']],anchor_residual_m=residual)
        if trace and (point['segment']!=trace[-1]['segment'] or t-trace[-1]['stamp_s']>.7):segment+=1
        point['trace_segment']=segment
        trace.append(point)
    movement_support(trace)
    return trace


def build_route(folder):
    """最终地图机位和跟踪记录按原帧精确关联。失跟后的位移不补线。"""
    summary = read_json(folder / 'summary.json')
    if summary.get('phase') != 'finished':
        raise ValueError('请先结束采集并保存')
    graph = read_json(folder / 'graph.json')
    poses = {}
    for number, values in graph['poses']:
        matrix = np.asarray(values, dtype=float).reshape(4, 4)
        if number in poses or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
            raise ValueError('地图机位重复或坐标无效')
        rotation=matrix[:3,:3]
        if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-3) or abs(np.linalg.det(rotation)-1)>.001:
            raise ValueError('地图机位的旋转无效')
        poses[number] = matrix
    source = folder / 'tracking.jsonl'
    if not source.is_file() or not poses:
        raise ValueError('这份记录缺少逐帧定位依据或地图机位')
    tracking_bytes = source.read_bytes()
    version_source = json.dumps(sorted(graph['poses']), separators=(',', ':'), allow_nan=False).encode()
    version = hashlib.sha256(version_source + b'\n' + hashlib.sha256(tracking_bytes).digest()).hexdigest()
    previous = None
    first_stamp = None
    segment = 0
    gap_reason = None
    seen = set()
    points = []
    intervals = []
    gap_start = None
    valid_count = 0
    rows=[json.loads(line) for line in tracking_bytes.splitlines()]
    for row in rows:
        number = int(row['frame'])
        stamp = float(row['source_stamp_s'])
        if not math.isfinite(stamp):
            raise ValueError('无效时间戳')
        if first_stamp is None:
            first_stamp = stamp
        if previous is not None and (stamp <= previous or stamp - previous > 1.0):
            gap_reason = '时间不连续'
            intervals.append({'start_s':previous-first_stamp,'end_s':stamp-first_stamp,'reason':gap_reason})
        previous = stamp
        if not row.get('tracking'):
            if gap_start is None:
                gap_start = stamp
            gap_reason = '定位中断'
            continue
        valid_count += 1
        if gap_start is not None:
            intervals.append({'start_s':gap_start-first_stamp,'end_s':stamp-first_stamp,'reason':'定位中断'})
            gap_start = None
        if row.get('relocalized'):
            gap_reason = '重新定位'
        if number not in poses:
            continue
        if number in seen:
            raise ValueError('原帧号重复，无法唯一定位地图机位')
        seen.add(number)
        if points and stamp - points[-1]['stamp_s'] > 2:
            gap_reason = gap_reason or '地图机位采样稀疏'
        if gap_reason and points:
            segment += 1
        matrix = poses[number]
        points.append({'frame':number, 'stamp_s':stamp, 'elapsed_s':stamp-first_stamp,
                       'xyz_m':matrix[:3,3].tolist(), 'look':matrix[:3,2].tolist(),'up':(-matrix[:3,1]).tolist(),
                       'segment':segment, 'break_reason':gap_reason})
        gap_reason = None
    if seen != poses.keys():
        raise ValueError('最终地图中有机位无法对应到有效跟踪帧')
    if gap_start is not None:
        intervals.append({'start_s':gap_start-first_stamp,'end_s':previous-first_stamp,'reason':'片尾失跟'})
    movement_support(points)
    track=observed_track(points,poses,rows)
    valid_times=[r['source_stamp_s']-first_stamp for r in rows if r['tracking']]
    raw_origin=rows[0].get('input_metadata',{}).get('original_rgb_ms')
    if raw_origin is None and (folder/'paced-input.jsonl').is_file():
        with (folder/'paced-input.jsonl').open(encoding='utf8') as stream:
            raw_origin=next((p['original_ms'] for p in map(json.loads,stream) if int(p['frame'])==rows[0]['frame']),None)
    original_start=first_stamp if raw_origin is None else raw_origin/1000
    gaps_between=[{'start_s':a,'end_s':b} for a,b in zip(valid_times,valid_times[1:]) if b-a>.45]
    refined=summary.get('mode')=='pc_refined'
    return {'schema':SCHEMA, 'session':folder.name, 'map_version':version, 'coordinate':'PC refined world (m)' if refined else 'RTAB-Map world (m)',
            'origin':'电脑全局优化并经原深度核验的实拍机位' if refined else '优化后的采集相机中心',
            'source_mode':summary.get('mode'),'original_capture':summary.get('original_capture'), 'points':points,
            'unit':'m','navigation_verified':False,'observed_track':track,
            'observed_segments':len({r['trace_segment'] for r in track}),
            'original_start_s':original_start,'during_max_gap_s':max((b-a for a,b in zip(valid_times,valid_times[1:])),default=0.),
            'short_gap_max_s':max((b-a for a,b in zip(valid_times,valid_times[1:]) if b-a<=.45),default=0.),
            'between_confirmed_frames':gaps_between,
            'segment_count':segment+1, 'gaps':intervals, 'valid_tracking_frames':valid_count,
            'start_stamp_s':first_stamp, 'duration_s':previous-first_stamp}


def saved_route(folder,*,read_only=False):
    path = folder / 'route_review' / 'route.json'
    with EDIT_LOCK:
        evidence=path.parent/'recovery.json'
        key=str(folder.resolve())
        def signature():
            files=[]
            for src in (folder/'summary.json',folder/'graph.json',folder/'tracking.jsonl',evidence):
                try:stat=src.stat()
                except FileNotFoundError:files.append(None);continue
                files.append((stat.st_ino,stat.st_size,stat.st_mtime_ns))
            return tuple(files)
        state=signature()
        if key in ROUTES and ROUTES[key][0]==state and path.is_file():
            ROUTES.move_to_end(key)
            return ROUTES[key][1] if read_only else deepcopy(ROUTES[key][1])
        route = build_route(folder)
        route['reviewed_points']=[]
        route['review_pending']=[]
        route['supplement_version']=None
        if evidence.is_file():
            raw=evidence.read_bytes()
            recovery=json.loads(raw)
            if recovery.get('map_version')==route['map_version'] and Path(recovery['run']).name==folder.name:
                original_ids={p['frame'] for p in route['points']}
                seen=set()
                for observation in recovery['accepted']:
                    frame=observation['frame'];anchors=observation['anchors']
                    if frame in original_ids or frame in seen or len(set(anchors))<2 or not set(anchors)<=original_ids:
                        raise ValueError('补建帧或原始锚点身份不符')
                    matrix=np.asarray(observation['pose'],dtype=float).reshape(4,4)
                    if not np.isfinite(matrix).all() or not np.allclose(matrix[3],[0,0,0,1]):raise ValueError('补建机位无效')
                    seen.add(frame)
                    if frame in recovery.get('common_disagreement',[]):
                        route['review_pending'].append({'frame':frame,'reason':'两种独立复查的机位不一致'});continue
                    route['reviewed_points'].append({'frame':frame,'original_stamp_s':observation['stamp_s'],
                         'elapsed_s':observation['stamp_s']-route['original_start_s'],
                         'xyz_m':matrix[:3,3].tolist(),'source_anchors':anchors,
                         'agreement_m':observation['anchor_difference_m'],'hops':observation.get('hops',0),
                         'method':observation.get('method','双向实拍彩深核验')})
                route['supplement_version']=hashlib.sha256(raw).hexdigest()
                route['reviewed_source_sample_count']=recovery['target_frames']
        added=sorted(r['elapsed_s'] for r in route['reviewed_points']);residual=[];longest=route['short_gap_max_s']
        for gap in route['between_confirmed_frames']:
            a,b=gap['start_s'],gap['end_s']
            ticks=[a,*added[bisect.bisect_right(added,a):bisect.bisect_left(added,b)],b]
            longest=max(longest,max(v-u for u,v in zip(ticks,ticks[1:])))
            residual.extend({'start_s':u,'end_s':v} for u,v in zip(ticks,ticks[1:]) if v-u>.45)
        route['remaining_gaps_over_one_second']=[r for r in residual if r['end_s']-r['start_s']>1.]
        route['after_review_max_gap_s']=longest
        previous=read_json(path) if path.is_file() else {}
        if previous.get('map_version')!=route['map_version'] or previous.get('schema')!=SCHEMA or previous.get('supplement_version')!=route['supplement_version']:
            atomic_file(path, route)
        if signature()==state:
            ROUTES[key]=(state,route if read_only else deepcopy(route))
            ROUTES.move_to_end(key)
            if len(ROUTES)>8:ROUTES.popitem(last=False)
        return route


def catalog(root):
    records = []
    for folder in sorted(Path(root).iterdir(), reverse=True):
        if not SESSION.fullmatch(folder.name) or not (folder/'summary.json').is_file():
            continue
        if not (folder/'tracking.jsonl').is_file() or not (folder/'graph.json').is_file():
            continue
        summary = read_json(folder/'summary.json')
        if summary.get('phase') == 'finished':
            annotation_path=folder/'route_review'/'annotations.json'
            title=read_json(annotation_path).get('name') if annotation_path.is_file() else None
            records.append({'id':folder.name,'name':title,'mode':summary['mode'],'seconds':round(summary['elapsed_s'],1)})
    return records


def photo_sources(folder, route):
    nodes = {p['frame']:p for p in route['points']}
    original_stamps={}
    recording_clock=folder/'paced-input.jsonl'
    if recording_clock.is_file():
        for line in recording_clock.read_text(encoding='utf-8').splitlines():
            entry=json.loads(line)
            original_stamps[int(entry['frame'])]=entry['original_ms']/1000
    bases=[folder/'texture-input']
    extra=folder/'coverage-input'
    origin=extra/'map-origin.json'
    if origin.is_file() and read_json(origin).get('map_version')==route['map_version']:bases.append(extra)
    result={}
    for base in bases:
        metadata=base/'registered'/'metadata.json'
        if not metadata.is_file():continue
        for row in read_json(metadata)['records']:
            number=int(row['frame'])
            if number in result or number not in nodes:continue
            image_path=base/'native'/'detail-frames'/f'{number}-rgb.png'
            depth_path=base/'registered'/'depth'/f'{number}.png'
            expected=original_stamps.get(number,nodes[number]['stamp_s'])
            if abs(float(row['stamp_s'])-expected)<2e-6 and image_path.is_file() and depth_path.is_file():
                result[number]=(base,nodes[number]['elapsed_s'])
    return result


def reference_images(folder,route):
    return [{'frame':n,'elapsed_s':elapsed} for n,(_,elapsed) in
            sorted(photo_sources(folder,route).items(),key=lambda item:item[1][1])]


def checked_name(value):
    if not isinstance(value,str) or not 1 <= len(value.strip()) <= 80:
        raise ValueError('名称须为1至80个字')
    return value.strip()


def source_point(folder, route, frame, pixel):
    """只读已保存的原始有效深度。边缘混合、中心无深度时，保留未知。"""
    sources=photo_sources(folder,route)
    if frame not in sources:
        raise ValueError('所选照片没有同批次地图机位和彩深依据')
    base = sources[frame][0]
    meta = read_json(base/'registered'/'metadata.json')
    native = read_json(base/'native'/'calibration.json')['color']
    k = meta['color']
    if any(abs(value)>1e-7 for value in k.get('coeffs',[])):
        raise ValueError('当前相机需要单独的畸变校准')
    if not isinstance(pixel,list) or len(pixel)!=2 or any(type(v) is not int for v in pixel):
        raise ValueError('端点必须是原图像素')
    x,y = pixel
    if not (0<=x<native['width'] and 0<=y<native['height']):
        raise ValueError('端点超出原图范围')
    u = int((x+.5)*k['width']/native['width'])
    v = int((y+.5)*k['height']/native['height'])
    depth = cv2.imread(str(base/'registered'/'depth'/f'{frame}.png'),cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype!=np.uint16 or depth.shape!=(k['height'],k['width']):
        raise ValueError('深度文件或标定无效')
    z = float(depth[v,u])*.001
    patch = depth[max(0,v-2):v+3,max(0,u-2):u+3]
    valid = patch[(patch>=250)&(patch<=6000)].astype(float)*.001
    if not .25<=z<=6 or len(valid)<6:
        raise ValueError('这个像素缺少有效深度，请换同一物体上的可辨认边缘或换一张照片')
    lo,hi = np.percentile(valid,[10,90])
    if hi-lo>.045+.01*z or abs(z-float(np.median(valid)))>.03+.01*z:
        raise ValueError('端点附近混有前后景深度，请换角度重新选点')
    point = np.array([(u-k['ppx'])*z/k['fx'],(v-k['ppy'])*z/k['fy'],z,1.])
    matrix = np.array(dict(read_json(folder/'graph.json')['poses'])[frame]).reshape(4,4)
    return {'frame':frame,'pixel':pixel,'depth_pixel':[u,v],'depth_m':z,'valid_neighbors':len(valid),
            'depth_spread_m':float(hi-lo),'camera_xyz_m':point[:3].tolist(),'xyz_m':(matrix@point)[:3].tolist()}


def blank_notes(route):
    return {'schema':SCHEMA,'session':route['session'],'map_version':route['map_version'],
            'revision':0,'name':route['session'],'items':[]}


def endpoints(folder,route,frame,pixels,count):
    if not isinstance(pixels,list) or len(pixels)!=count:
        raise ValueError('请在同一张照片上选够端点')
    measured=[]
    for index,pixel in enumerate(pixels,1):
        try:measured.append(source_point(folder,route,frame,pixel))
        except ValueError as error:raise ValueError(f'第{index}点：{error}') from error
    return measured


def sample_distance(points):
    length=math.dist(points[0]['camera_xyz_m'],points[1]['camera_xyz_m'])
    if length<.001:raise ValueError('两个端点重合')
    return length


def cross_section(points,axis):
    """沿独立横向基准测量。前后或上下明显错开的两点不能写成断面宽度。"""
    axis=np.asarray(axis,dtype=float)
    if axis.shape!=(3,) or not np.isfinite(axis).all() or abs(np.linalg.norm(axis)-1)>.001:
        raise ValueError('断面的横向基准无效')
    delta=np.asarray(points[1]['xyz_m'])-points[0]['xyz_m'];straight=sample_distance(points)
    along=float(delta@axis);offset=float(np.linalg.norm(delta-along*axis))
    # 这是所选端点的共线检查；全段最窄位置仍须另有观测。
    tolerance=min(.065,.025+.012*min(p['depth_m'] for p in points),.08*straight)
    if offset>tolerance:
        raise ValueError(f'两点偏离所选横向基准 {offset*100:.1f} 厘米，请在同一断面重新选点')
    return dict(width_m=abs(along),line_distance_m=straight,off_axis_m=offset,
                alignment_tolerance_m=tolerance,axis_world=axis.tolist(),whole_passage_minimum_verified=False)


def establish_axis(folder,route,frame,points,request):
    source=request.get('axis_source','camera_horizontal')
    if source=='camera_horizontal':
        pose=np.asarray(dict(read_json(folder/'graph.json')['poses'])[frame]).reshape(4,4)
        axis=pose[:3,0];reference=[]
    elif source=='measured_line':
        reference=endpoints(folder,route,frame,request.get('axis_pixels'),2)
        if {tuple(p['pixel']) for p in reference}&{tuple(p['pixel']) for p in points}:
            raise ValueError('横向基准需要另外两个可辨认的参考点')
        delta=np.asarray(reference[1]['xyz_m'])-reference[0]['xyz_m'];span=float(np.linalg.norm(delta))
        if span<max(.05,3*max(p['depth_spread_m'] for p in reference)):raise ValueError('基准两点太近，请沿同一直边拉开距离')
        axis=delta/span
    else:raise ValueError('未知的断面基准')
    return dict(cross_section(points,axis),axis_source=source,reference_points=reference)


def notes(folder, route):
    path = folder/'route_review'/'annotations.json'
    if not path.is_file():
        return blank_notes(route)
    saved = read_json(path)
    if saved['session']!=folder.name:raise ValueError('扫描编号与已存标注不符')
    if saved['map_version']!=route['map_version']:
        empty=blank_notes(route)
        empty['name']=saved['name']
        empty['prior_map_version']=saved['map_version']
        empty['prior_item_count']=len(saved['items'])
        return empty
    return saved


def label_summary(route,saved):
    marks=[];objects=[];distances=[]
    for item in sorted(saved['items'],key=lambda v:v['stamp_s']):
        brief={k:item[k] for k in ('id','name','frame','segment')}
        if item['kind']=='waypoint':
            marks.append(dict(brief,role=item.get('role','地标'),xyz_m=item['xyz_m'],
                              anchors=item.get('anchor_frames',[item['frame']])))
        elif item['kind']=='object':
            objects.append(dict(brief,xyz_m=item['endpoints'][0]['xyz_m'],source=item.get('source','人工标注')))
        elif item['kind']=='spacing':
            method=item['measure_type']
            if method=='指定断面净距估计' and not item.get('section'):method='历史两点直线距离，断面待复核'
            distances.append(dict(brief,distance_m=item['distance_m'],measure_type=method,whole_passage_minimum_verified=False,
                             status=item['status'],tape_cm=item.get('tape_cm'),abs_error_cm=item.get('abs_error_cm'),
                             repeats_m=[v['distance_m'] for v in item.get('crossviews',[])]))
    return dict(session=route['session'],map_version=route['map_version'],revision=saved['revision'],unit='m',
                name=saved['name'],route_marks=marks,objects=objects,distances=distances,
                navigation_verified=False,source_mode=route['source_mode'])


def object_proposals(folder,route):
    file=folder/'route_review/object-candidates.json'
    if not file.is_file():return []
    data=read_json(file)
    if data.get('session')!=folder.name or data.get('map_version')!=route['map_version']:return []
    poses={p['frame'] for p in route['points']};items=[]
    for c in data['candidates']:
        obs=c['observations']
        if len({o['frame'] for o in obs if o['frame'] in poses})<2:continue
        original=obs[0]
        items.append(dict(id=c['id'],name=c['name'],frame=original['frame'],pixel=original['pixel'],
            polygon=original['polygon'],score=original['score'],model=data['model'],model_sha256=data['model_sha256'],
            evidence_frames=[o['frame'] for o in obs]))
    return items


def edit(folder, request):
    with EDIT_LOCK:
        route = saved_route(folder,read_only=True)
        saved = notes(folder,route)
        if request.get('map_version')!=route['map_version'] or request.get('revision')!=saved['revision']:
            raise RevisionConflict('记录已更新，重新打开这次扫描后再保存')
        action = request.get('action')
        existing = next((item for item in saved['items'] if item['id']==request.get('id')),None)
        if action=='rename_session':
            saved['name']=checked_name(request.get('name'))
        elif action=='delete':
            if existing is None: raise ValueError('找不到要删除的标注')
            saved['items'].remove(existing)
            if existing.get('candidate_id'):saved.setdefault('candidate_reviews',{})[existing['candidate_id']]='dismissed'
        elif action in ('dismiss_candidate','restore_candidate'):
            cid=request.get('candidate_id')
            if cid not in {r['id'] for r in object_proposals(folder,route)}:raise ValueError('该模型建议不属于当前地图')
            reviews=saved.setdefault('candidate_reviews',{})
            if reviews.get(cid)=='accepted':raise ValueError('该建议已有正式标注，可在已存标注中处理')
            if action=='dismiss_candidate':reviews[cid]='dismissed'
            else:reviews.pop(cid,None)
        elif action=='repeat_spacing':
            if not existing or existing['kind']!='spacing':raise ValueError('找不到待复测的间距')
            frame=request.get('frame')
            if frame==existing['frame']:raise ValueError('复测须选另一个实拍机位')
            pts=endpoints(folder,route,frame,request.get('pixels'),2)
            section=cross_section(pts,existing['section']['axis_world']) if existing.get('section') else None
            length=section['width_m'] if section else sample_distance(pts)
            old=[p['xyz_m'] for p in existing['endpoints']]
            new=[p['xyz_m'] for p in pts]
            difference=min(max(math.dist(old[i],order[i]) for i in range(2)) for order in (new,new[::-1]))
            checks=[r for r in existing.get('crossviews',[]) if r['frame']!=frame]
            checks.append({'frame':frame,'endpoints':pts,'distance_m':length,'difference_cm':100*abs(length-existing['distance_m']),
                           'max_endpoint_difference_cm':100*difference,'section':section,'edited_utc':datetime.now(timezone.utc).isoformat()})
            existing['crossviews']=checks
        elif action=='save':
            if request.get('id') is not None and existing is None:
                raise ValueError('找不到要修改的标注')
            kind=request.get('kind')
            name=checked_name(request.get('name'))
            frame=request.get('frame')
            positions=route['observed_track'] if kind=='waypoint' else route['points']
            node=next((p for p in positions if p['frame']==frame),None)
            if not node:raise ValueError('所选机位不属于这条路线')
            item={'id':existing['id'] if existing else uuid.uuid4().hex,'kind':kind,
                  'name':name,'frame':frame,'segment':node['segment'],'stamp_s':node['stamp_s']}
            if kind=='waypoint':
                item['xyz_m']=node['xyz_m']
                item['pose_source']=node.get('pose_source','优化机位')
                item['anchor_frames']=node.get('anchor_frames',[frame])
                role=request.get('role','地标')
                if role not in ('起点','转弯','地标','终点'):raise ValueError('路线标注用途无效')
                item['role']=role
            elif kind in ('object','spacing'):
                item['endpoints']=endpoints(folder,route,frame,request.get('pixels'),2 if kind=='spacing' else 1)
                if kind=='object':
                    if existing and existing.get('candidate_id'):
                        for key in ('candidate_id','source','model','model_sha256','evidence_frames'):
                            if key in existing:item[key]=existing[key]
                    elif request.get('candidate_id'):
                        cid=request['candidate_id']
                        proposal=next((v for v in object_proposals(folder,route) if v['id']==cid),None)
                        if not proposal or saved.setdefault('candidate_reviews',{}).get(cid):
                            raise ValueError('该建议已处理或与当前地图不符')
                        item.update(candidate_id=cid,source='AI建议经界面确认',model=proposal['model'],
                                   model_sha256=proposal['model_sha256'],evidence_frames=proposal['evidence_frames'])
                        saved['candidate_reviews'][cid]='accepted'
                if kind=='spacing':
                    length=sample_distance(item['endpoints'])
                    method=request.get('measure_type','两点直线距离')
                    if method not in ('两点直线距离','指定断面净距估计'):raise ValueError('量距用途无效')
                    if method=='指定断面净距估计':
                        item['section']=establish_axis(folder,route,frame,item['endpoints'],request)
                        length=item['section']['width_m']
                    item.update(distance_m=length,measure_type=method,status='估计，待尺量')
                    if existing and existing.get('endpoints')==item['endpoints'] and existing.get('section')==item.get('section') and existing.get('crossviews'):
                        item['crossviews']=existing['crossviews']
                    tape=request.get('tape_cm')
                    if tape is not None:
                        if type(tape) not in (float,int) or not math.isfinite(tape) or tape<=0 or tape>2000:
                            raise ValueError('尺量值应在0到2000厘米之间')
                        item.update(tape_cm=tape,abs_error_cm=abs(length*100-tape),status='已记录尺量对照')
            else:
                raise ValueError('未知标注类型')
            item['edited_utc']=datetime.now(timezone.utc).isoformat()
            if existing is None:saved['items'].append(item)
            else:saved['items'][saved['items'].index(existing)]=item
        else:
            raise ValueError('未知编辑操作')
        saved['revision']+=1
        path=folder/'route_review'/'annotations.json'
        if path.is_file():
            old=read_json(path)
            if old['map_version']!=saved['map_version']:
                if not re.fullmatch(r'[a-f0-9]{64}',old['map_version']):raise ValueError('旧地图版本无效')
                atomic_file(path.parent/('annotations-'+old['map_version']+'.json'),old)
        atomic_file(path,saved)
        return saved
