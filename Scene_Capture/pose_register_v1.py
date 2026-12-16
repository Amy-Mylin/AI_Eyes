"""165408只读开发配准：已来源位姿+原始深度，显示局部点云，不作清空或通行判定。"""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
FROZEN_PRODUCER_SHA256='f18435c80aa84aadf3433565cecd74dd94212d6f69f00ee970ac4b71b5356eb6'
BUNDLE_SOURCE_MEMBERS={
    'sensor_input':'app/Main_Control/sensor_input/input.py',
    'route_navigation':'app/Main_Control/route_navigation/navigation.py',
    'spatial_check':'app/Main_Control/spatial_check/check.py',
    'guidance_control':'app/Main_Control/guidance_control/control.py',
    'integration':'app/Main_Control/integration/replay_real.py',
    'replay_clock':'app/Main_Control/integration/replay_clock.py',
    'capture_manifest':'data/captures/20261109_165408/capture.json',
    'route_package':'data/routes/development_route.json'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:16]


def verify_source_files(capture,manifest_path=None,expected_capture_id=None):
    capture=Path(capture).resolve()
    manifest_path=Path(manifest_path or BASE/'evidence/pose_source_hashes_v1.json')
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest.get('schema')!='scene-pose-source-hashes.v1' or manifest.get('capture_id')!=(expected_capture_id or capture.name):
        raise ValueError('原始帧哈希清单版本或capture不符')
    samples=json.loads((capture/'capture.json').read_text(encoding='utf8'))['samples']
    expected={'capture.json'}|{f"{kind}/{row['id']}.png" for row in samples for kind in ('rgb','depth')}
    entries=manifest.get('files',[])
    listed=[entry.get('path') for entry in entries]
    if len(samples)!=112 or len(entries)!=225 or len(listed)!=len(set(listed)) or set(listed)!=expected:
        raise ValueError('原始帧哈希清单覆盖不完整或路径重复')
    for entry in manifest['files']:
        source=(capture/entry['path']).resolve()
        if not source.is_relative_to(capture) or sha(source)!=entry['sha256']:
            raise ValueError('来源帧或capture哈希变化：'+entry['path'])
    return sha(manifest_path)


def verify_frozen_members(z,manifest,pose_hashes,capture,original_id):
    """固定成员映射与原pose逐项hash均要成立；不依赖当前工作树代码。"""
    names=z.namelist()
    if len(names)!=len(set(names)) or names.count('bundle_manifest.json')!=1:
        raise ValueError('冻结包成员重名或缺清单')
    if (manifest.get('schema')!='ai-eyes-offline-replay-bundle.v1' or
        manifest.get('source_capture')!=original_id or
        manifest.get('capture_relpath')!=f'data/captures/{original_id}'):
        raise ValueError('冻结包来源声明不匹配')
    entries=manifest.get('files',[])
    by_path={item['path']:item for item in entries}
    if len(by_path)!=len(entries) or set(by_path)!=set(names)-{'bundle_manifest.json'}:
        raise ValueError('冻结包清单与成员集合不一致')
    if set(pose_hashes)!=set(BUNDLE_SOURCE_MEMBERS):
        raise ValueError('原pose来源hash字段不完整')
    checked={}
    for key,member in BUNDLE_SOURCE_MEMBERS.items():
        if names.count(member)!=1 or member not in by_path:
            raise ValueError('冻结包必要成员缺失或重复：'+key)
        data=z.read(member)
        digest=hashlib.sha256(data).hexdigest()
        if digest!=by_path[member]['sha256'] or digest!=pose_hashes[key] or len(data)!=by_path[member]['bytes']:
            raise ValueError('冻结包成员与原pose hash不符：'+key)
        if key=='capture_manifest' and digest!=sha(capture/'capture.json'):
            raise ValueError('实际镜像capture.json与冻结包不符')
        checked[key]={'member':member,'sha256':digest,'bytes':len(data)}
    frame_members=[name for name in names if name.startswith(f'data/captures/{original_id}/rgb/') or
                   name.startswith(f'data/captures/{original_id}/depth/')]
    capture_samples=json.loads((capture/'capture.json').read_text(encoding='utf8'))['samples']
    expected_frames={f'data/captures/{original_id}/{kind}/{row["id"]}.png'
                     for row in capture_samples for kind in ('rgb','depth')}
    if len(capture_samples)!=112 or set(frame_members)!=expected_frames or len(frame_members)!=224:
        raise ValueError('冻结包112组RGB/深度成员不完整')
    for member in frame_members:
        relative=member.removeprefix(f'data/captures/{original_id}/')
        if (member not in by_path or hashlib.sha256(z.read(member)).hexdigest()!=by_path[member]['sha256'] or
            sha(capture/relative)!=by_path[member]['sha256']):
            raise ValueError('镜像原始帧与冻结包hash不符：'+relative)
    return checked


def verify_pose_input(capture,pose_input,source_hash_manifest=None,producer_bundle=None,
                      source_capture_origin=None,current_source_overrides=None,
                      current_source_hash_resolver=None):
    capture=Path(capture).resolve(); pose_input=Path(pose_input).resolve()
    d=json.loads(pose_input.read_text(encoding='utf8'))
    m=json.loads((capture/'capture.json').read_text(encoding='utf8'))
    origin=Path(d.get('source_capture','')).resolve()
    if d.get('schema')!='integration-real-replay.v1':
        raise ValueError('位姿输入schema不匹配')
    if source_capture_origin is None:
        if origin!=capture:
            raise ValueError('source_capture目录不匹配；镜像须显式映射原生产路径')
    elif Path(source_capture_origin).resolve()!=origin:
        raise ValueError('显式source_capture原生产路径与pose声明不符')
    original_id=origin.name
    if original_id!='20261109_165408':
        raise ValueError('位姿输入schema或source_capture不匹配')
    if d.get('frame_count')!=len(m['samples']) or len(d.get('frames',[]))!=len(m['samples']):
        raise ValueError('位姿输入帧数不匹配')
    session=f"{original_id}:{fingerprint(m)}"
    cal_version=fingerprint({k:m.get(k) for k in ('depth','color','depth_scale_m','depth_to_color')})
    if d.get('source_session')!=session:
        raise ValueError('source_session与原采集不符')
    files={
        'sensor_input':ROOT/'Main_Control/sensor_input/input.py',
        'route_navigation':ROOT/'Main_Control/route_navigation/navigation.py',
        'spatial_check':ROOT/'Main_Control/spatial_check/check.py',
        'guidance_control':ROOT/'Main_Control/guidance_control/control.py',
        'integration':ROOT/'Main_Control/integration/replay_real.py',
        'replay_clock':ROOT/'Main_Control/integration/replay_clock.py',
        'capture_manifest':capture/'capture.json',
        'route_package':ROOT/'Main_Control/route_navigation/evidence/development_route.json'}
    if current_source_overrides:
        for key,value in current_source_overrides.items():
            if key not in files:raise ValueError('未知源码覆盖键：'+key)
            files[key]=Path(value)
    bundle_provenance=None
    if producer_bundle is None:
        for name,expected in d.get('source_sha256',{}).items():
            actual=(current_source_hash_resolver(name,files[name]) if current_source_hash_resolver is not None else
                    sha(files[name])) if name in files else None
            if name not in files or actual!=expected:
                raise ValueError('位姿输入来源哈希不匹配：'+name)
        if set(d.get('source_sha256',{}))!=set(files):
            raise ValueError('位姿输入来源哈希字段不完整')
        verification_mode=('current_worktree_hash_resolver_injected_test_only' if
                           current_source_hash_resolver is not None else 'current_worktree_strict')
    else:
        producer_bundle=Path(producer_bundle).resolve()
        bundle_sha=sha(producer_bundle)
        if bundle_sha!=FROZEN_PRODUCER_SHA256:
            raise ValueError('冻结生产包SHA-256与已核值不符')
        with ZipFile(producer_bundle) as z:
            manifest=json.loads(z.read('bundle_manifest.json').decode('utf8'))
            if manifest.get('source_session')!=session:
                raise ValueError('冻结包source_session不匹配')
            checked=verify_frozen_members(z,manifest,d.get('source_sha256',{}),capture,original_id)
            bundle_provenance={'bundle_path':str(producer_bundle),'bundle_sha256':bundle_sha,
                'bundle_manifest_sha256':hashlib.sha256(z.read('bundle_manifest.json')).hexdigest(),
                'members':checked}
        verification_mode='frozen_producer_bundle'
    frame_hash=verify_source_files(capture,source_hash_manifest,expected_capture_id=original_id)
    last_time=-float('inf');last_epoch=None
    for index,(row,s) in enumerate(zip(d['frames'],m['samples'])):
        p=row.get('pose_result')
        if not isinstance(p,dict):
            raise ValueError(f'{index} pose_result缺失')
        required=(row.get('sequence')==index and row.get('sample_id')==s['id'] and
            row.get('run_id')==original_id and row.get('session_id')==session and
            row.get('rgb_frame_number')==s['rgb_frame'] and row.get('depth_frame_number')==s['depth_frame'] and
            row.get('capture_timestamp_ms')==s['depth_timestamp_ms'] and
            row.get('capture_time_domain')==s['depth_clock'] and
            row.get('calibration_version')==cal_version and
            p.get('source_capture')==original_id and p.get('session_id')==session and
            p.get('frame_id')==s['id'] and p.get('rgb_frame_id')==s['rgb_frame'] and
            p.get('depth_frame_id')==s['depth_frame'] and
            p.get('rgb_timestamp_ms')==s['rgb_timestamp_ms'] and
            p.get('depth_timestamp_ms')==s['depth_timestamp_ms'] and
            p.get('clock')==s['rgb_clock'] and p.get('depth_clock')==s['depth_clock'] and
            p.get('coordinate_frame')=='rgb_optical_x_right_y_down_z_forward' and
            str(p.get('T_convention','')).startswith('T_anchor_camera maps camera to current local anchor') and
            p.get('reference_epoch')==row.get('pose_reference_epoch') and
            p.get('tracking')==row.get('pose_tracking') and
            p.get('evidence_mode')=='offline_replay' and p.get('live_actionable') is False and
            row.get('capture_timestamp_ms')>last_time)
        if not required:
            raise ValueError(f'{index} 帧、时间域、标定或pose归属不一致')
        last_time=row['capture_timestamp_ms']
        epoch=row['pose_reference_epoch']
        if not isinstance(epoch,int) or epoch<1 or (last_epoch is not None and epoch<last_epoch):
            raise ValueError(f'{index} pose epoch倒退或缺失')
        if last_epoch is not None and epoch!=last_epoch:
            if p.get('previous_epoch')!=last_epoch or p.get('revoke_previous') is not True:
                raise ValueError(f'{index} epoch变化未撤销上一参考')
        last_epoch=epoch
        tracking=p['tracking']=='tracking'
        valid=(tracking and row.get('pose_evidence_valid_after_frame') is True and
            p.get('valid_until_ms') is not None and p['valid_until_ms']>=row['capture_timestamp_ms'])
        if tracking != bool(valid) or (not tracking and row.get('pose_evidence_valid_after_frame')):
            raise ValueError(f'{index} tracking有效期或撤销状态不一致')
        if tracking:
            T=np.asarray(p.get('T_anchor_camera'),np.float64)
            if (T.shape!=(4,4) or not np.isfinite(T).all() or
                not np.allclose(T[3],[0,0,0,1],atol=1e-5) or
                not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=.05) or
                abs(np.linalg.det(T[:3,:3])-1)>.05):
                raise ValueError(f'{index} 位姿矩阵无效')
    eof=d.get('events',[])
    if (len(eof)!=1 or eof[0].get('type')!='source.eof' or eof[0].get('source_session')!=session or
        eof[0].get('pose_evidence_valid') or eof[0].get('reference_epoch')!=last_epoch+1 or
        eof[0].get('capture_time_domain')!=m['samples'][-1]['depth_clock'] or
        eof[0].get('capture_timestamp_ms',0)<last_time):
        raise ValueError('EOF撤销证据不完整')
    return d,m,{'pose_input_sha256':sha(pose_input),'source_hash_manifest_sha256':frame_hash,
                'upstream_source_sha256':d['source_sha256'],'source_session':session,
                'calibration_version':cal_version,'original_source_capture_path':d['source_capture'],
                'actual_capture_path':str(capture),'verification_mode':verification_mode,
                'producer_bundle':bundle_provenance}


def project_points(depth_u16,rgb_bgr,meta,T,stride=4):
    d,c=meta['depth'],meta['color']
    ys,xs=np.mgrid[0:depth_u16.shape[0]:stride,0:depth_u16.shape[1]:stride]
    z=depth_u16[::stride,::stride].astype(np.float64)*meta['depth_scale_m']
    valid=np.isfinite(z)&(z>.15)&(z<6)
    xyz=np.column_stack(((xs[valid]-d['ppx'])/d['fx']*z[valid],
                         (ys[valid]-d['ppy'])/d['fy']*z[valid],z[valid]))
    # RealSense SDK extrinsics.rotation平铺值按列主序恢复；不等同已核跨像素标定。
    r=np.asarray(meta['depth_to_color']['rotation'],np.float64).reshape(3,3,order='F')
    t=np.asarray(meta['depth_to_color']['translation'],np.float64)
    rgb_xyz=xyz@r.T+t
    forward=rgb_xyz[:,2]>.05
    rgb_xyz=rgb_xyz[forward];xx=xs[valid][forward];yy=ys[valid][forward]
    u=rgb_xyz[:,0]/rgb_xyz[:,2]*c['fx']+c['ppx']
    v=rgb_xyz[:,1]/rgb_xyz[:,2]*c['fy']+c['ppy']
    inside=(u>=0)&(u<c['width'])&(v>=0)&(v<c['height'])
    rgb_xyz=rgb_xyz[inside];u=u[inside];v=v[inside];xx=xx[inside];yy=yy[inside]
    colors=rgb_bgr[np.clip(np.rint(v).astype(int),0,c['height']-1),
                   np.clip(np.rint(u).astype(int),0,c['width']-1),::-1]
    anchor=rgb_xyz@T[:3,:3].T+T[:3,3]
    diagnostics={'raw_valid_sampled_points':int(valid.sum()),'rgb_projected_in_bounds':int(inside.sum()),
        'rgb_projection_fraction':float(inside.sum()/max(1,valid.sum())),
        'projected_pixel_shift_median':float(np.median(np.hypot(u-xx,v-yy))) if len(u) else None,
        'projection_note':'source SDK extrinsics only; no independent cross-pixel reprojection truth'}
    return anchor.astype(np.float32),colors.astype(np.uint8),diagnostics


def draw_topdown(points,colors):
    canvas=np.zeros((600,800,3),np.uint8)
    if not len(points):return canvas,None
    x,z=points[:,0],points[:,2]
    finite=np.isfinite(x)&np.isfinite(z)
    x,z,colors=x[finite],z[finite],colors[finite]
    if not len(x):return canvas,None
    lo_x,hi_x=np.percentile(x,[2,98]);lo_z,hi_z=np.percentile(z,[2,98])
    sx=np.clip(((x-lo_x)/max(.01,hi_x-lo_x)*760+20).astype(int),0,799)
    sy=np.clip(((z-lo_z)/max(.01,hi_z-lo_z)*560+20).astype(int),0,599)
    canvas[599-sy,sx]=colors[:,::-1]
    return canvas,{'x_p2_p98_m':[float(lo_x),float(hi_x)],
                   'z_p2_p98_m':[float(lo_z),float(hi_z)],
                   'policy':'per-snapshot auto-scale; images cannot be compared for metric motion'}


def save_ply(path,points,colors):
    array=np.empty(len(points),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
    for i,key in enumerate(('x','y','z')):array[key]=points[:,i]
    for i,key in enumerate(('red','green','blue')):array[key]=colors[:,i]
    header=(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n'
        'property float x\nproperty float y\nproperty float z\nproperty uchar red\n'
        'property uchar green\nproperty uchar blue\nend_header\n').encode()
    with Path(path).open('wb') as f:f.write(header);f.write(array.tobytes())


def run_pose_replay(capture,pose_input,out,source_hash_manifest=None,producer_bundle=None,
                    source_capture_origin=None):
    capture=Path(capture).resolve();out=Path(out)
    d,m,provenance=verify_pose_input(capture,pose_input,source_hash_manifest,
        producer_bundle=producer_bundle,source_capture_origin=source_capture_origin)
    capture_id=Path(provenance['original_source_capture_path']).name
    out.mkdir(parents=True,exist_ok=True)
    active_points=np.empty((0,3),np.float32);active_colors=np.empty((0,3),np.uint8)
    rows=[];views=[];current_epoch=None;previous_T=None
    for index,(row,s) in enumerate(zip(d['frames'],m['samples'])):
        p=row['pose_result'];epoch=row['pose_reference_epoch'];reason=p.get('reason')
        if epoch!=current_epoch:
            active_points=np.empty((0,3),np.float32);active_colors=np.empty((0,3),np.uint8)
            previous_T=None;current_epoch=epoch;reason='epoch_changed_then_'+str(reason)
        state='REGISTERED' if row['pose_tracking']=='tracking' else 'FROZEN'
        diag={};continuity=None
        if state=='REGISTERED':
            depth=cv2.imread(str(capture/'depth'/f"{s['id']}.png"),cv2.IMREAD_UNCHANGED)
            rgb=cv2.imread(str(capture/'rgb'/f"{s['id']}.png"))
            if depth is None or rgb is None:raise FileNotFoundError(s['id'])
            T=np.asarray(p['T_anchor_camera'],np.float64)
            xyz,colors,diag=project_points(depth,rgb,m,T)
            if previous_T is not None:
                continuity={'camera_translation_step_m':float(np.linalg.norm(T[:3,3]-previous_T[:3,3])),
                            'rotation_matrix_delta_norm':float(np.linalg.norm(T[:3,:3]-previous_T[:3,:3]))}
            previous_T=T
            active_points=np.concatenate((active_points,xyz))[-200000:]
            active_colors=np.concatenate((active_colors,colors))[-200000:]
        else:
            active_points=np.empty((0,3),np.float32);active_colors=np.empty((0,3),np.uint8)
            previous_T=None
        record={'schema':'scene-pose-display.v1','schema_version':1,'capture_id':capture_id,'sample_id':s['id'],'sequence':index,
            'source_capture':provenance['original_source_capture_path'],
            'actual_capture_path':provenance['actual_capture_path'],
            'producer_verification_mode':provenance['verification_mode'],
            'source_session':d['source_session'],'depth_frame_id':s['depth_frame'],'rgb_frame_id':s['rgb_frame'],
            'depth_timestamp_ms':s['depth_timestamp_ms'],'rgb_timestamp_ms':s['rgb_timestamp_ms'],
            'depth_clock':s['depth_clock'],'rgb_clock':s['rgb_clock'],'calibration_version':provenance['calibration_version'],
            'pose_input_sha256':provenance['pose_input_sha256'],'epoch':epoch,'state':state,'reason':reason,
            'pose_tracking':row['pose_tracking'],'pose_valid_until_ms':p.get('valid_until_ms'),
            'pose_matrix_convention':p['T_convention'],
            'input_camera_frame':p['coordinate_frame'],
            'output_points_frame':f'local_anchor_epoch_{epoch}_rgb_optical_axis_orientation',
            'T_anchor_camera':p['T_anchor_camera'] if state=='REGISTERED' else None,
            'registered_points_current':len(active_points),'projection_diagnostics':diag,
            'continuity_diagnostics':continuity,'upstream_pose_quality':p.get('quality'),
            'upstream_sensor_validity':row.get('sensor_validity'),
            'pose_evidence_valid_after_frame':row['pose_evidence_valid_after_frame'],
            'evidence_mode':'offline_replay','live_actionable':False,
            'cross_pixel_calibration_verified':False,'ground_transform_available':False,
            'dynamic_clearing_supported':False,'expiry':'historical_replay_only'}
        rows.append(record)
        if index in (0,1,33,34,35,111) or index%15==0 or (index>0 and epoch!=rows[index-1]['epoch']):
            key=f"f{index:05d}"
            np.savez_compressed(out/f'{key}.npz',points_anchor_xyz_m=active_points,colors_rgb=active_colors)
            topdown,bounds=draw_topdown(active_points,active_colors)
            cv2.imwrite(str(out/f'{key}_topdown.png'),topdown)
            rgb=cv2.imread(str(capture/'rgb'/f"{s['id']}.png"))
            cv2.imwrite(str(out/f'{key}_rgb.jpg'),rgb)
            views.append({'key':key,'state':state,'sample_id':s['id'],'epoch':epoch,
                          'points':len(active_points),'reason':reason,'topdown_auto_scale_bounds':bounds})
    eof=d['events'][0]
    rows.append({'schema':'scene-pose-display.v1','schema_version':1,'state':'STOPPED','reason':'source.eof','registered_points_current':0,
                 'capture_id':capture_id,'source_capture':provenance['original_source_capture_path'],
                 'actual_capture_path':provenance['actual_capture_path'],
                 'producer_verification_mode':provenance['verification_mode'],
                 'epoch':eof['reference_epoch'],'expiry':'expired_eof','live_actionable':False,
                 'source_timestamp_ms':eof['capture_timestamp_ms'],
                 'source_time_domain':eof['capture_time_domain'],'source_session':eof['source_session'],
                 'pose_evidence_valid_after_frame':False,
                 'output_points_frame':None})
    with (out/'frames.jsonl').open('w',encoding='utf8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    for epoch in sorted(set(r['epoch'] for r in rows[:-1])):
        candidates=[r for r in rows[:-1] if r['epoch']==epoch and r['state']=='REGISTERED']
        if candidates:
            # 只导出本epoch最后一个已保存的可追溯开发快照；不得把跨epoch点混为一张图。
            chosen=next((v for v in reversed(views) if v['epoch']==epoch and v['state']=='REGISTERED'),None)
            if chosen:
                snap=np.load(out/f"{chosen['key']}.npz")
                save_ply(out/f'registered_epoch{epoch}.ply',snap['points_anchor_xyz_m'],snap['colors_rgb'])
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>有来源位姿的局部点云展示</title><style>body{background:#14202b;color:white;font:16px system-ui;max-width:1200px;margin:24px}img{width:100%}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}a{color:#8dd4ff}</style><h1>165408开发配准点云</h1><p>原深度→RGB SDK外参→T_anchor_camera，按epoch分段；lost与EOF撤销当前点。输出为local_anchor_epoch_N，轴向沿锚定时RGB光学坐标；非地面坐标。跨像素标定和地面变换未独立验证，不作动态清空或导航通行结论。</p><p>右图每张按该快照点坐标百分位单独自动缩放，视觉大小不能跨帧比较位移；连续性数值请看逐帧诊断。</p><select id="pick"></select><p id="info"></p><div class="grid"><div>原始RGB<img id="rgb"></div><div>局部anchor俯视点云<img id="topdown"></div></div><p><a href="frames.jsonl">逐帧姿态/诊断</a> · <a href="summary.json">来源哈希和边界</a></p><script>const a=__VIEWS__,p=document.querySelector('#pick');for(const v of a){let o=document.createElement('option');o.value=v.key;o.textContent=v.sample_id+' · '+v.state+' · epoch '+v.epoch;p.append(o)}function show(){let v=a.find(x=>x.key===p.value);if(!v)return;document.querySelector('#rgb').src=v.key+'_rgb.jpg';document.querySelector('#topdown').src=v.key+'_topdown.png';document.querySelector('#info').textContent=`${v.state}，epoch ${v.epoch}，当前显示点 ${v.points}；${v.reason}；本图坐标自动缩放 ${JSON.stringify(v.topdown_auto_scale_bounds)}`;}p.onchange=show;show();</script></html>'''
    (out/'查看结果.html').write_text(html.replace('__VIEWS__',json.dumps(views,ensure_ascii=False)),encoding='utf8')
    summary={'schema':'scene-pose-display-summary.v1','schema_version':1,'capture_id':capture_id,'source_provenance':provenance,
             'implementation_sha256':{'live_update.py':sha(BASE/'live_update.py'),
                                      'pose_register_v1.py':sha(BASE/'pose_register_v1.py')},
             'depth_to_color':m['depth_to_color'],'depth_to_color_rotation_storage':'SDK flat column-major',
             'coordinate_chain':'raw depth optical -> SDK depth_to_color -> rgb optical -> T_anchor_camera -> local anchor',
             'pose_origin':'upstream sequential depth-assisted offline estimate, not COLMAP and not ground truth',
             'tracking_count':sum(r['state']=='REGISTERED' for r in rows[:-1]),
             'frozen_count':sum(r['state']=='FROZEN' for r in rows[:-1]),
             'eof_revoked':rows[-1]['registered_points_current']==0,
             'cross_pixel_calibration_verified':False,'ground_transform_available':False,
             'projection_diagnostics_truth':'coverage fraction and pixel displacement are not reprojection error ground truth',
             'topdown_view_scale':'per-snapshot p2-p98 auto-scale; not comparable across frames',
             'dynamic_clearing_supported':False,'navigation_actionable':False,
             'pose_input_path':str(Path(pose_input).resolve())}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({'capture':capture_id,'verification_mode':provenance['verification_mode'],'tracking':summary['tracking_count'],
                      'frozen':summary['frozen_count'],'out':str(out)},ensure_ascii=False))
    return summary
