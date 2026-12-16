"""C① 只读本机存档。调用当前 Layers，不改参数；另以独立端点计算核对命中格。"""
import ast,sys,math,json,hashlib
from pathlib import Path
from PIL import Image
import numpy as np
import cv2
root=Path.cwd()
sys.path[:0]=[str(root/'A_Eyes_Online/Main_Control'),str(root/'Main_Control/spatial_check'),
              str(root/'A_Eyes_Online/联网链路测试/受控走廊')]
import corridor.space as space
from scenes import L
assert Path(space.__file__).resolve()==root/'A_Eyes_Online/Main_Control/corridor/space.py'
assert hashlib.sha256(Path(space.__file__).read_bytes()).hexdigest()=='186567870afe77b8fa6d16decd065a6a7231e85245c4e3fdbc73da5069942d60'
def read(p):return json.loads(p.read_bytes())
def image(p):return cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),-1)
d=Path(__file__).resolve().parent.parent
a=d/'A①_独立研究'
s=root/'Main_Control/spatial_check/results'
v=s/'depth_quality_20261113T033350390165Z/verified'
wf=s/'wall_floor_20261113_105907'
meta=read(v/'result.json')
K,scale=meta['intrinsics'],meta['scale_m']
def pure(path,functions,ctx):
    # 仅载入公开的数值函数，不执行报告原入口、基线补丁或任何写盘语句。
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    body=[r for r in tree.body if isinstance(r,ast.FunctionDef) and r.name in functions]
    assert len(body)==len(functions)
    exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),ctx)
ctx=dict(np=np,K=K,META=meta)
pure(a/'E3c_真实地面虚假占用.py',['backproject','ransac_plane'],ctx)
pure(a/'E3d_真实深度送入原网格.py',['floor_pose'],ctx)
pure(wf/'review_orientation.py',['points','normal','fit'],dict_ctx:=dict(np=np,HEIGHT=.835,Image=Image))
frames=[(p['name'],i,f) for p in meta['phases'] for i,f in enumerate(p['frames']) if f['depthMetadata']['actual_exposure']==130]
raws=[image(v/f['file']) for _,_,f in frames]
assert len(raws)==26 and all(r.dtype==np.uint16 and r.shape==(480,640) for r in raws)
pose,height,pitch=ctx['floor_pose'](raws)
baseline=read(a/'输出/E3d_真实深度送入原网格.json')
Y,X=np.indices((480,640))
ray=np.stack(((X-K['cx'])/K['fx'],(Y-K['cy'])/K['fy'],np.ones_like(X)),axis=2)
A=(Y>=380)&((X<95)|((X>=265)&(X<360))|(X>=530))
# 先按左红外画面确定，不按深度高低挑点。边界外不推断。
core=(Y>=390)&(Y<466)&(X>=280)&(X<350)
seat=(Y>=334)&(Y<345)&(X>=100)&(X<145)
wheel=(Y>=407)&(Y<416)&(X>=169)&(X<178)
oldwheel=(Y>=420)&(((X>=120)&(X<220))|((X>=380)&(X<470)))
entire=np.ones(A.shape,bool)
def model():return space.Layers((-1.5,1.5),L)
def transform(n,h):
    z=np.array([0.,0.,1.])-n*n[2]
    z/=np.linalg.norm(z)
    p=np.eye(4);p[:3,:3]=np.array([np.cross(z,n),n,z]);p[1,3]=h
    return p
def region(m,p):
    # 仅计 4 个地面角点均投影在内框的格。不能把越界噪声落点倒推为已核实的地面。
    keep=np.ones(m.x.shape,bool)
    for dx in (-.05,.05):
        for dz in (-.05,.05):
            m0=np.stack([m.x+dx,0*m.x,m.z+dz],axis=-1)
            cp=(m0-p[:3,3])@p[:3,:3]
            u=cp[...,0]/cp[...,2]*K['fx']+K['cx']
            vv=cp[...,1]/cp[...,2]*K['fy']+K['cy']
            keep&=(cp[...,2]>.3)&(u>=280)&(u<350)&(vv>=390)&(vv<466)
    return keep
def detail(raw,p,mask):
    valid=mask&(raw!=65535)&(raw*scale>=.30)&(raw*scale<8.)
    y,x=np.nonzero(valid)
    xyz=(ray[y,x]*(raw[y,x]*scale)[:,None])@p[:3,:3].T+p[:3,3]
    h=xyz[:,1]
    row=np.floor((xyz[:,2]+.6)/.1).astype(int)
    col=np.floor((xyz[:,0]+2.)/.1).astype(int)
    good=(row>=0)&(row<110)&(col>=0)&(col<40)
    up=good&(h>=.04)&(h<=1.83)
    down=good&(h<-.06)
    def ids(m):return set(zip(row[m].tolist(),col[m].tolist()))
    return (x,y,h,row,col,up,down,xyz),ids(up),ids(down),ids(good)
def count(mask):return int(np.count_nonzero(mask))
def counts(m,scope):
    occ=m.block & scope
    floor=np.isfinite(m.when[:,:,0]) & scope
    return dict(cells=count(scope),occupied=count(occ),floor_return_no_hit=count(floor&~occ),
       ground_and_hit=count(floor&occ),all_layers_observed=count(scope&(m.states=='已观测')),
       unknown=count(scope&(m.states=='未知')),no_ground_no_hit=count(scope&~floor&~occ))
def trial(series,p,mask,area=None,ideal=False):
    m=model()
    rows=[];ups=set();downs=set();dest=set()
    hits=np.zeros_like(m.count);valid_frames=np.zeros_like(m.count)
    first=None
    target=area if area is not None else np.ones_like(m.inside)
    for i,(name,frame,raw,t) in enumerate(series,1):
        if ideal:
            z=-p[1,3]/np.where((ray@p[1,:3])<-1e-8,ray@p[1,:3],1.)
            raw=np.where((z>=.3)&(z<8)&(raw*scale>=.3)&(raw*scale<8)&(raw!=65535),np.rint(z/scale),0).astype(np.uint16)
        sample=np.where(mask,raw,0).astype(np.uint16)
        (x,y,h,r,c,up,down,xyz),pos,neg,cells=detail(sample,p,mask)
        ups|=pos;downs|=neg;dest|=cells
        if len(h):
            m.observe(sample,K,scale,p,i,t,stationary_review=False)
        m.evaluate(t+.02,100.)
        assert set(zip(*np.where(m.block)))==ups|downs
        active=np.zeros_like(m.block);active[r[up|down],c[up|down]]=True
        hits+=active
        for rr,cc in cells:valid_frames[rr,cc]+=1
        one=target[r.clip(0,109),c.clip(0,39)]
        high=up&one;low=down&one
        if first is None and np.any(high|low):
            # 首次有越阈的帧，选该帧检查范围内越阈点最多的一格，列出全部落点中的一个源像素。
            keyed=100*r+c
            key=int(np.bincount(keyed[high|low]).argmax())
            b=(keyed==key)&(high|low)
            # 取该格高度偏离最大的原始返回；量化误差、拟合与场景耦合，非量具真值。
            k=int(np.argmax(np.where(b,abs(h),-1)))
            first=dict(source=name,sdk_frame=frame,t=t,cell=[int(r[k]),int(c[k])],pixel_uv=[int(x[k]),int(y[k])],
                raw=int(raw[y[k],x[k]]),xyz=xyz[k].tolist(),hit_above=count(high&b),hit_below=count(low&b),
                endpoints=count(keyed==key),has_ground=bool(np.isfinite(m.when[r[k],c[k],0])))
        row=dict(name=name,frame=frame,at=t,valid=len(h),above=count(high),below=count(low),
              instant_hit=count(active&target),median_z_m=float(np.median(raw[y,x]*scale)) if len(h) else None,
              median_h_m=float(np.median(h)) if len(h) else None,**counts(m,target))
        rows.append(row)
    inside=lambda ss:sum(int(target[r,c]) for r,c in ss)
    histogram={str(n):count((hits==n)&target) for n in sorted(set(hits[target]))}
    return dict(first=first,rows=rows,hit_frames=histogram,up_only=inside(ups-downs),down_only=inside(downs-ups),
                both=inside(ups&downs),outside_declared_walls=count(m.block&~m.inside&target),
                ever_endpoint_cells=inside(dest),never_endpoint=count(target&(valid_frames==0)),
                hit_ever_inside=count(m.block&m.inside&target),hit_now_last=rows[-1]['instant_hit'])
def main():
    start=frames[0][2]['sdkDepthMs']
    series=[(f['file'],f['sdkFrame'],r,(f['sdkDepthMs']-start)/1000) for (_,_,f),r in zip(frames,raws)]
    e3d=trial(series,pose,A)
    for r,q in zip(e3d['rows'],baseline['floor_only'],strict=True):
        assert r['occupied']==q['occupied_cells'] and r['floor_return_no_hit']==q['ground_cells']
    ori=pose.copy();ori[0,:]*=-1
    grid=model()
    clean=region(grid,ori)
    # 不使用中心区拟姿：只用首帧两侧地砖估计高度和朝向。仅用于敏感性对照。
    outer=np.vstack([ctx['backproject'](raws[0],slice(380,480),sl) for sl in (slice(0,95),slice(530,640))])
    n,mid=ctx['ransac_plane'](outer)
    independent=transform(n,-float(n@mid))
    common=clean & region(grid,independent)
    groups=dict(a_mask=e3d,core_map=trial(series,ori,core),core_inside=trial(series,ori,core,common),
       core_first_only_fit=trial(series,independent,core,common),ideal_plane=trial(series,ori,core,common,True),
       core_in_full=trial(series,ori,entire,common),left_seat=trial(series,ori,seat),
       left_wheel=trial(series,ori,wheel),old_wheel_window=trial(series,ori,oldwheel))
    # 分功率独立清空地图，只跨该档内部的真实采样时标累积。
    for name in ('original','higher'):
        selected=[r for r in series if r[0].startswith(name)]
        groups[name]=trial(selected,pose,A)
    # 已量高的独立空地记录：只用已用于开发拟姿的奇数索引帧，不读取偶数验证图。
    meta2=read(wf/'empty/manifest.json')
    assert meta2['depth']['intrinsics']==K and meta2['depth']['scale_m']==scale
    inputs=meta2['stages'][0]['frames'][1::2]
    seq=[];train=[]
    for f in inputs:
        r=image(wf/'empty/00_空地'/f['file'])
        seq.append((f['file'],f['frame_number'],r,(f['sdk_timestamp_ms']-inputs[0]['sdk_timestamp_ms'])/1000))
        q=dict_ctx['points'](wf/'empty/00_空地'/f['file'],K,scale,[210,405,310,465])
        train.append(q[np.linspace(0,len(q)-1,min(len(q),500)).astype(int)])
    n,angles=dict_ctx['fit'](np.concatenate(train))
    ref=read(wf/'orientation_review.json')
    assert np.allclose(n,ref['normal'],atol=1e-7)
    tape=transform(n,ref['measured_height_m'])
    zone=(abs(grid.x)<.3)&(grid.z>=1.5)&(grid.z<2.5)
    groups['measured_empty_full']=trial(seq,tape,entire,zone)
    roi=(Y>=405)&(Y<465)&(X>=210)&(X<310)
    groups['measured_empty_train_only']=trial(seq,tape,roi,zone)
    groups['measured_empty_ideal']=trial(seq,tape,roi,zone,True)
    # 原 E3c 口径为逐帧重拟合的越阈点比例中位数，另列，不当作网格率。
    fractions=[]
    for r in raws:
        pts=np.vstack([ctx['backproject'](r,slice(380,480),sl) for sl in (slice(0,95),slice(265,360),slice(530,640))])
        norm,center=ctx['ransac_plane'](pts)
        hv=(pts-center)@norm
        fractions.append(round(float(np.mean((hv>=.04)|(hv<-.06))),4))
    assert fractions==[q['frac_solid'] for q in read(a/'输出/E3c_真实地面虚假占用.json')['per_frame']]
    return dict(kind='本机存档原深度，分记录复算，模拟平面对照单列',permission=False,source=space.__file__,K=K,scale=scale,
       elapsed=series[-1][-1],gaps=np.diff([r[-1] for r in series]).tolist(),E3c=fractions,E3c_median=np.median(fractions),
       A_pose=pose.tolist(),height=height,pitch=pitch,det=np.linalg.det(pose[:3,:3]),
       single_fit=independent.tolist(),tape_pose=tape.tolist(),tape_angles=angles,
       core_cells=np.argwhere(common).tolist(),groups=groups)
if __name__=='__main__':
    print(json.dumps(main(),ensure_ascii=False,allow_nan=False,default=lambda v:v.item(),indent=1))


