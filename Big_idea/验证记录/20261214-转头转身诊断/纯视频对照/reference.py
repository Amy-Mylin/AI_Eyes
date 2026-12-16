"""独立参照。只读侧拍地面关键点、窗口首幅红外图和双目标定，不用旧轨迹或方向输出。"""
from windows import *
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.ndimage import median_filter
import cv2 as cv
cv.setNumThreads(2)

# 按清晰的建筑物轴线指定朝向和消失点的粗范围，避免相互垂直的轴被混淆。
# 参数为侧拍地面坐标系轴角，俯仰、滚转、到该轴的相对偏转初值（度）。
SEED={
'B3':[(-90,16,4,2),(-90,14,5,37),(-90,14,5,38),(-90,14,4,36),(-90,17,2,5),
 (180,17,6,4),(180,15,6,6),(180,14,5,-5),(180,14,6,4),
 (0,19,5,6),(0,17,5,2),(0,15,6,4),(0,14,6,1),
 (-90,14,6,4),(-90,15,6,1),(180,11,6,7),(180,12,5,6),(180,13,7,44),(180,14,6,39),
 (0,17,6,7),(0,16,5,6),(0,17,6,-1)],
'D':[(-90,15,0,1),(-90,15,0,37),(-90,12,-4,0),(0,15,4,5),(0,15,3,4),(0,16,3,4),
 (180,15,1,0),(180,16,1,0),(90,16,0,-19),(180,15,3,-11),(90,13,2,2),(90,13,1,2)],
'V':[(-90,16,3,1),(-90,11,1,0),(-90,20,-3,1),(0,18,4,9),(0,18,4,8),
 (0,23,5,5),(0,24,3,4),(180,20,2,0),(180,17,2,1),(180,19,2,0)]}
def fit_scene(image,K,angles):
    raw=cv.createLineSegmentDetector(0).detect(image)[0].reshape(-1,2,2)
    lens=np.linalg.norm(raw[:,1]-raw[:,0],axis=1)
    lines=raw[lens>26];lengths=np.minimum(150,lens[lens>26])
    a,b=(np.c_[v,np.ones(len(v))]@np.linalg.inv(K).T for v in lines.transpose(1,0,2))
    normals=np.cross(a,b)
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    def basis(v):
        p,r,y=v
        return Rotation.from_euler('ZXY',[r,p,y],degrees=True).as_matrix()
    def error(v):
        dot=normals@basis(v)
        return np.min(abs(dot),axis=1)*180/np.pi
    # 多初值下收敛在同一组相互正交的消失方向。权重偏向长直线。
    init=np.array(angles,dtype=float)
    def obj(v):
        d=error(v)
        return np.sum(lengths/(1+(d/.85)**2))-.2*np.sum((v-init)**2)
    choices=[]
    for d in [[0,0,0],[0,0,-6],[0,0,6],[-5,0,0],[5,0,0]]:
        pos=init+d
        for scale in [3,1.1,.5]:
            pos=least_squares(lambda v:error(v)*np.sqrt(lengths/80),pos,
                loss='cauchy',f_scale=scale,bounds=(init-[14,13,17],init+[14,13,17]),max_nfev=25).x
        choices.append(pos)
    v=max(choices,key=obj)
    A=basis(v)
    good=error(v)<1.2
    axes=np.argmin(abs(normals@A),axis=1)[good]
    support=np.bincount(axes,weights=lengths[good],minlength=3)
    other=[p for p in choices if obj(p)>.93*obj(v)]
    return A,v,support,np.ptp(np.array(other)[:,2])

def ground(name,refine=True):
    if name=='D':
        rows=json.loads((DEC/'dev_foot_reference.json').read_bytes())['xy_side_movie_seconds']
    if name=='V':
        data=json.loads((DEC/'holdout_reference_foot.json').read_bytes())['points']
        rows=[[s,*np.mean(x,axis=0)] for s,x,vis in data if x is not None and vis>=.42]
    if name=='B3':
        H=np.array(json.loads((NOV/'floor_geo.json').read_bytes())['h'])
        rows=[]
        crops=json.loads((NOV/'ground_cups.json').read_bytes())
        marks=json.loads((NOV/'floor_geo.json').read_bytes())['markers']
        targets=np.float64([*marks,[400,429],[848,518],[449,652],[574,567],[701,611],[155,679],[96,359],[485,406]])
        for line,match in zip((NOV/'sideB3.jsonl').read_bytes().splitlines(),crops,strict=True):
            row=json.loads(line)
            pts=[row['points'].get(k,[0,0,0]) for k in ['fl','fr','hl','hr']]
            if sum(a[2]>.52 for a in pts)<3:continue
            uv=np.mean(np.array(pts)[:,:2],axis=0)
            if refine:
                # 沿用已有旁观视频的地面点复核方法，但不导入旧计分器，也不填补缺测。
                m=np.asarray(match);keep=(m[:,0]>.75)&(m[:,1]>.028)
                if keep.sum()<4:continue
                adj,ok=cv.estimateAffine2D(m[keep,2:],targets[keep],method=cv.RANSAC,
                                    ransacReprojThreshold=3,maxIters=1000,confidence=.995)
                if adj is None or ok.sum()<4:continue
                area=cv.contourArea(cv.convexHull(np.float32(targets[keep][ok.ravel()>0])))
                if area<26000 or np.linalg.norm(adj[:,:2]-np.eye(2))>.28:continue
                uv=adj@np.r_[uv,1]
            g=H@np.r_[uv,1]
            rows.append([row['time'],*(g[:2]/g[2])])
    return np.array(rows)

def direction(foot,start,span=1.875):
    q=foot[(foot[:,0]>=start-.02)&(foot[:,0]<=start+span+.02)]
    if len(q)<3:return None,0,0,0,0,0
    t=q[:,0];xy=q[:,1:];x=t-t.mean()
    v=x@xy/(x@x)
    dist=np.linalg.norm(v)*span
    res=np.linalg.norm(xy-xy.mean(0)-np.outer(x,v),axis=1)
    gap=max(np.diff(np.r_[start,t,start+span]))
    good=len(q)>=10 and np.ptp(t)>1.28 and gap<.52 and dist>.32 and np.median(res)<.15
    return np.degrees(np.arctan2(v[1],v[0])) if good else None,len(q),np.ptp(t),gap,dist,np.median(res)

def reference():
    refs={}
    for name,starts in WALK.items():
        ims,t,K,_=read(name)
        pts=ground(name)
        for s,seed in zip(starts,SEED[name],strict=True):
            i=np.argmin(abs(t-s-CLOCK[name]))
            A,params,sup,spread=fit_scene(ims[i,0],K,seed[1:])
            angle,count,span,gap,dist,mad=direction(pts,s)
            tag=identity(name,s)
            print(tag,'pose',*np.round(params,1),'support',*np.round(sup).astype(int),'spread',round(float(spread),1),
                  'feet',None if angle is None else round(float(angle),1),count,round(float(gap),2),round(float(dist),2),round(float(mad),2))
            valid=sum(sup>=150)>=2 and spread<6 and sup[0]+sup[2]>=250
            refs[tag]=dict(side_start=s,frame=int(i),axis=seed[0],basis=A.tolist(),params=params.tolist(),support_px=sup.tolist(),
                           yaw_spread=float(spread),visual_valid=bool(valid),bearing=angle,foot_count=count,
                           span=float(span),gap=float(gap),fit_displacement_m=float(dist),residual_m=float(mad))
    (OUT/'visual_reference.json').write_text(json.dumps(refs,indent=1))
if __name__=='__main__':reference()
