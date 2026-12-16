"""已截好两秒片段的离线动作分类、相对走向。H/B/N 分别为转头、转身、无明显转向。"""
from windows import *
import math
from functools import lru_cache
from scipy.spatial.transform import Rotation

def angle(x):
    return np.degrees(np.arctan2(x[...,0],x[...,2]))
def diff(a,b):
    return (a-b+180)%360-180
@lru_cache(None)
def camera_matrix(name):
    info=json.loads((OUT/(name+'_input.json')).read_bytes())['cal']['left']
    f,g=info['focal'];x,y=info['center']
    return np.array([[f,0,x],[0,g,y],[0,0,1.]])
def classify(yaw,dis,body=None):
    if body is not None and abs(body)>=35:return 'B'
    if abs(yaw)<20:return 'N'
    if body is not None:return 'H'
    # 几何对照。大幅持续转动或同时有较大的相机平移才推测为转身。
    return 'B' if abs(yaw)>=100 or abs(yaw)>=60 and dis>=.24 else 'H'

@lru_cache(None)
def track(code,method):
    return np.loadtxt(OUT/(code+'_'+method+'.csv'),skiprows=1,delimiter=',')

def integrate(z,t0,t1):
    lo,hi=[np.argmin(abs(z[:,0]-t)) for t in [t0,t1]]
    if abs(z[lo,0]-t0)>.05 or abs(z[hi,0]-t1)>.05:return
    q=z[lo+1:hi+1]
    if len(q)<2 or np.min(q[:,1])<=0:return
    R=np.eye(3);p=np.zeros(3);rot=[R]
    for row in q:
        p+=R@row[2:5];R=R@row[5:].reshape(3,3);rot.append(R)
    return p,R,np.asarray(rot),lo,hi

def geometric(name,h,method='project'):
    z=track(name,method)
    v=integrate(z,h,h+1.875)
    if v is None:return {}
    p,R,rot,lo,hi=v
    yaw=float(angle(R[:,2]))
    dis=np.linalg.norm(p)
    return {'yaw':yaw,'m':dis,'action':classify(yaw,dis),'vector':p if dis>=.20 else None}

def context(name,h):
    # 额外的离线试验。对比前后连续位移，不拿转头期间的小弧线推算步行转向。
    r=geometric(name,h,'viso')
    if not r or r['action']=='N':return r
    z=track(name,'viso')
    turn=integrate(z,h,h+1.875)
    def find(before):
        for wait in np.arange(0,3.6,.4):
            a=h-wait-1.4 if before else h+1.875+wait
            seg=integrate(z,a,a+1.4)
            if seg is None:continue
            mid=integrate(z,a,a+.7)
            if mid is None:continue
            p=seg[0];p0=mid[0]
            if np.linalg.norm(p)<.40 or min(np.linalg.norm(p0),np.linalg.norm(p-p0))<.13:continue
            if abs(diff(angle(p0),angle(p-p0)))>32:continue
            link=integrate(z,a,h) if before else integrate(z,h,a)
            if before and link is not None:return link[1].T@p
            if not before and link is not None:return link[1]@p
    a,b=find(True),find(False)
    if a is not None and b is not None:
        r['change']=float(abs(diff(angle(b),angle(a))))
        r['action']='B' if r['change']>=40 else 'H'
    return r

def foe(name,h):
    # 取最初 0.4 秒置信度合格的左目票，给出近似初始方向，不跨越大范围转动累加。
    z=track(name,'foe')
    seg=z[(z[:,0]>h)&(z[:,0]<=h+.4)&(z[:,3]>=.02)]
    if not len(seg):return {}
    xy=np.average(seg[:,1:3],axis=0,weights=seg[:,3])
    ray=np.linalg.solve(camera_matrix(name),np.r_[xy,1])
    return {'vector':ray}
def pooled_foe(name,h):
    # 额外组合对照。仅用 LIBVISO2 旋转把整段左目投票放入同一相机系，不使用它的平移。
    z=track(name,'viso');data=integrate(z,h,h+1.875)
    if data is None:return {}
    p,R,rot,lo,hi=data
    votes=track(name,'foe')[lo+1:hi+1]
    ok=votes[:,3]>=.02
    if not ok.any():return {}
    rays=np.c_[votes[ok,1:3],np.ones(ok.sum())]@np.linalg.inv(camera_matrix(name)).T
    vectors=np.einsum('ijk,ik->ij',rot[:-1][ok],rays)
    return {'vector':np.average(vectors,axis=0,weights=votes[ok,3])}
def reviv(tag):
    root=OUT/'reviv'
    preds={}
    for key in ('cam','body'):
        # 后移复测与原片段共享编号前缀，必须按完整片段名称匹配。
        path=root/(tag+'_tok_'+key+'.npy')
        if not path.exists():return {}
        preds[key]=np.asarray(np.load(path),float)
    # 作者 demo_vis.py 对相机 9 维输出的定义。身体为 21 个三维点，省去 SMPL 的 3 号点。
    q=preds['cam'].reshape(-1,3,3)
    x,y=q[:,0,:],q[:,1,:]
    f=np.cross(x,y)
    j=preds['body'].reshape(-1,21,3)
    assert len(q)==len(j)==60 and np.isfinite(q).all() and np.isfinite(j).all()
    def ends(v):
        return np.mean(v[:5],axis=0),np.mean(v[-5:],axis=0)
    yaw=float(diff(angle(ends(f)[1]),angle(ends(f)[0])))
    p0,p1=ends(q[:,2,:])
    p=p1-p0
    # 肩、髋的左右连线朝向变化。采用肩髋的合向量，减少单个关节的摆动影响。
    lateral=j[:,16]-j[:,15]+j[:,2]-j[:,1]
    aa,bb=ends(lateral)
    body=float(np.degrees(np.arctan2(aa[0]*bb[1]-aa[1]*bb[0],aa[:2]@bb[:2])))
    pelvis=j[-5:,0,:].mean(0)-j[:5,0,:].mean(0)
    return dict(yaw=yaw,m=np.linalg.norm(p),body=body,action=classify(yaw,0,body),
                vector=p if np.linalg.norm(p)>.20 else None,
                pelvis=pelvis[:2] if np.linalg.norm(pelvis[:2])>.20 else None)

def summary(methods,actions,walk):
    result={}
    for m in methods:
        a=[r for r in actions if r['method']==m]
        w=[r for r in walk if r['method']==m and r['ref'] is not None]
        res={}
        for g in 'HBN':
            use=[r for r in a if r['truth']==g]
            if use:res[g]={p:sum(r['pred']==p for r in use) for p in 'HBN?'}
        if w:
            e=[r['error'] for r in w if r['error'] is not None]
            res['walk']={'total':len(w),'given':len(e),'within15':sum(bool(x<=15) for x in e),
                'p50':round(float(np.median(e)),2) if e else None,
                'p90':round(float(np.percentile(e,90)),2) if e else None}
        result[m]=res
    return result
def evaluate(save=True):
    refs=json.loads((OUT/'visual_reference.json').read_bytes())
    methods=['project','viso','rgbd','context','foe','pooled_foe','forward']
    if list((OUT/'reviv').glob('*tok_body*.npy')):methods+=['reviv','pelvis']
    actions=[];walk=[]
    for name,s,h in tasks():
        tag=identity(name,s)
        truth=next((kind for kind,starts in EVENTS[name].items() if s in starts),None)
        for m in methods:
            if m in ('foe','pooled_foe','forward','pelvis') and tag not in refs:continue
            if m=='context' and truth is None:continue
            if m=='foe':r=foe(name,h)
            elif m=='pooled_foe':r=pooled_foe(name,h)
            elif m=='forward':r={'vector':np.array([0,0,1.])}
            elif m=='context':r=context(name,h)
            elif m in ('reviv','pelvis'):r=reviv(tag)
            else:r=geometric(name,h,m)
            if truth is not None and m not in ('foe','pooled_foe','forward','pelvis'):
                actions.append(dict(tag=tag,method=m,truth=truth,pred=r.get('action','?'),yaw=r.get('yaw'),distance=r.get('m'),
                                body=r.get('body'),path_change=r.get('change')))
            if tag in refs and m!='context':
                ref=refs[tag];M=np.array(ref['basis'])
                # 算法与侧拍使用不同坐标系。仅计分时利用建筑轴线转换为相对窗口第一帧的左右夹角。
                sign=-1 if name=='B3' else 1
                target=None;est=None;error=None
                forward=angle(M.T@np.array([0.,0.,1.]))
                if ref['bearing'] is not None and ref['visual_valid']:
                    target=diff((ref['bearing']-ref['axis'])*sign,forward)
                if m=='pelvis':
                    if r.get('pelvis') is not None:est=np.degrees(np.arctan2(*r['pelvis']))
                elif r.get('vector') is not None:
                    est=diff(angle(M.T@r['vector']),forward)
                if target is not None and est is not None:error=abs(diff(est,target))
                walk.append(dict(tag=tag,method=m,ref=target,estimate=est,error=error))
    if save:
        for fname,rows in [('actions',actions),('heading',walk)]:
            with (OUT/(fname+'.csv')).open('w',newline='',encoding='utf-8') as out:
                w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        totals=summary(methods,actions,walk)
        (OUT/'summary.json').write_text(json.dumps(totals,indent=2))
        for k,v in totals.items():print(k,v)
    return actions,walk
if __name__=='__main__':evaluate()

