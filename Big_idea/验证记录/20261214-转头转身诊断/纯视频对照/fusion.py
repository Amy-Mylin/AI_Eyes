"""仅用双目几何运动与左目人体预测，按整趟录像轮流隔离。"""
from pathlib import Path
import json, csv, hashlib,sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import benchmark as bm
from retest import BASE,OUT,schedule

def pair(code,h,tag,span,solo=False):
    z=bm.track(code,'viso')
    main=bm.integrate(z,h,h+1.875)
    person=bm.reviv(tag)
    if main is None or not (solo or person):
        return None
    delta,rotation,_,lo,hi=main
    yaw=float(bm.angle(rotation[:,2]))
    body=0 if solo else -person['body']
    cam=0 if solo else person['yaw']
    # 主窗口最多取两端相隔 1.875 秒的样本。外层窗口只使用连续跟踪部分，绝不把断点相连。
    start=lo
    while start>0 and z[start,1]>0 and z[start-1,0]>=h-span:start-=1
    end=hi
    while end+1<len(z) and z[end+1,1]>0 and z[end+1,0]<=h+1.875+span:end+=1
    full=bm.integrate(z,z[start,0],z[end,0])
    x,R,frames,_,_=full
    turns=np.unwrap(np.arctan2(frames[:,0,2],frames[:,2,2]))*180/np.pi
    # 前、后各取最多半秒的视角中位数。检查转动后有无回摆。
    L=min(7,lo-start);M=min(7,end-hi)
    begin=np.median(turns[:L+1]);finish=np.median(turns[-M-1:])
    net=finish-begin
    direction=1 if yaw>=0 else -1
    progress=direction*net
    # 把镜头后方 15 厘米当作近似转轴，保留连续的头部起伏及平移。
    def pivot(p,m):
        return p+.15*(np.eye(3)-m)[:,2]
    centre=pivot(delta,rotation)
    d=np.linalg.norm(delta)
    # 主窗口内旋转速度与换脚时的位置波动
    diff=np.diff(turns[lo-start:hi-start+1])
    feats=[abs(yaw)/90,d/.4,np.linalg.norm(centre)/.4]
    if span:
        feats.extend([np.clip(progress/90,-1.5,2),np.clip((progress-abs(yaw))/60,-1.5,1.5),
                      min(2,np.linalg.norm(pivot(x,R))),np.std(diff)/3])
    if not solo:
        feats.extend([np.clip(direction*body/90,-1.5,1.5),abs(cam)/90])
    return dict(yaw=yaw,cam=cam,body=body,net=net,metres=float(d),features=feats,
                pre=h-z[start,0],post=z[end,0]-h-1.875,
                g=bm.classify(yaw,d),r=person.get('action','?'))

def fit(train):
    X=np.asarray([a['features'] for a,y in train]);y=np.asarray([float(y=='B') for a,y in train])
    mu=X.mean(0);sd=np.maximum(.1,X.std(0))
    x=np.c_[np.ones(len(X)),(X-mu)/sd]
    def fun(w):
        linear=x@w
        return (np.sum(np.logaddexp(0.,linear)-y*linear)+np.sum(w[1:]**2),
            x.T@(expit(linear)-y)+2*np.r_[0,w[1:]])
    res=minimize(fun,np.zeros(x.shape[1]),jac=True,method='BFGS')
    assert np.linalg.norm(res.jac)<.0001
    return mu,sd,res.x

def infer(rec,fit_params,solo):
    if rec is None:return '?',None
    mu,sd,w=fit_params
    score=float(expit(np.r_[1.,(rec['features']-mu)/sd]@w))
    if abs(rec['yaw'])<20 or (not solo and abs(rec['cam'])<15 and abs(rec['body'])<15 and abs(rec['yaw'])<35):
        return 'N',score
    return ('B' if score>=.5 else 'H'),score

def report(rows,k):
    return {y:{p:sum(u['truth']==y and u[k]==p for u in rows) for p in 'HBN?'} for y in 'HBN'}
def run(orig=False):
    bm.OUT=BASE if orig else OUT
    bm.track.cache_clear()
    # 标签仅在分组训练和统计时使用。保留旧基线的分歧集合，不根据重跑结果挑片。
    old=list(csv.DictReader((BASE/'actions.csv').open(encoding='utf8')))
    labels={r['tag']:r['truth']for r in old if r['method']=='viso'}
    ids={r['tag']:{t['method']:t['pred']for t in old if t['tag']==r['tag']}for r in old}
    cases={tag for tag,d in ids.items()if labels[tag]!='N' and (d['viso']!=d['reviv'] or d['viso']=='?')}
    assert len(cases)==15
    rows=[];metrics={}
    jobs=[(k,c,h) for k,c,h in schedule() if not orig or not k.endswith('_late')]
    variants=[('short',0,False),('geometry',2.5,True),('fusion',2.5,False),('one_second',1,False)]
    for k,c,h in jobs:
        tag=k.split('_late')[0]
        rows.append(dict(tag=tag,code=c,shift=int(k!=tag),truth=labels[tag],case=int(tag in cases)))
    for key,span,solo in variants:
        features=[pair(c,h,k,span,solo) for k,c,h in jobs]
        for hold in sorted(set(r['code'] for r in rows)):
            # 平移时间窗只复测，不进训练集。
            train=[(a,r['truth'])for a,r in zip(features,rows) if r['code']!=hold and not r['shift']
                   and r['truth']!='N' and a is not None]
            params=fit(train)
            for a,r in zip(features,rows):
                if r['code']!=hold:continue
                r[key],score=infer(a,params,solo)
                if key=='fusion':
                    r['score']=score
                    for f in ['g','r','yaw','cam','body','net','metres','pre','post']:
                        r[f]=a[f] if a else ('?' if f in ('g','r') else None)
    for i in sorted(set(r['shift']for r in rows)):
        group=[r for r in rows if r['shift']==i]
        for k in ['g','r']+[x[0]for x in variants]:
            a=report(group,k)
            print(i,k,[a[y][y] for y in 'HBN'],'15:',sum(r['case'] and r['truth']==r[k] for r in group),
                  'held',[(c,sum(r[k]==r['truth'] and r['truth']!='N' and r['code']==c for r in group)) for c in ('B3','D','V','A')])
            metrics[f'{k}_{i}']=a
    if not orig:
        with (OUT/'predictions.csv').open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        (OUT/'metrics.json').write_text(json.dumps(metrics,indent=1))
    return rows
if __name__=='__main__':run('--baseline' in sys.argv)

