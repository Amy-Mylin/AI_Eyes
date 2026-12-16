"""更换对时、复核分组。附加试验按整条录像轮流留出，禁止同一录像切成训练与测试。"""
from benchmark import *
from reference import direction,ground
from scipy.optimize import minimize
from scipy.special import expit

def features(name,h):
    # 使用和几何版相同的两秒输入。角速度的分布只由画面间旋转估出。
    tr=track(name,'viso')
    data=integrate(tr,h,h+1.875)
    if data is None:return None
    p,R,q,lo,hi=data
    z=tr[lo+1:hi+1]
    rot=Rotation.from_matrix(z[:,5:].reshape(-1,3,3)).as_rotvec(degrees=True)
    yaw=angle(R[:,2])
    d=np.linalg.norm(p)
    # 候选颈部距镜头 15 cm。该假设只作为可学习的一个特征。
    norm=np.linalg.norm(p+.15*(np.eye(3)-R)[:,2])
    return [abs(yaw),d,norm,np.sum(np.abs(rot[:,1])),np.percentile(abs(rot[:,1]),90),
            np.mean(abs(rot[:,1])>1.),np.sum(np.linalg.norm(z[:,2:5],axis=1))]

def heldout(merge=False):
    def combine(tag,x):
        if not merge or x is None:return x
        body=reviv(tag)
        return x+[abs(body['body']),abs(body['yaw'])] if body else None
    data=[(n,identity(n,s),y,combine(identity(n,s),features(n,h))) for n,s,h in tasks()
          for y,group in EVENTS[n].items() if s in group]
    rows=[]
    for n in CLOCK:
        train=[(v,int(y=='B')) for name,tag,y,v in data if n!=name and v is not None and y!='N']
        X=np.asarray([x for x,y in train]);target=np.array([y for x,y in train])
        u=X.mean(0);std=X.std(0);F=np.column_stack([np.ones(len(X)),(X-u)/std])
        def loss(w):
            f=F@w
            return np.sum(np.logaddexp(0,f)-target*f)+.5*(w[1:]@w[1:])
        model=minimize(loss,np.zeros(F.shape[1]),method='BFGS')
        assert np.linalg.norm(model.jac)<1e-3
        for name,tag,y,v in data:
            if n!=name:continue
            p=expit(np.r_[1,(v-u)/std]@model.x) if v is not None else None
            guess='?' if p is None else 'N' if v[0]<20 else 'B' if p>=.5 else 'H'
            rows.append(dict(tag=tag,method='joint' if merge else 'heldout',truth=y,pred=guess,p_body=p))
    with (OUT/('joint.csv' if merge else 'leave_one_video_out.csv')).open('w',encoding='utf-8',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return rows

def sensitivity():
    refs=json.loads((OUT/'visual_reference.json').read_bytes())
    pts={name:ground(name) for name in WALK}
    rows=[]
    for delta in [-.20,-.10,0,.10,.20]:
        for method in ['project','viso','rgbd','context']:
            turn=[];false=[];walk=[];answer=0;err=[]
            for name,s,h in tasks():
                tag=identity(name,s)
                truth=next((kind for kind,starts in EVENTS[name].items() if s in starts),None)
                r=context(name,h+delta) if method=='context' else geometric(name,h+delta,method)
                if truth in ('B','H'):turn.append(truth==r.get('action'))
                if truth=='N':false.append(r.get('action') in ('H','B'))
                if tag not in refs or method=='context':continue
                ref=refs[tag]
                if not ref['visual_valid'] or ref['bearing'] is None:continue
                # 固定首幅图和算法不动，把对时偏差反向施加到脚步参照。任一档缺参的片段单列。
                alts=[direction(pts[name],s-d)[0] for d in [-.2,-.1,0,.1,.2]]
                if any(a is None for a in alts):continue
                a=direction(pts[name],s-delta)[0]
                vec=geometric(name,h,method).get('vector');walk.append(tag)
                if vec is not None:
                    answer+=1
                    signed=angle(np.array(ref['basis']).T@vec)
                    err.append(abs(diff(signed,(a-ref['axis'])*(-1 if name=='B3' else 1))))
            rows.append(dict(shift=delta,method=method,event_correct=sum(turn),event_total=len(turn),false_alarms=sum(false),
                        control_total=len(false),ref_all_offsets=len(walk),given=answer,within15=sum(bool(x<=15) for x in err)))
    with (OUT/'sensitivity.csv').open('w',encoding='utf-8',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return rows

def verify(tables_only=False):
    for n in ([] if tables_only else CLOCK):
        images,t,_,_=read(n);meta=json.loads((OUT/(n+'_input.json')).read_bytes())
        assert hashlib.sha256(images).hexdigest()==meta['frame_bytes_sha256']
        assert hashlib.sha256(np.load(CACHE/(n+'_time.npy')).tobytes()).hexdigest()==meta['time_sha256']
        for method in ['project','viso','rgbd','foe']:
            z=track(n,method);assert np.allclose(t,z[:,0]) and len(t)==meta['frames']
            if method=='foe':continue
            assert np.isfinite(z).all()
            R=z[:,5:].reshape(-1,3,3)
            assert np.max(abs(np.linalg.det(R)-1))<.00001
            assert np.all(z[1:][np.diff(t)>.15,1]==0)
    preds=OUT/'reviv'
    if preds.is_dir() and list(preds.glob('*tok_body.npy')):
        for key in ('body','cam'):
            files=list(preds.glob('*tok_'+key+'.npy'))
            assert len(files)==107
            assert len(set(hashlib.sha256(f.read_bytes()).hexdigest() for f in files))>90
        assert {identity(c,s) for c,s,h in tasks() if not reviv(identity(c,s))}=={'D_02500','D_02670'}
    act,hd=evaluate()
    # 复核指定的近原地片段。另核对不借用场景俯仰修正就直接计算镜头坐标下的走向。
    still=['D_00500','D_00740','D_03410','D_03700','V_02860','V_03350',
           'B3_05940','B3_08750','V_04870','A_04100']
    diagnostics={'little_travel':still,'scores':{}}
    for m in ['project','rgbd','viso','context','reviv','pelvis','foe','pooled_foe','forward']:
        tied=[r for r in act if r['method']==m and r['tag'] in still]
        large=[r for r in hd if r['method']==m and r['ref'] is not None and abs(r['ref'])>15]
        d=diagnostics['scores'][m]=dict(off_axis_n=len(large),
            within15=sum(bool(r['error'] is not None and r['error']<=15) for r in large))
        for lab in 'HB':
            group=[r for r in tied if r['truth']==lab]
            if group:d[lab]=[sum(r['truth']==r['pred']for r in group),len(group)]
        if m in ('project','rgbd','viso'):
            raw=[]
            for c,s,h in tasks():
                entry=next((r for r in hd if r['method']==m and r['tag']==identity(c,s)),None)
                if not entry or entry['ref'] is None:continue
                p=geometric(c,h,m).get('vector')
                if p is not None:raw.append(abs(diff(angle(p),entry['ref'])))
            d['optical_xz_only']={'within15':sum(bool(x<=15) for x in raw),'given':len(raw),
                                   'p90':round(float(np.percentile(raw,90)),2)}
    (OUT/'subsets.json').write_text(json.dumps(diagnostics,indent=1))
    a=heldout()
    print('heldout',summary(['heldout'],a,[]))
    if any(r['method']=='reviv' for r in act):
        a+=heldout(True)
        agree=[]
        for row in act:
            if row['method'] not in ('viso','context'):continue
            other=next(q['pred'] for q in act if q['tag']==row['tag'] and q['method']=='reviv')
            pred=row['pred'] if row['pred']==other else '?'
            agree.append(dict(tag=row['tag'],method=row['method']+'_agree',truth=row['truth'],pred=pred))
        a+=agree
        with (OUT/'agreement.csv').open('w',encoding='utf-8',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=list(agree[0]));writer.writeheader();writer.writerows(agree)
        print('combine',summary(['joint','viso_agree','context_agree'],a,[]))
    extra=sensitivity()
    print('sensitivity',[(r['event_correct'],r['within15'],r['ref_all_offsets']) for r in extra if r['method']=='viso'])
    totals={}
    for session in list(CLOCK)+['all']:
        aa=[r for r in act+a if session=='all' or r['tag'].startswith(session+'_')]
        ww=[r for r in hd if session=='all' or r['tag'].startswith(session+'_')]
        totals[session]=summary(sorted(set(r['method']for r in aa+ww)),aa,ww)
    (OUT/'by_recording.json').write_text(json.dumps(totals,indent=1))
    print('OK')
if __name__=='__main__':verify('--tables' in sys.argv)
