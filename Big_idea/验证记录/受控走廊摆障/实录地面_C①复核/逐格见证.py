"""只读原始开发深度。每格记录首次/末次命中时间、上凸与负残差、当前层状态。"""
from 原网格复算 import *
def cells(seq,p,mask,region):
    store={}
    records=[]
    layer=model()
    for i,(key,frame,raw,t) in enumerate(seq,1):
        data,pos,neg,_=detail(raw,p,mask)
        x,y,h,r,c,up,down,xyz=data
        layer.observe(np.where(mask,raw,0).astype(np.uint16),K,scale,p,i,t)
        layer.evaluate(t+.02,100.)
        for row,col in sorted(pos|neg):
            if not region[row,col]:continue
            b=(r==row)&(c==col)
            k=int(np.argmax(np.where(b&(up|down),abs(h),-1)))
            bucket=store.setdefault(f'{row},{col}',[])
            bucket.append(dict(name=key,sdk=frame,time=t,above=count(up&b),below=count(down&b),pixel=[int(x[k]),int(y[k])],
                raw=int(raw[y[k],x[k]]),height_m=float(h[k]),points=count(b),has_ground=bool(np.isfinite(layer.when[row,col,0]))))
        records.append(dict(sdk=frame,at=t,hit_cells=len([w for w in pos|neg if region[w]]),
           up_cells=len([w for w in pos if region[w]]),low_cells=len([w for w in neg if region[w]]),
           same_frame_both=len([w for w in pos&neg if region[w]]),historical=count(layer.block&region)-len([w for w in pos|neg if region[w]]),
           unknown=count((layer.states=='未知')&region),observed=count((layer.states=='已观测')&region)))
    return dict(n=len(store),single=sum(len(v)==1 for v in store.values()),all=sum(len(v)==len(seq) for v in store.values()),
        records=records,cells={k:dict(first=v[0],last=v[-1],n=len(v)) for k,v in store.items()})
def series():
    cover=read(Path(__file__).with_name('复算结果.json'))
    p=pose.copy();p[0,:]*=-1
    m=model()
    chosen=np.zeros(m.x.shape,bool)
    for a,b in cover['core_cells']:chosen[a,b]=True
    current=[(f['file'],f['sdkFrame'],r,(f['sdkDepthMs']-frames[0][-1]['sdkDepthMs'])/1000) for (_,_,f),r in zip(frames,raws)]
    ss=read(wf/'empty/manifest.json')['stages'][0]['frames'][1::2]
    empty=[(fr['file'],fr['frame_number'],image(wf/'empty/00_空地'/fr['file']),(fr['sdk_timestamp_ms']-ss[0]['sdk_timestamp_ms'])/1000) for fr in ss]
    domain=(abs(m.x)<.3)&(m.z>=1.5)&(m.z<2.5)
    ep=np.asarray(cover['tape_pose'])
    # 固定参照，高度不跨会话使用。只取既有训练窗的原图。
    roi=(Y>=405)&(Y<465)&(X>=210)&(X<310)
    def pixel_track(segment,p,u,v):
        ret=[]
        for name,fr,raw,t in segment:
            z=raw[v,u]*scale
            height=float(p[1,:3]@(ray[v,u]*z)+p[1,3]) if .3<=z<8 and raw[v,u]!=65535 else None
            ret.append([fr,int(raw[v,u]),height])
        return ret
    cases=dict(central_floor=cells(current,p,core,chosen),empty=cells(empty,ep,entire,domain),
        empty_local=cells(empty,ep,roi,domain),caster=cells(current,p,wheel,m.inside))
    # 以同一格内有真实占用为依据，若视场之外的区域未观测，不能记为通行。
    assert cases['empty']['n']==cover['groups']['measured_empty_full']['rows'][-1]['occupied']
    return dict(cases=cases,pixels=dict(core_336_406=pixel_track(current,p,336,406),empty_264_406=pixel_track(empty,ep,264,406),
        caster_174_408=pixel_track(current,p,174,408)),permission=False)
if __name__=='__main__':print(json.dumps(series(),ensure_ascii=False,indent=1,allow_nan=False))
