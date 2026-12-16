"""在原切片与后移 0.25 秒的切片上使用相同的隔离参数。"""
from fusion import *
from temporal import features,train,vote
def stats(rows,method):
    return {k:sum(r['truth']==k and r[method]==k for r in rows) for k in 'HBN'}|dict(
         picked15=sum(r['case'] and r['truth']==r[method] for r in rows),
         missing=sum(r[method]=='?'for r in rows),
         wrong=[r['tag'] for r in rows if r[method]!=r['truth']])
def audit():
    bm.OUT=OUT;bm.track.cache_clear()
    audit={}
    keys=schedule()
    for c in bm.CLOCK:
        assert (OUT/(c+'_input.json')).read_bytes()==(BASE/(c+'_input.json')).read_bytes()
        z=bm.track(c,'viso')
        ref=np.loadtxt(BASE/(c+'_viso.csv'),skiprows=1,delimiter=',')
        assert np.array_equal(z[:,0],ref[:,0]) and np.isfinite(z).all()
        audit[c]=dict(pairs=len(z),changed_support=int((z[:,1]!=ref[:,1]).sum()),
                      changed_links=int(((z[:,1]>0)!=(ref[:,1]>0)).sum()))
    total=0;identical=0
    for tag,c,h in keys:
        if tag.endswith('_late'):continue
        for part in ['cam','body']:
            path='reviv/'+tag+'_tok_'+part+'.npy'
            if (BASE/path).exists():
                total+=1;identical+=int((BASE/path).read_bytes()==(OUT/path).read_bytes())
    assert total==130
    audit['model']={'raw_arrays':total,'byte_equal':identical}
    old=list(csv.DictReader((BASE/'actions.csv').open(encoding='utf8')))
    a=run()
    assert len(a)==132
    for row,(tag,c,h) in zip(a,keys,strict=True):
        assert tag.split('_late')[0]==row['tag']
        row['x']=features(c,h,tag)
        row['soon']=features(c,h,tag,1)
        row['past']=features(c,h,tag,0)
    folds={}
    for field,key,model,groups in [
          ('simple','x',False,[set(c.split()) for c in bm.CLOCK]),
          ('combined','x',True,[{c} for c in bm.CLOCK]),
          ('fast','soon',True,[{c} for c in bm.CLOCK]),
          ('instant','past',True,[{c} for c in bm.CLOCK]),
          ('paired','x',True,[{'D','V'},{'B3','A'}])]:
        for hold in groups:
            training=[r for r in a if r['code'] not in hold and not r['shift']]
            params=train(training,key,model)
            folds[field+'_'+'-'.join(sorted(hold))]=params
            for row in a:
                if row['code'] in hold:row[field]=vote(row[key],*params)
    for row in a:
        row['fixed_geo']=vote(row['x'],60,.2,0)
        row['fixed_plus']=vote(row['x'],60,.2,10)
        row.update({k:(row['x'] or {}).get(k) for k in ('mid','wide','sustained','span')})
        for k in ('x','soon','past'):del row[k]
    for key,method in [('r','reviv'),('g','viso')]:
        oldpred={r['tag']:r['pred'] for r in old if r['method']==method}
        audit['changes_'+key]=[r['tag'] for r in a if not r['shift'] and oldpred[r['tag']]!=r[key]]
    audit['folds']=folds
    for shift in [0,1]:
        group=[r for r in a if r['shift']==shift]
        assert len(group)==66
        diag={m:stats(group,m) for m in ['g','r','short','geometry','fusion','one_second','simple','combined','fast','instant','paired','fixed_geo','fixed_plus']}
        audit[str(shift)]=diag
        for m,d in diag.items():
            print(shift,m,d['H']+d['B'],d['H'],d['B'],d['N'],d['picked15'],d['missing'],d['wrong'] if m in ('combined','paired') else '')
    with (OUT/'复测明细.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
    (OUT/'复测汇总.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    print(audit['model'],audit['changes_r'],audit['changes_g'])
    return a
if __name__=='__main__':audit()
