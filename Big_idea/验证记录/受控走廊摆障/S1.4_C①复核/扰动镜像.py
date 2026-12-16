"""不调参数。重渲染 C02 镜像，全程使用另一组确定的逐像素独立 ±3 毫米扰动。
无扰动对照由同一份 S1.4 原回归提供，按相同时标和输入 SHA 对齐。
"""
import sys,json
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'S1.3_C①复核'))
from 复核输入 import Session,BOX,schedule,at,points,lines,BASE

def run(hz):
    truth=points('C02_right')
    ref=lines(BASE/f'S1.4/终验/原回归/关闭整趟/C02_right_{hz}_mirror.jsonl')
    s=Session()
    box=(-BOX[1],-BOX[0],*BOX[2:])
    rows=[]
    for seq,t in schedule(str(hz),13.2):
        x,z=at(truth,t)
        q=s.step(seq,t,-x,z,boxes=(box,),active=t>=4.2,mode='noise',mm=3,seed=140000+seq)
        if t<4.2:continue
        prev=ref[len(rows)]
        assert (q['seq'],q['now'],q['source_sha'])==(prev['seq'],prev['now'],prev['sha'])
        assert prev['status']=='可通行' and not q['plane']
        rows.append(q)
    assert len(rows)==len(ref)
    spans=[]
    for r in rows:
        if r['status']!='可通行':
            if not spans or 'resumed' in spans[-1]:
                spans.append(dict(first=r['seq'],at=r['now'],cause=r['reason'],detail=r['stop'].get('reason')))
            spans[-1]['last']=r['seq']
        elif spans and 'resumed' not in spans[-1]:
            spans[-1].update(resumed=r['seq'],since=r['now'],why=r['reason'])
    return dict(hz=hz,frames=len(rows),states=Counter(r['status'] for r in rows),spans=spans,
        first=next((r for r in rows if r['status']!='可通行'),None),
        joined=[r['seq'] for r in rows if r['rejoined']],events=[(r['seq'],e) for r in rows for e in r['events']])
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        print(json.dumps(list(pool.map(run,(15,30))),indent=2,ensure_ascii=False,default=lambda x:x.item()))
