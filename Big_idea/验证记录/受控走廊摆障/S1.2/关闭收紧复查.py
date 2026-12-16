"""额外对照。复用 C① 的分叉生成与独立核算，在本进程关闭理想合成精度。"""
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'S1.1_C①复核'))
import 原轨迹转向 as fixture
from cases import Run
from scenes import K


def no_tightening(*args):
    run = Run(*args)
    run.agent.k = dict(K,source='synthetic_without_plane_tightening')
    return run


if __name__=='__main__':
    fixture.Run = no_tightening
    result = {}
    for hz in (15,30):
        rows = fixture.run(hz)
        hazard = [r for r in rows if r['outer_budget']>=1.5]
        same = [r for r in rows if r['vx']==.375]
        result[hz] = dict(hazard=len(hazard),same=len(same),
                         normal_go=sum(r['status']=='可通行' for r in same),rows=rows)
        assert not any(r['plane'] or r['permission'] for r in rows)
        assert hazard and all(r['status']!='可通行' for r in hazard)
    print(json.dumps(result,ensure_ascii=False,indent=2))
