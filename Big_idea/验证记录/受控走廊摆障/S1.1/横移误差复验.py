"""B① 补充复核。相同的注入位姿、不同的深度图。只从项目根目录运行。"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path.cwd()/'A_Eyes_Online/联网链路测试/受控走廊'))
import replay
from scenes import L,render
from cases import Run


def run(drift):
    case = Run('error',())
    for z in np.linspace(-2.2,0,9):
        case.step(x=.8,z=float(z),active=False)
    rows = []
    for j in range(1,8):
        t = 4.2+j/15
        x = .8+(L.error*(j-4)/3 if drift else 0.)
        raw,pose = render((),x,.02*j)
        # 传给候选的支点横向位置始终为 0.8 米。真值 x 只用于生成深度和事后对照。
        pose = pose.copy()
        pose[0,3] = .8+pose[0,2]*L.pivot_forward
        row = case.agent.consume(seq=9+j,t=t,now=t+.02,deadline=t+.5,key=('error','sim-Z16',1),
                raw=raw,pose=pose,up=[0,1,0],confirmed=[0,0,1],scene_until=45,
                digest=hashlib.sha256(raw.tobytes()).hexdigest())
        rows.append(dict(synthetic=True,render_x=x,input_pose=pose.tolist(),seq=row['seq'],
                         trend=row['trend'],stop=row['stop'],status=row['status'],reason=row['reason']))
    return rows


if __name__=='__main__':
    normal,biased = run(False),run(True)
    assert all(a['input_pose']==b['input_pose'] for a,b in zip(normal,biased))
    assert normal[-1]['stop']['status']=='已观测'
    assert biased[-1]['stop']['status']=='受阻' and biased[-1]['status']=='受阻'
    print(json.dumps(dict(normal=normal,biased=biased),ensure_ascii=False,indent=2))
