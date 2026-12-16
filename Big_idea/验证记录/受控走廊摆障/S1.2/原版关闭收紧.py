"""只在本进程装入与 S1.1 清单一致的四个源码副本，不写回工作区。"""
from pathlib import Path
import json
import sys
import types
import hashlib
import importlib

import 关闭收紧复查 as probe
import cases

here = Path(__file__).resolve().parent
manifest = json.loads((here.parent/'S1.1/统一复验/summary.json').read_bytes())
for name in ('space','trend','decision','silent'):
    source = here/(name+'.py.S11.txt')
    code = source.read_bytes()
    assert hashlib.sha256(code).hexdigest()==manifest['source'][str(
        Path('A_Eyes_Online/Main_Control/corridor')/(name+'.py'))]
    mod = types.ModuleType('corridor.'+name)
    mod.__file__ = str(source)
    mod.__package__ = 'corridor'
    sys.modules[mod.__name__] = mod
    exec(compile(code,str(source),'exec'),vars(mod))
probe.Run = importlib.reload(cases).Run
probe.fixture.Run = probe.no_tightening
out = {}
for hz in (15,30):
    rows = probe.fixture.run(hz)
    danger = [r for r in rows if r['outer_budget']>=1.5]
    same = [r for r in rows if r['vx']==.375]
    assert not any(r['plane'] for r in rows)
    out[hz] = dict(danger=len(danger),unsafe=sum(r['status']=='可通行' for r in danger),
                   normal=len(same),normal_go=sum(r['status']=='可通行' for r in same),rows=rows)
print(json.dumps(out,ensure_ascii=False,indent=2))
