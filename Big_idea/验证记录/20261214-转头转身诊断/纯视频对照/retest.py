"""独立目录回放既有的双目帧，不覆盖原对照结果。"""
import inputs as src
from windows import CLOCK,EVENTS,tasks,identity
import sys,json,hashlib
BASE=src.OUT
OUT=src.HERE/'融合复查'
OUT.mkdir(exist_ok=True)
def schedule():
    return [(identity(c,s)+suffix,c,round(h+shift,4)) for c,s,h in tasks()
            if any(s in times for times in EVENTS[c].values())
            for shift,suffix in [(0,''),(.25,'_late')]]

if __name__=='__main__':
    mode=sys.argv[1]
    src.OUT=OUT
    if mode=='prepare':
        for code in ('B3','A','D','V'):
            src.prepare(code)
            path=code+'_input.json'
            assert (OUT/path).read_bytes()==(BASE/path).read_bytes()
        (OUT/'windows.json').write_text(json.dumps(schedule()))
    if mode=='stereo':
        import guard
        for c in CLOCK:guard.run(c)
    if mode=='model':
        import replay_reviv as rr
        rr.inter=src.CACHE/'verify_tokens'
        rr.inter.mkdir(exist_ok=True)
        rr.encode()
        rr.generate()
        rr.decode()

