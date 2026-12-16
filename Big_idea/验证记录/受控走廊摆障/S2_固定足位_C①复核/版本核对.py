"""只核固定足位采集、读回和实际用到的来源，不将并行走廊改动计入。"""
from pathlib import Path
import hashlib,json,subprocess,sys
base=Path(__file__).resolve().parent.parent
s=base/'S2_固定足位本机'
f=s/'终验'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads((f/'summary.json').read_bytes())
items={};diff=[]
for parent,manifest in [(Path.cwd(),m['source']),(f,m['outputs'])]:
    for k,h in manifest.items():
        p=parent/k
        key=p.relative_to(Path.cwd()).as_posix()
        items[key]=digest(p)
        if items[key]!=h:diff.append(key)
for p in [f/'summary.json',s/'本机采集与离线复验.md',base/'S1.3/S2固定足位最小采集安排.md',base/'S1.4_主控复核/复核结论.md']:
    items[p.relative_to(Path.cwd()).as_posix()]=digest(p)
if digest(f/'summary.json')!='225a8d40f8a7864f4cd0ca157ed0dd0c74678da59974cdd2277c0673bac53836':diff.append('summary')
print(json.dumps(dict(head=subprocess.check_output(['git','-C','A_Eyes_Online','rev-parse','HEAD']).decode().strip(),files=items,errors=diff),ensure_ascii=False,indent=2))
sys.exit(bool(diff))
