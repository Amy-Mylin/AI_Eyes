"""从项目根执行。只读归档和新输出，结果写到标准输出。"""
import hashlib,sys,json,subprocess,platform
from pathlib import Path
import cv2,numpy,PIL
root=Path.cwd()
base=Path(__file__).resolve().parent.parent
s=base/'S1.1'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    return json.loads(p.read_bytes())
def git(*args):
    return subprocess.check_output(['git','--no-optional-locks','-C','A_Eyes_Online','-c','core.quotepath=false',*args]).decode().strip()
files={}
errors=[]
checks={}
def add(p,expected=None):
    key=p.relative_to(root).as_posix()
    files[key]=sha(p)
    if expected and files[key]!=expected:
        errors.append(key)
for folder,a,b in [('统一复验','source','output'),('统一原入口','code','evidence'),('S1',None,'evidence')]:
    path=base/folder if not a else s/folder
    add(path/'summary.json')
    j=load(path/'summary.json')
    for key,parent in [(a,root),(b,path)]:
        if key:
            for k,h in j[key].items():
                add(parent/k,h)
            checks[folder+'/'+key]=len(j[key])
    if not a:
        for k,h in j['code'].items():
            p=root/k
            add(s/('S1_'+p.name+'.txt') if p.name in ('decision.py','silent.py') else p,h)
for p in [s/'横移误差复验.py',s/'横移误差复验.json',s/'原地几何复查.md',base/'验证结果.md',*base.parents[1].glob('*受控走廊摆障执行方案.md'),*base.parents[1].glob('*主方案.md'),*base.parents[1].glob('C①*.md'),root/'AGENTS.md']:
    add(p)
ar=root/'Main_Control/integration/results'
cap=ar/'wearable_first_20261115/classroom_live_20261115T064209Z_62d5'
native=ar/'classroom_guidance_10h_20261115/wearable_stop_native'
raw=root/'联网链路测试/数据/20261128_153636_1a60b7f6_B3复验/V_4ddc13df/raw'
r=load(s/'统一原入口/summary.json')
add(cap/'events.jsonl',r['depth']['events_sha'])
for row in map(json.loads,(s/'统一原入口/depth.jsonl').read_bytes().splitlines()):
    for ext in ('png','jpg'):
        add(native/f"{row['seq']:06d}.{ext}",row[ext+'_sha'])
gap=root/'Main_Control/spatial_check/results/connected_bypass_candidate_20261115/real_gap_62d5.json'
add(gap)
for row in load(gap)['rows']:
    for ext in ('png','jpg'):
        add(cap/f"{row['seq']:06d}.{ext}",row['depthSha256' if ext=='png' else 'rgbSha256'])
for k,h in r['motion']['inputs'].items():
    add((raw/k).resolve(),h)
add(raw/'live/run.json')
manifest=load(raw.parent/'raw_sha256.json')
add(raw/'capture.json',manifest['capture.json'])
pairs=[k for k in manifest if k.startswith(('cam0/','cam1/'))]
for k in pairs:
    if sha(raw/k)!=manifest[k]:
        errors.append(k)
checks['B3 images']=len(pairs)
compare={}
if len(sys.argv)>1:
    out=Path(sys.argv[1])
    for name in ('复验','原入口'):
        old=s/('统一'+name)
        new=out/name
        paths=sorted({p.name for d in (old,new) for p in d.iterdir()})
        compare[name]={k:sha(new/k) if (new/k).is_file() else None for k in paths}
        errors.extend(name+'/'+k for k in paths if not (old/k).is_file() or sha(old/k)!=compare[name][k])
    key='横移误差复验.json'
    compare[key]=sha(out/key)
    if compare[key]!=sha(s/key):
        errors.append(key)
print(json.dumps(dict(head=git('rev-parse','HEAD'),status=git('status','--short','-uall'),platform=platform.platform(),python=platform.python_version(),numpy=numpy.__version__,cv2=cv2.__version__,pillow=PIL.__version__,errors=errors,checks=checks,files=files,compare=compare),ensure_ascii=False,indent=2))
sys.exit(bool(errors))
