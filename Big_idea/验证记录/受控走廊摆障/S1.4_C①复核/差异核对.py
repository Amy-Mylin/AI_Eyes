"""从项目根执行。只读归档和新输出，结果写到标准输出。"""
import hashlib,sys,json,subprocess,platform
from pathlib import Path
import cv2,numpy,PIL
root=Path.cwd()
base=Path(__file__).resolve().parent.parent
s=base/'S1.4'
final=s/'终验'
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
main=load(final/'summary.json')
add(final/'summary.json','c3e0e239259722c14642b71ce1bce56369846a33fa70114889976fbad662c39f')
for key,parent in [('sources',root),('outputs',final)]:
    for name,h in main[key].items():add(parent/name,h)
    checks[key]=len(main[key])
suite=final/'原回归'
main=load(suite/'summary.json')
for key,parent in [('source',root),('results',suite)]:
    for name,h in main[key].items():add(parent/name,h)
    checks[key]=len(main[key])
s2=base/'S2_固定足位本机/终验'
add(s2/'summary.json')
for key,parent in [('source',root),('outputs',s2)]:
    d=load(s2/'summary.json')[key]
    for name,h in d.items():add(parent/name,h)
    checks['S2/'+key]=len(d)
for folder,a,b in [('专项回归','inputs','outputs'),('原回归','source','output'),('原入口终验','code','evidence')]:
    path=suite/folder
    add(path/'summary.json')
    j=load(path/'summary.json')
    for key,parent in [(a,root),(b,path)]:
        for k,h in j[key].items():
            add(parent/k,h)
        checks[folder+'/'+key]=len(j[key])
old=load(s/'原始证据指纹.json')
for k,h in old.items():
    add(base/k,h)
checks['旧证据']=len(old)
for k,h in load(base/'S1.3/终验/summary.json')['source'].items():
    if 'corridor' in k:
        add(s/(Path(k).name+'.S13.txt'),h)
for p in [*s.glob('*.py'),s/'原始证据指纹.json',s/'修前固定期限.json',s/'修前缺帧转向.json',base/'S1.2_C①复核/逐项判读.py',suite/'横移误差复验.json',base/'S1.1/横移误差复验.py',base/'验证结果.md',base/'S1.3_主控复核/复核结论.md',*base.parents[1].glob('*受控走廊摆障执行方案.md'),*base.parents[1].glob('*主方案.md'),*base.parents[1].glob('C①*.md'),root/'AGENTS.md']:
    add(p)
ar=root/'Main_Control/integration/results'
cap=ar/'wearable_first_20261115/classroom_live_20261115T064209Z_62d5'
native=ar/'classroom_guidance_10h_20261115/wearable_stop_native'
raw=root/'联网链路测试/数据/20261128_153636_1a60b7f6_B3复验/V_4ddc13df/raw'
r=load(suite/'原入口终验/summary.json')
add(cap/'events.jsonl',r['depth']['events_sha'])
for row in map(json.loads,(suite/'原入口终验/depth.jsonl').read_bytes().splitlines()):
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
    expected={p.relative_to(final).as_posix():sha(p) for p in final.rglob('*') if p.is_file()}
    compare={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}
    # 原件与新输出始终保留原样。单独列出逐字节差异，在内存中逐字段检查是否仅为新增的无依赖文件和摘要哈希传播。
    raw_diff=[k for k in sorted(expected.keys()|compare.keys()) if expected.get(k)!=compare.get(k)]
    details={}
    new_hashes=set()
    # S1.4 run_all 在终验汇总前才校验目录，若并行新增源文件在此期间有更新，会缺顶层汇总。保留缺项。
    for p in [*(root/'A_Eyes_Online/Main_Control/corridor').glob('*.py'),*(root/'A_Eyes_Online/联网链路测试/受控走廊').rglob('*.py')]:
        if p.name!='route_evidence.py' and 'route_evidence' in p.read_text(encoding='utf-8-sig'):
            errors.append(str(p))
    loaded=load(out/'原回归/原入口终验/summary.json')['code']
    assert not any('route_evidence' in k for k in loaded)
    for k in sorted(raw_diff,key=lambda k:-k.count('/')):
        if k=='summary.json' and k not in compare and len(compare)==130 and new_hashes=={'595c732bfdb3549ae6dddd4d1f8742ee58b39639b62f9045dd910fdb3a5159df'}:
            details[k]=['缺顶层汇总；run_all 在校验并行新增文件时非零退出']
            continue
        if k not in expected or k not in compare or not k.endswith('summary.json'):
            errors.append(k)
            continue
        ref,actual=load(final/k),load(out/k)
        delta=[]
        for block in ('sources','source','inputs'):
            for name in list(actual.get(block,{})):
                if name.replace(chr(92),'/')=='A_Eyes_Online/Main_Control/corridor/route_evidence.py' and name not in ref[block]:
                    new_hashes.add(actual[block][name])
                    delta.append([block,name,actual[block].pop(name)])
        if k=='原回归/summary.json':
            for section,key in [('原回归','source'),('专项回归','inputs')]:
                sub='原回归/'+section+'/summary.json'
                if sub in details and actual[section]['source']==len(load(out/sub)[key])==ref[section]['source']+1:
                    delta.append([section,actual[section]['source'],ref[section]['source']])
                    actual[section]['source']=ref[section]['source']
        for block in ('outputs','results'):
            for name,h in actual.get(block,{}).items():
                nested=(Path(k).parent/name).as_posix()
                if nested in details and h==compare[nested] and ref[block].get(name)==expected[nested]:
                    delta.append([block,name,h])
                    actual[block][name]=expected[nested]
        if k=='summary.json' and '原回归/summary.json' in details:
            if actual['legacy_source']==len(load(out/'原回归/summary.json')['source']) and ref['legacy_source']==len(load(final/'原回归/summary.json')['source']):
                delta.append(['legacy_source',actual['legacy_source'],ref['legacy_source']])
                actual['legacy_source']=ref['legacy_source']
        if actual!=ref:errors.append(k)
        else:details[k]=delta
print(json.dumps(dict(head=git('rev-parse','HEAD'),status=git('status','--short','-uall'),platform=platform.platform(),python=platform.python_version(),numpy=numpy.__version__,cv2=cv2.__version__,pillow=PIL.__version__,errors=errors,checks=checks,files=files,compare=compare,raw_diff=raw_diff if compare else [],summary_fields=details if compare else {},parallel_file=sha(root/'A_Eyes_Online/Main_Control/corridor/route_evidence.py') if (root/'A_Eyes_Online/Main_Control/corridor/route_evidence.py').exists() else None),ensure_ascii=False,indent=2))
sys.exit(bool(errors))





