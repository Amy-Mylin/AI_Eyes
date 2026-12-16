"""锁定研究原片、固定空地开发帧和当前网格。只对传入该研究的已用开发资料取证。"""
from pathlib import Path
import json,hashlib,sys,subprocess
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
d=Path('Big_idea/验证记录/受控走廊摆障')
a=d/'A①_独立研究'
sc=Path('Main_Control/spatial_check')
q=sc/'results/depth_quality_20261113T033350390165Z'
v=q/'verified'
wf=sc/'results/wall_floor_20261113_105907'
m=Path('A_Eyes_Online/Main_Control/corridor/space.py')
src=[m,a/'基线_S1.3/corridor/space.py',sc/'check.py',sc/'engine.py',Path('A_Eyes_Online/联网链路测试/受控走廊/scenes.py'),
     a/'研究报告.md',a/'共用.py',q/'诊断结果.md',q/'result.json',q/'source_result.json',v/'result.json',v/'source_mapping.json']
assert sha(m)==sha(src[1])=='186567870afe77b8fa6d16decd065a6a7231e85245c4e3fdbc73da5069942d60'
for prefix in ('E3c','E3d','E3e'):
    src.extend(a.glob(prefix+'*.py'));src.extend((a/'输出').glob(prefix+'*.json'))
mapping=read(v/'source_mapping.json')
meta=read(q/'source_result.json')
alias=read(v/'result.json')
assert sha(q/'result.json')==sha(q/'source_result.json')
assert meta['intrinsics']==alias['intrinsics'] and meta['scale_m']==alias['scale_m']
count=0
for ph,alt in zip(meta['phases'],alias['phases'],strict=True):
    for fr,renamed in zip(ph['frames'],alt['frames'],strict=True):
        if fr['depthMetadata']['actual_exposure']!=130:continue
        for k in ('sdkFrame','sdkDepthMs','observedNs','depthMetadata'):assert fr[k]==renamed[k]
        for key,old in zip([renamed['file'],renamed['rgb'],*[r['file'] for r in renamed['infrared']]],
                           [fr['file'],fr['rgb'],*[r['file'] for r in fr['infrared']]],strict=True):
            assert mapping[key]['source']==old and sha(v/key)==mapping[key]['sha256']
            src.append(v/key);count+=1
for name in ('地面与空间核对.md','空地误报核对.md','review_orientation.py','orientation_review.json','paired_review.json','empty/manifest.json'):
    src.append(wf/name)
for row in read(wf/'empty/manifest.json')['stages'][0]['frames'][1::2]:
    src.extend([wf/'empty/00_空地'/row[k] for k in ('file','d435i_rgb_file')])
result={p.as_posix():sha(p) for p in src}
print(json.dumps(dict(head=subprocess.check_output(['git','-C','A_Eyes_Online','rev-parse','HEAD']).decode().strip(),
      mapped_images=count,files=result),ensure_ascii=False,indent=2))
