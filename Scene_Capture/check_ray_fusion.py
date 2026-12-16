"""静止实录回放与变化/未知软件检查，不访问相机。"""
from pathlib import Path
import json,importlib.util
import numpy as np,cv2
from live_update import RayFusion
base=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('previous',base/'evidence/ray_fusion_v1.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
scene=base/'captures/20261109_184803_dynamic'
meta=json.loads((scene/'result.json').read_text())
files=sorted((scene/'samples').glob('*.npz'))[10:]
models=[old.RayFusion((240,320)),RayFusion((240,320))];counts=[[],[]]
for path in files:
    z=np.load(path)['depth'][::2,::2]*meta['depth_scale'];rgb=cv2.imread(str(path.with_suffix('.jpg')))[::2,::2]
    for i,model in enumerate(models):counts[i].append(model.update(z,rgb)[0])
report={'source':str(scene),'scope':'同一静止实录抽样回放，已用于开发调整，非独立验证；时间采样约0.3秒，不等于实时15FPS延迟','frames':len(files),'cleared_ray_median':[float(np.median(x[10:])) for x in counts],'cleared_ray_p95':[float(np.percentile(x[10:],95)) for x in counts]}
# 平面前方物体移开后应清除旧前景，无效观测不能清除。
f=RayFusion((30,30));c=np.zeros((30,30,3),np.uint8);z=np.ones((30,30),np.float32)*2;z[8:22,8:22]=1
for _ in range(6):f.update(z,c)
for _ in range(6):f.update(np.zeros_like(z),c)
assert abs(f.z[15,15]-1)<.01
times=[]
for i in range(8):
    f.update(np.full_like(z,2),c)
    if f.z[15,15]>1.9:times.append(i+1)
assert times and times[0]<=6
for _ in range(6):f.update(z,c)
assert abs(f.z[15,15]-1)<.01
report['synthetic_checks']={'unknown_retains_surface':True,'removed_object_clears_within_frames':times[0],'returned_object_restored':True}
(base/'evidence/ray_fusion_v2_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(report,ensure_ascii=False,indent=2))
