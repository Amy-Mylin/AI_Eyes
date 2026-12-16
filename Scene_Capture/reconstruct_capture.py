"""从已结束的RGB-D采集恢复相机轨迹；不打开设备。"""
from pathlib import Path
import argparse, json, shutil
import numpy as np
import pycolmap as p

parser=argparse.ArgumentParser()
parser.add_argument('capture')
args=parser.parse_args()
base=Path(args.capture).resolve()
meta=json.loads((base/'capture.json').read_text(encoding='utf8'))
work=base/'reconstruction';work.mkdir(exist_ok=False)
imgs=work/'images';imgs.mkdir()
samples=[s for s in meta['samples'] if s['elapsed_s']>=3]
indices=np.unique(np.linspace(0,len(samples)-1,min(60,len(samples))).astype(int))
selected=[samples[i] for i in indices]
for s in selected:shutil.copy2(base/'rgb'/(s['id']+'.png'),imgs/(s['id']+'.png'))
(work/'selected.json').write_text(json.dumps(selected,indent=2),encoding='utf8')
db=work/'features.db'
ex=p.FeatureExtractionOptions();ex.num_threads=6;ex.sift.max_num_features=6000
reader=p.ImageReaderOptions();reader.camera_model='PINHOLE'
k=meta['color'];reader.camera_params=','.join(str(k[n]) for n in ['fx','fy','ppx','ppy'])
if any(abs(x)>1e-7 for x in k['coeffs']):
    raise RuntimeError('RGB存在非零畸变，需先校正后再使用PINHOLE重建')
p.extract_features(db,imgs,camera_mode=p.CameraMode.SINGLE,reader_options=reader,extraction_options=ex,device=p.Device.cpu)
ma=p.FeatureMatchingOptions();ma.num_threads=6
p.match_exhaustive(db,matching_options=ma,device=p.Device.cpu)
out=work/'sparse';out.mkdir()
opts=p.IncrementalPipelineOptions();opts.num_threads=6;opts.random_seed=42
opts.ba_refine_focal_length=False;opts.ba_refine_extra_params=False
models=p.incremental_mapping(db,imgs,out,opts)
reports=[]
for key,m in models.items():
    reports.append({'model':key,'registered':m.num_reg_images(),'points':m.num_points3D(),'error_px':m.compute_mean_reprojection_error()})
(work/'sfm_summary.json').write_text(json.dumps(reports,indent=2),encoding='utf8')
if not reports:raise RuntimeError('相机位姿恢复失败；不生成伪造轨迹')
best=max(reports,key=lambda r:r['registered'])
if best['registered']<15:raise RuntimeError('注册视角不足，需检查移动素材')
target=work/'dataset';(target/'sparse/0').mkdir(parents=True);(target/'images').mkdir()
models[best['model']].write(target/'sparse/0')
for im in models[best['model']].images.values():shutil.copy2(imgs/im.name,target/'images'/im.name)
print(json.dumps(reports),flush=True)
