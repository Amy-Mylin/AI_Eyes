"""只读计算165408原始112组RGB-D哈希，供开发配准拒绝来源帧改动。"""
import json
from pathlib import Path
from live_update import hash_file

base=Path(__file__).resolve().parent
capture=base/'captures/20261109_165408'
meta=json.loads((capture/'capture.json').read_text(encoding='utf8'))
files=[{'path':'capture.json','sha256':hash_file(capture/'capture.json')}]
for row in meta['samples']:
    for folder in ('rgb','depth'):
        name=f"{folder}/{row['id']}.png"
        files.append({'path':name,'sha256':hash_file(capture/name)})
out={'schema':'scene-pose-source-hashes.v1','capture_id':capture.name,'sample_count':len(meta['samples']),
     'files':files,'note':'原始文件只读SHA-256；本清单不声称米制位姿真值或跨像素标定已验证'}
target=base/'evidence/pose_source_hashes_v1.json'
target.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
print(target,len(files))
