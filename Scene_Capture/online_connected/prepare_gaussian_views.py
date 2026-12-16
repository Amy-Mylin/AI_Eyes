"""将带原始机位和深度依据的照片交给项目现有 Brush 训练入口。"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def prepare(source,out,extra=None):
    record=json.loads((source/'views.json').read_text(encoding='utf8'));out.mkdir(parents=True,exist_ok=False)
    extra_poses={}
    if extra:
        more=json.loads(extra.read_text(encoding='utf8'))
        if more['map_version']!=record['map_version']:raise ValueError('补建机位不属于原地图')
        extra_poses={r['frame']:r['pose'] for r in more['accepted']}
    native=out/'native';files=native/'detail-frames';files.mkdir(parents=True)
    registered=out/'registered';registered.mkdir()
    rows=[];frames=[];images=[]
    for row in record['rows']:
        raw=row['pose'] if row['pose'] is not None else extra_poses.get(row['frame'])
        if raw is None:continue
        pose=np.asarray(raw).reshape(4,4);number=row['frame'];stem=f'{number:06d}'
        img=cv2.imread(str(source/'images'/row['image']),cv2.IMREAD_COLOR)
        k=record['native']
        if img is None or img.shape[:2]!=(k['height'],k['width']):raise ValueError('原生照片与标定不符')
        if not cv2.imwrite(str(files/(stem+'-rgb.png')),img,[cv2.IMWRITE_PNG_COMPRESSION,1]):raise IOError('图像写入失败')
        rows.append([row['stamp_s'],*pose[:3,3],*Rotation.from_matrix(pose[:3,:3]).as_quat(),number])
        frames.append({'stem':stem,'frame_id':number});images.append({'frame':str(number),'stamp_s':row['stamp_s']})
    (files/'frames.jsonl').write_text(''.join(json.dumps(f)+'\n' for f in frames))
    (native/'calibration.json').write_text(json.dumps({'color':record['native']}))
    (registered/'metadata.json').write_text(json.dumps({'records':images,'source':record['capture']}))
    np.savetxt(out/'poses.txt',rows,fmt='%.12f')
    (out/'origin.json').write_text(json.dumps(dict(map_version=record['map_version'],run=record['run'],views=len(rows),
        source=str(source),extra=str(extra) if extra else None)),encoding='utf8')
    print('native views',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--extra',type=Path)
    a=p.parse_args();prepare(a.source,a.out,a.extra)
