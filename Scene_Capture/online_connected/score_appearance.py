"""逐张比较同一留出原图，保留全部得分并制作能直接查看的实拍与渲染对照。"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont


def quality(truth,pred):
    if truth.shape!=pred.shape:raise ValueError('输出尺寸与实拍原图不同')
    a=truth.astype(np.float32);b=pred.astype(np.float32)
    mse=float(np.mean((a-b)**2));psnr=10*np.log10(255.**2/max(mse,1e-8))
    a=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);b=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
    blur=lambda v:cv2.GaussianBlur(v,(11,11),1.5)
    ma,mb=blur(a),blur(b)
    va,vb=blur(a*a)-ma*ma,blur(b*b)-mb*mb;cov=blur(a*b)-ma*mb
    ssim=((2*ma*mb+6.5025)*(2*cov+58.5225))/((ma*ma+mb*mb+6.5025)*(va+vb+58.5225))
    return {'psnr_db':float(psnr),'luma_ssim':float(ssim[5:-5,5:-5].mean())}


def score(data,old,new,out,plate):
    meta=json.loads((data/'views.json').read_text(encoding='utf8'))
    rows={r['frame']:r for r in meta['rows']}
    dirs=[{int(p.stem.split('_')[-1]):p for p in d.glob('*.png')} for d in [old,new]]
    common=sorted(dirs[0].keys()&dirs[1].keys());records=[]
    if not common:raise ValueError('没有共同留出的照片')
    for n in common:
        truth=cv2.imread(str(data/'images'/rows[n]['image']));results=[quality(truth,cv2.imread(str(dr[n]))) for dr in dirs]
        records.append(dict(frame=n,old=results[0],new=results[1]))
    values={m:{metric:np.percentile([r[m][metric] for r in records],[10,50,90]).tolist()
               for metric in ('psnr_db','luma_ssim')} for m in ('old','new')}
    package=dict(source=meta['capture'],same_heldout=len(records),all_old_heldout=len(dirs[0]),all_new_heldout=len(dirs[1]),
                 p10_p50_p90=values,improved_psnr=sum(r['new']['psnr_db']>r['old']['psnr_db'] for r in records),per_view=records,
                 scope='共同留出的原生720p彩色图；不参加外观训练，几何可以使用同源的图片、深度与机位')
    out.write_text(json.dumps(package,ensure_ascii=False,indent=2),encoding='utf8')
    if plate:
        W,H=410,231;gap=7;band=40;margin=16
        im=Image.new('RGB',(3*W+2*gap+2*margin,band+3*(H+25)+margin),(20,36,43));draw=ImageDraw.Draw(im)
        try:font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17);small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',14)
        except OSError:font=small=ImageFont.load_default()
        for i,label in enumerate(('实拍原图','原机位训练的高斯','重新校正机位后的高斯')):
            draw.text((margin+i*(W+gap),10),label,font=font,fill='#ecf3f2')
        used=set();candidates=[common[round((len(common)-1)*q)] for q in (.12,.57,.83)]
        for j,n in enumerate(candidates):
            y=band+j*(H+25)
            for i,f in enumerate([data/'images'/rows[n]['image'],dirs[0][n],dirs[1][n]]):
                raw=Image.open(f).convert('RGB');raw.thumbnail((W,H),Image.Resampling.LANCZOS);im.paste(raw,(margin+i*(W+gap),y))
            draw.text((margin,y+H+2),f'留出原帧 {n}',font=small,fill='#b6cacc');used.add(n)
        im.save(plate,quality=94,subsampling=0)
    print(len(common),values,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for s in ('data','old','new','result'):p.add_argument(s,type=Path)
    p.add_argument('--plate',type=Path)
    a=p.parse_args();score(a.data,a.old,a.new,a.result,a.plate)
