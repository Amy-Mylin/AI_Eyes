"""保存误分候选地面的真实失败；颜色和排名不代表碰撞风险等级。"""
import argparse
import json
import shutil

import cv2
import numpy as np

from metrics import CITY_TO_COMMON, SANPO_TO_COMMON, RISK_IDS, read_truth
from runtime import ROOT, CITY_COLORS, imread, imwrite, overlay
from video import annotate

p=argparse.ArgumentParser()
p.add_argument("tag")
p.add_argument("--count",type=int,default=5)
args=p.parse_args()
directory=ROOT/"results"/args.tag
rows=[json.loads(line) for line in (directory/"quality.jsonl").read_text().splitlines()]
chosen=sorted(rows,key=lambda r:r["risk_as_ground"],reverse=True)[:args.count]
target=ROOT/"results/failures"/args.tag
target.mkdir(parents=True,exist_ok=True)
common_colors=np.array([CITY_COLORS[np.flatnonzero(CITY_TO_COMMON==i)[0]] for i in range(13)])
index=[]
for row in chosen:
    image=imread(ROOT/row["image"])
    truth=read_truth(ROOT/row["mask"])
    mask=cv2.imdecode(np.fromfile(directory/"masks"/(row["id"]+".png"),dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
    common=SANPO_TO_COMMON[truth]
    colors=np.full_like(image,[0,153,255])
    supported=common!=255
    colors[supported]=common_colors[common[supported]][:,::-1]
    colors[truth==0]=[50,50,50]
    gt_overlay=cv2.addWeighted(image,.5,colors,.5,0)
    errors=image.copy()
    bad=(mask==1)&np.isin(truth,RISK_IDS)
    errors[bad]=[0,0,255]
    panels=[annotate(image,["原图",row["id"][:26]],width=640),
            annotate(gt_overlay,["人工真值共有类别", "橙色：不在共有类；灰色：未标注"],width=640),
            annotate(overlay(image,mask),[args.tag,"距离/通行/规划：未验证"],width=640),
            annotate(errors,["红色：障碍候选真值误分sidewalk",f"{row['risk_as_ground']}像素 / 风险标注{row['risk_pixels']}像素"],width=640)]
    panels=[cv2.resize(panel,(640,360)) for panel in panels]
    montage=np.concatenate([np.concatenate(panels[:2],axis=1),np.concatenate(panels[2:],axis=1)],axis=0)
    name=row["id"]
    imwrite(target/(name+".jpg"),montage)
    shutil.copy2(ROOT/row["image"],target/(name+"_original.png"))
    shutil.copy2(directory/"masks"/(name+".png"),target/(name+"_prediction.png"))
    index.append({"id":name,"source":row["image"],"truth":row["mask"],
                  "risk_as_ground_pixels":row["risk_as_ground"],"risk_pixels":row["risk_pixels"],
                  "labels_present":np.unique(truth).tolist(),"preview":str((target/(name+".jpg")).relative_to(ROOT))})
(target/"index.json").write_text(json.dumps(index,indent=2))
print(json.dumps(index,indent=2))
