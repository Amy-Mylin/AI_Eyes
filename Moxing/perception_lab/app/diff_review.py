"""检查FP16新出现的二维误分，保存真实差异图供人工审阅。"""
import json

import cv2
import numpy as np

from metrics import read_truth, RISK_IDS
from runtime import ROOT, imread, imwrite, overlay
from video import annotate

entries={e["id"]:e for e in json.loads((ROOT/"data/manifest.json").read_text())}
regressions=json.loads((ROOT/"results/fp16_regression.json").read_text())
records=[]
out=ROOT/"results/fp16_review"
out.mkdir(exist_ok=True)
for item in regressions:
    for row in item["largest_extra_risk_pixels"][:2]:
        entry=entries[row["id"]]
        image=imread(ROOT/entry["image"])
        truth=read_truth(ROOT/entry["mask"])
        masks=[]
        for precision in ["fp32","fp16"]:
            path=ROOT/f"results/{item['model']}_{item['side']}_{precision}_torch_dev/masks/{row['id']}.png"
            masks.append(cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_GRAYSCALE))
        new=(masks[1]==1)&(masks[0]!=1)&np.isin(truth,RISK_IDS)
        fixed=(masks[1]!=1)&(masks[0]==1)&np.isin(truth,RISK_IDS)
        marked=image.copy()
        marked[new]=[0,0,255]
        marked[fixed]=[0,255,0]
        panels=[annotate(overlay(image,masks[0]),["FP32参照",row["id"][:26]],width=640),
                annotate(overlay(image,masks[1]),["FP16",f"净新增风险误分 {row['extra_risk_ground_pixels']}像素"],width=640),
                annotate(marked,["红：FP16新增；绿：FP16修复", "仅二维像素差异，几何风险未验证"],width=640)]
        name=f"{item['model']}_{item['side']}_{row['id']}.jpg"
        imwrite(out/name,np.concatenate(panels,axis=1))
        records.append({"model":item["model"],"side":item["side"],"id":row["id"],
                        "new_risk_pixels":int(new.sum()),"fixed_risk_pixels":int(fixed.sum()),
                        "preview":str((out/name).relative_to(ROOT))})
(out/"index.json").write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
