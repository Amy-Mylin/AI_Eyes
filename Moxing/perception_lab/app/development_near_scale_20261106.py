"""同视频较近一图尺度草稿；只标可见部分，不训练或新增感知推理。"""

import copy
import json
import re

import cv2
import numpy as np
from PIL import Image

from eyeview_structure_batch_v1 import ROOT, polygon, render, save, sha
from semantic13_smoke_v1 import pair
from development_annotation_20261106 import COLORS


def main():
    data=ROOT/"data/development_near_scale_20261106"
    out=ROOT/"results/development_near_scale_20261106"
    assert not data.exists() and not out.exists(), "不覆盖既有版本"
    source=next(x for x in json.loads((ROOT/"results/development_capture_20261106/candidate_manifest.json").read_text(encoding="utf-8"))["items"] if x["id"]=="N06D02")
    image=Image.open(ROOT/source["image"]).convert("RGB")
    assert sha(ROOT/source["image"])==source["image_sha256"]
    helper=json.loads((ROOT/"results/sam_N06D02_draft/annotation.json").read_text(encoding="utf-8"))
    regions=[polygon("left_adjacent_floor",0,[(443,524),(604,524),(604,700),(425,700)]),
             polygon("right_adjacent_floor",0,[(1000,533),(1250,533),(1250,700),(1000,700)])]
    chair=copy.deepcopy(helper["regions"])
    for r in chair:
        r["holes"]=[h for h in r.get("holes",[]) if cv2.contourArea(np.asarray(h,np.int32))>=12]
    regions += chair
    regions += [polygon("upper_carton",11,[(699,385),(815,391),(850,431),(849,499),(707,491),(694,442)]),
                polygon("lower_carton",11,[(694,487),(851,499),(857,576),(730,576),(694,541)]),
                polygon("visible_horizontal_arm",10,[(724,490),(811,492),(824,497),(818,504),(730,499)]),
                polygon("crossing_arm_down",10,[(784,505),(796,506),(827,591),(815,591)]),
                polygon("crossing_arm_up",10,[(770,581),(781,586),(864,500),(854,493)])]
    risk=[{"id":"visible_chair_support","risk_type":"thin_support","expected_class_id":10,
           "points":[[617,609],[910,609],[910,719],[617,719]],"scope":"仅画内可见椅脚，不补画外脚端"}]
    annotation={"id":"N06D02","image":source["image"],"mask":str((data/"N06D02.png").relative_to(ROOT)),
       "coordinate_system":"pixel_xy_on_reference_png","regions":regions,"risk_attributes":risk,
       "human_review":{"status":"pending","source":None},"is_human_ground_truth":False,"training_allowed":False,
       "role":"new_development_near_scale_draft","source":source,
       "scope":"同N06V01的20s较近帧，与已审14s较远帧配对；两纸箱及椅子可见部分，椅脚端被画面裁掉不补画。其余未标255，不当背景。"}
    data.mkdir();out.mkdir()
    save(data/"N06D02.json",annotation)
    mask=render(regions,image.size);Image.fromarray(mask).save(data/"N06D02.png")
    item={"id":"N06D02","image":source["image"],"mask":annotation["mask"],
          "annotation":str((data/"N06D02.json").relative_to(ROOT)),"source_video":source["source_video"],
          "source_sha256":source["source_sha256"],"capture_batch":source["capture_batch"],
          "complete_capture_group":source["complete_capture_group"],"site_relation":"same_site_new_batch",
          "split":"new_development","human_review":"pending","training_allowed":False}
    item["binding"]={k:sha(ROOT/item[k])for k in ("image","mask","annotation")}
    colors=np.full((*mask.shape,3),145,np.uint8)
    for c,color in COLORS.items():colors[mask==c]=color
    valid=mask!=255;overlay=np.asarray(image).copy();overlay[valid]=(overlay[valid]*.5+colors[valid]*.5).astype(np.uint8)
    over=Image.fromarray(overlay)
    for name,img in (("original",image),("overlay",over),("labels",Image.fromarray(colors))):img.save(out/(name+'.png'))
    detail=Image.new("RGB",(640,380));box=(610,340,930,720)
    detail.paste(image.crop(box));detail.paste(over.crop(box),(320,0));detail.resize((1280,760),Image.Resampling.NEAREST).save(out/'detail.png')
    _,target,tx=pair(item)
    Image.fromarray(target).save(out/'input960_mask.png')
    Image.fromarray(cv2.resize(overlay,(960,540),interpolation=cv2.INTER_LINEAR)).save(out/'input960_overlay.png')
    old_annotation=json.loads((ROOT/'data/development_annotation_20261106/N06D01.json').read_text(encoding='utf-8'))
    assert old_annotation['human_review']['status']=='approved'
    sizes={}
    for label,arr in [('approved_far',np.asarray(Image.open(ROOT/old_annotation['mask']))),('near_draft',mask)]:
        sizes[label]={}
        for c in (10,11):
            yy,xx=np.where(arr==c)
            sizes[label][str(c)]={'label_pixels':int(len(xx)),'reference_bbox_wh':[int(xx.max()-xx.min()+1),int(yy.max()-yy.min()+1)],
                 'network_bbox_wh_approx':[round((xx.max()-xx.min()+1)*.75,1),round((yy.max()-yy.min()+1)*.75,1)]}
    save(data/'draft_manifest.json',{'items':[item],'human_approved':0,'training_allowed':False,
       'paired_approved_far_id':'N06D01','pairing_scope':'同原片同对象接近过程；视角/透视和可见范围同时变化，非严格单因素或实际距离标定'})
    assert np.array_equal(render(regions,image.size),np.asarray(Image.open(data/'N06D02.png')))
    save(out/'technical_checks.json',{'mask_mode':'L','dtype':'uint8','wh':list(image.size),
       'class_ids':np.unique(mask).tolist(),'repaint_exact':True,'input_transform':tx,'label_sizes':sizes,
       'old_far_annotation_sha256':sha(ROOT/'data/development_annotation_20261106/N06D01.json'),
       'annotation_tool_calls':1,'new_candidate_model_forwards':0,'training_steps':0,'human_approved':0})
    (out/'review.html').write_text('''<!doctype html><meta charset="utf-8"><title>较近一图尺度标注草稿</title>
<style>body{font:17px/1.6 system-ui;max-width:1400px;margin:24px auto;background:#f2f5f8;color:#172033}section{padding:20px;margin:20px 0;background:white}img{max-width:100%}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}</style>
<h1>N06D02：只复核新增较近一张，旧4张不重审</h1>
<p>来自N06V01的20s，配对已审14s远景N06D01。同场地新批次只用于开发；不补画外椅脚，不把未标当背景。紫10椅子、赭11纸箱、黄0地面候选、灰255未标。无距离、通行或独立场地结论。</p>
<section><h2>配对远景（已审，仅作参考）／新增较近原图</h2><div class="grid"><img src="../development_capture_20261106/frames/N06D01.png"><img src="original.png"></div></section>
<section><h2>新增草稿原图／叠加／单通道类别显示</h2><div class="grid"><img src="overlay.png"><img src="labels.png"></div><p><a href="../../data/development_near_scale_20261106/N06D02.json">可编辑JSON</a> · <a href="../../data/development_near_scale_20261106/N06D02.png">单通道类别PNG</a></p></section>
<section><h2>放大：两纸箱、白标签、交叉扶手及画内椅脚</h2><img src="detail.png"><p>轮廓工具仅辅助椅子提案，纸箱和交叉扶手为助手目视草稿，待本人复核。灰色不是可走结论。</p><details><summary>960完整画面预览（张量另上下补2像素）</summary><img src="input960_overlay.png"></details></section>''',encoding='utf-8')
    refs=re.findall(r'(?:href|src)="([^"]+)"',(out/'review.html').read_text(encoding='utf-8'))
    assert all((out/r).resolve().is_file()for r in refs)
    print({'drafts':1,'links_passed':len(refs),'label_sizes':sizes,'candidate_forwards':0,'training_steps':0})


if __name__=='__main__':main()
