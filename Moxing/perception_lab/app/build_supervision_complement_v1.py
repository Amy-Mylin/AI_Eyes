"""从允许训练的旧教室原片准备一张互补监督草稿；不改变开发组或开训。"""

import copy
import json
import re
import cv2
import numpy as np
from PIL import Image
from eyeview_structure_batch_v1 import ROOT,polygon,render,save,sha
from semantic13_smoke_v1 import pair
from development_annotation_20261106 import COLORS


def main():
    data=ROOT/'data/supervision_complement_v1';out=ROOT/'results/supervision_complement_v1'
    assert not data.exists() and not out.exists()
    source_path='data/xiamen_capture_incoming/phone_originals_20261104/VID_20261104_104740.mp4'
    scenes=json.loads((ROOT/'data/xiamen_capture_incoming/phone_originals_20261104/scene_groups.json').read_text(encoding='utf-8'))
    source=next(r for r in scenes['items']if r['id']=='N04V04')
    assert sha(ROOT/source_path)==source['sha256'] and source['id'] in scenes['train_development_candidate_ids']
    image_path='results/allowed_material_visual_audit_v1/classroom_10_5.png'
    image=Image.open(ROOT/image_path).convert('RGB')
    regions=[polygon('clear_floor',0,[(610,535),(710,535),(710,573),(610,573)]),
             polygon('floor_between_legs',0,[(780,465),(831,465),(840,511),(781,511)]),
             polygon('table_pedestal_negative',5,[(704,429),(725,429),(725,482),(704,482)]),
             polygon('tabletop_negative',5,[(641,367),(714,367),(714,377),(641,377)]),
             polygon('foreground_table_negative',5,[(403,615),(510,615),(510,665),(403,665)])]
    tool=json.loads((ROOT/'results/sam_supervision_complement_v1/annotation.json').read_text(encoding='utf-8'))
    regions+=copy.deepcopy(tool['regions'])
    regions.append(polygon('uncertain_rear_foot_overlap',255,[(779,492),(801,492),(801,505),(779,505)]))
    annotation={'id':'T01','image':image_path,'mask':str((data/'T01.png').relative_to(ROOT)),
        'coordinate_system':'pixel_xy_on_reference_png','regions':regions,
        'risk_attributes':[{'id':'chair_feet','risk_type':'thin_support','expected_class_id':10,
                           'points':[[278,447],[873,447],[873,534],[278,534]]}],
        'human_review':{'status':'pending','source':None},'is_human_ground_truth':False,'training_allowed':False,
        'role':'training_annotation_candidate_pending_review','scope':'仅两处选定椅子可见部件、椅脚和局部地面/桌体负例；不把其余桌椅当背景，桌脚与椅脚不清的重叠区255。',
        'source':{'video_id':'N04V04','source_video':source_path,'source_sha256':source['sha256'],
                  'requested_seconds':10.5,'decoded_pts_seconds':10.497344444444446,
                  'native_wh':[1920,1080],'reference_wh':[1280,720],'scale_xy':[2/3,2/3],
                  'capture_round':source['capture_round'],'scene_group':source['scene_group'],
                  'instance_identity':'unknown; different instance not claimed'},
        'annotation_origin':'SAM提示轮廓＋助手目视负例/忽略；待真人复核，不是模型真值'}
    data.mkdir();out.mkdir()
    save(data/'T01.json',annotation)
    mask=render(regions,image.size);Image.fromarray(mask).save(data/'T01.png')
    item={'id':'T01','image':image_path,'mask':annotation['mask'],'annotation':str((data/'T01.json').relative_to(ROOT))}
    item['binding']={k:sha(ROOT/item[k])for k in ('image','mask','annotation')}
    save(data/'draft_manifest.json',{'items':[item],'human_approved':0,'training_allowed':False,
        'purpose':'older_train_source_complementary_chair_and_table_negative_draft','not_from_nov6_dev':True})
    colors=np.full((*mask.shape,3),145,np.uint8)
    for c,color in COLORS.items():colors[mask==c]=color
    valid=mask!=255;over=np.asarray(image).copy();over[valid]=(over[valid]*.5+colors[valid]*.5).astype(np.uint8)
    for name,img in [('original',image),('overlay',Image.fromarray(over)),('labels',Image.fromarray(colors))]:img.save(out/(name+'.png'))
    for name,box in [('left',(270,330,410,535)),('center',(695,355,880,540))]:
        detail=Image.new('RGB',((box[2]-box[0])*2,box[3]-box[1]));detail.paste(image.crop(box));detail.paste(Image.fromarray(over).crop(box),(box[2]-box[0],0));detail=detail.resize((detail.width*3,detail.height*3),Image.Resampling.NEAREST);detail.save(out/(name+'_detail.png'))
    _,target,tx=pair(item);Image.fromarray(target).save(out/'input960_mask.png')
    Image.fromarray(cv2.resize(over,(960,540),interpolation=cv2.INTER_LINEAR)).save(out/'input960_overlay.png')
    assert np.array_equal(mask,np.asarray(Image.open(data/'T01.png')))
    save(out/'technical_checks.json',{'canonical_repaint_exact':np.array_equal(mask,render(regions,image.size)),
        'image_mask_wh':list(image.size),'mode':'L','ids':np.unique(mask).tolist(),'input_transform':tx,
        'input_class_pixels':{str(c):int((target==c).sum())for c in np.unique(target)},
        'training_steps':0,'candidate_model_forwards':0,'annotation_tool_calls':1,'human_approved':0})
    (out/'review.html').write_text('''<!doctype html><meta charset="utf-8"><title>旧允许训练素材互补草稿T01</title>
<style>body{font:17px/1.6 system-ui;max-width:1400px;margin:24px auto;background:#f2f5f8;color:#172033}section{background:white;padding:20px;margin:20px 0}img{max-width:100%}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}</style>
<h1>T01：旧教室允许训练来源的一张互补草稿</h1><p>来自11月4日N04V04，非11月6日开发组。只复核两处选定椅子、细腿、可见空隙和蓝色桌体负例；其余灰255未标，不当背景。紫10椅子、蓝5静态实体、黄0硬质地面候选。没有新纸箱正例，不称整个场景无纸箱。</p>
<section><h2>原图／草稿</h2><div class="grid"><img src="original.png"><img src="overlay.png"></div><img src="labels.png"></section>
<section><h2>左侧选定椅子放大：原图／叠加</h2><img src="left_detail.png"></section>
<section><h2>中部选定椅子及桌脚重叠放大</h2><img src="center_detail.png"><p>后方脚件交叠不清的小块灰色明确忽略，未补被遮挡部分。</p></section>
<section><details><summary>960输入预览（张量上下各补2像素）</summary><img src="input960_overlay.png"></details><a href="../../data/supervision_complement_v1/T01.json">可编辑JSON</a> · <a href="../../data/supervision_complement_v1/T01.png">单通道掩膜</a></section>
<p>助手与工具草稿，尚无真人批准；原58张无需重审。此页不判断距离、身体通过或模型性能。批准后仍需结合训练数据缺口确定有界实验，不自动开训。</p>''',encoding='utf-8')
    refs=re.findall(r'(?:href|src)="([^"]+)"',(out/'review.html').read_text(encoding='utf-8'));assert all((out/r).resolve().is_file()for r in refs)
    print({'drafts':1,'local_links':len(refs),'human_approved':0,'training_steps':0})


if __name__=='__main__':main()
