"""保留历史标签，生成可辨语义覆盖修订工作稿；未完成区不冒充已完成ignore。"""

import copy
import json
import numpy as np
from PIL import Image
from eyeview_structure_batch_v1 import ROOT,polygon,render,save,sha
from semantic13_smoke_v1 import pair


def main():
    data=ROOT/'data/annotation_coverage_revision_v2';out=ROOT/'results/annotation_coverage_revision_v2'
    assert not data.exists() and not out.exists()
    data.mkdir();out.mkdir()
    cards=[];checks=[]
    for ident,old_path,tool_path in [('T01','data/supervision_complement_v1/T01.json','results/sam_T01_coverage_v2/annotation.json'),
                                     ('N06D01','data/development_annotation_20261106/N06D01.json','results/sam_N06D01_coverage_v2/annotation.json')]:
        old=json.loads((ROOT/old_path).read_text(encoding='utf-8'));image=Image.open(ROOT/old['image']).convert('RGB')
        tool=json.loads((ROOT/tool_path).read_text(encoding='utf-8'));proposals=copy.deepcopy(tool['regions'])
        if ident=='T01':
            regions=[polygon('room_surfaces',5,[[0,0],[1279,0],[1279,719],[0,719]]),
                     polygon('visible_floor',0,[[0,313],[395,307],[617,331],[891,378],[1279,459],[1279,719],[0,719]]),
                     polygon('far_furniture_unfinished',255,[[0,279],[410,276],[596,303],[652,353],[296,390],[0,370]])]
            # 桌体先绘制，后以可见椅子覆盖，避免椅子被合并的桌体提案吞掉。
            regions += [r for r in proposals if r['class_id']==5]
            regions += [r for r in proposals if r['class_id']==10]
            regions += [r for r in copy.deepcopy(old['regions']) if r['class_id']==10]
            regions += [polygon('table_foot_overlap_unclear',255,[[779,492],[801,492],[801,505],[779,505]])]
            unresolved=[{'kind':'unfinished','region':'far_furniture_unfinished','reason':'远端可辨椅子和桌体尚需逐个补齐，不据255宣布完成'},
                        {'kind':'uncertain','region':'table_foot_overlap_unclear','reason':'桌脚/椅脚交叠归属仍不清'}]
        else:
            regions=[polygon('building_visible',5,[[0,35],[473,48],[836,127],[1123,127],[1279,82],[1279,201],[1120,235],[885,242],[643,253],[0,281]]),
                     polygon('natural_ground',2,[[0,252],[1279,252],[1279,719],[0,719]]),
                     polygon('foreground_paving',0,[[436,719],[918,719],[870,552],[826,454],[776,373],[743,319],[695,309],[645,316],[595,346],[568,390],[551,446],[515,530],[479,620]]),
                     polygon('cross_paving',0,[[761,347],[960,347],[1011,350],[1043,365],[1072,385],[1095,405],[1145,439],[851,439],[798,426]]),
                     polygon('right_paving',0,[[1034,252],[1126,246],[1021,296],[1062,335],[1149,369],[1279,398],[1279,489],[1125,442],[1096,403],[1054,368],[1003,334],[989,305],[1001,277]]),
                     polygon('rear_paving',0,[[643,293],[714,267],[788,249],[878,238],[1001,235],[1019,246],[926,258],[860,274],[823,294],[798,308],[741,302],[700,297]])]
            # tree_right提案明显带入红色建筑，整项拒绝，不使用模型名声称语义正确。
            regions += [r for r in proposals if not r['id'].startswith('tree_right')]
            regions += [r for r in copy.deepcopy(old['regions']) if r['class_id'] in (10,11)]
            unresolved=[{'kind':'unfinished','region':'upper_right_vegetation','reason':'右上树冠提案带入建筑，未采用，待手工细修'},
                        {'kind':'unfinished','region':'paving_grass_boundary','reason':'道路/草地手工边界仍需细修，不将颜色接缝当路沿'},
                        {'kind':'uncertain','region':'fine_crown_holes','reason':'远处枝叶与建筑/天空孔洞归属需逐区检查'}]
        annotation={**old,'regions':regions,'mask':str((data/(ident+'.png')).relative_to(ROOT)),
            'human_review':{'status':'pending_coverage_revision','source':None},'is_human_ground_truth':False,
            'training_allowed':False,'coverage_status':'work_in_progress_not_ready_for_acceptance',
            'ignore_reason_register':unresolved,'revision_parent':{'annotation':old_path,'sha256':sha(ROOT/old_path),'original_mask_sha256':sha(ROOT/old['mask'])},
            'scope':'整图可辨语义覆盖修订工作稿；尚未完成区域与确实不确定分开登记，不可用于训练或新质量接受'}
        save(data/(ident+'.json'),annotation);mask=render(regions,image.size);Image.fromarray(mask).save(data/(ident+'.png'))
        colors={0:(235,190,55),2:(135,110,60),5:(45,160,210),8:(90,170,65),10:(165,65,220),11:(180,105,35),12:(20,105,50)}
        col=np.full((*mask.shape,3),145,np.uint8)
        for c,color in colors.items():col[mask==c]=color
        rgb=np.asarray(image).copy();valid=mask!=255;rgb[valid]=(rgb[valid]*.5+col[valid]*.5).astype(np.uint8)
        Image.fromarray(rgb).save(out/(ident+'_overlay.png'));Image.fromarray(col).save(out/(ident+'_labels.png'))
        item={'id':ident,'image':old['image'],'mask':annotation['mask']};_,target,tx=pair(item)
        Image.fromarray(target).save(out/(ident+'_960_mask.png'))
        assert np.array_equal(mask,render(regions,image.size))
        previous=np.asarray(Image.open(ROOT/old['mask']))
        checks.append({'id':ident,'repaint_exact':True,'old_valid_pixels':int((previous!=255).sum()),'draft_valid_pixels':int(valid.sum()),
            'coverage_is_not_correctness':True,'mode':'L','class_ids':np.unique(mask).tolist(),'transform':tx,
            'coverage_status':'unfinished_no_acceptance','parent_annotation_sha256':sha(ROOT/old_path)})
        cards.append(f'<section><h2>{ident}：扩充修订工作稿，尚不请求验收</h2><p>原标签和批准未覆盖。剩余问题：'+ '；'.join(x['reason']for x in unresolved)+f'</p><img src="{ident}_overlay.png"><img src="{ident}_labels.png"></section>')
    save(out/'technical_checks.json',{'items':checks,'training_steps':0,'new_candidate_forwards':0,'human_approved':0,
        'annotation_tool_calls':2,'next_review_batch':['T01','N06D01','N06D06','N06D07','N06D11','N06D02']})
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>标注覆盖修订工作稿</title><style>body{font:17px/1.6 system-ui;max-width:1400px;margin:24px auto;background:#f2f5f8;color:#172033}section{padding:20px;background:white;margin:20px 0}img{max-width:100%}</style>'
       '<h1>可辨区域应补标：覆盖修订进行中</h1><p>本页是修订进度，不是已完成标签或批准请求。紫椅子、赭纸箱、黄硬铺装、棕自然地面、绿其他植被、深绿树木、蓝静态实体。'
       '树木12包含确定树冠；不把所有树冠归8。不确定与尚未完成均可暂用255，但必须分别说明，尚未完成不能作为验收通过。</p>'+''.join(cards),encoding='utf-8')
    print({'revision_work_drafts':2,'ready_for_human_acceptance':False,'candidate_forwards':0,'training_steps':0})


if __name__=='__main__':main()
