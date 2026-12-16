"""两张台阶图可辨覆盖修订；沿用13类，人体局部单列，不运行质量模型。"""

import copy
import json
import re
import cv2
import numpy as np
from PIL import Image,ImageDraw
from eyeview_structure_batch_v1 import ROOT,polygon,render,save,sha
from semantic13_smoke_v1 import pair


def contour_regions(binary,ident,cls):
    contours,h=cv2.findContours(binary.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE);out=[]
    if h is None:return out
    for n,c in enumerate(contours):
        if h[0,n,3]!=-1 or len(c)<3 or cv2.contourArea(c)<2:continue
        r=polygon(f'{ident}_{n}',cls,c.reshape(-1,2).tolist());k=h[0,n,2]
        while k!=-1:
            if len(contours[k])>=3:r['holes'].append(contours[k].reshape(-1,2).tolist())
            k=h[0,k,0]
        r['origin']='assistant_checked_tool_contour_draft';out.append(r)
    return out


def main():
    data=ROOT/'data/annotation_coverage_revision_v2';out=ROOT/'results/annotation_coverage_revision_v2'
    for ident in ('N06D07','N06D11'):
        dst=data/(ident+'_review_v2.json')
        if dst.exists():assert json.loads(dst.read_text(encoding='utf-8'))['human_review']['status']=='pending'
        oldpath=ROOT/'data/development_annotation_20261106'/(ident+'.json');old=json.loads(oldpath.read_text(encoding='utf-8'))
        image=Image.open(ROOT/old['image']).convert('RGB');rgb=np.asarray(image)
        proposal=json.loads((ROOT/f'results/sam_{ident}_coverage_v2/annotation.json').read_text(encoding='utf-8'))
        if ident=='N06D11':
            regions=[polygon('stair_flight',3,[[0,0],[1279,0],[1279,719],[0,719]]),
                     polygon('visible_wall_and_skirting',5,[[0,0],[108,0],[0,383]])]
            regions+=copy.deepcopy(proposal['regions'])
            risk=[{'id':'flight_visible','risk_type':'stair_flight','expected_class_id':3,'points':[[0,0],[1279,0],[1279,719],[0,719]]}]
            coverage=[{'name':'可辨踏面/立面','class_id':3},{'name':'左侧墙/踢脚实体','class_id':5},
                      {'name':'自身穿着的鞋与可见腿','class_id':6,'evaluation_scope':'自身体局部；不证明完整路人/移动人能力'},
                      {'name':'画内包的可见部分','class_id':5}]
            limits=['人只标可见部分，包与人按遮挡分开；不补被遮挡台阶和画外身体','局部自身体不代表路人或移动行人性能']
        else:
            regions=[polygon('fixed_building_surfaces',5,[[0,0],[1279,0],[1279,719],[0,719]]),
                polygon('natural_ground',2,[[0,326],[1279,307],[1279,719],[0,719]]),
                polygon('foreground_hard_paving',0,[[0,451],[415,440],[835,420],[1279,405],[1279,719],[0,719]]),
                polygon('upper_platform',0,[[352,227],[756,225],[758,252],[912,252],[912,273],[362,282]]),
                polygon('visible_steps',3,[[360,282],[924,278],[920,324],[360,341]]),
                polygon('background_tree_context',12,[[354,94],[616,87],[616,225],[355,226]]),
                polygon('background_low_hedge',8,[[503,198],[621,193],[747,198],[748,224],[503,226]])]
            for obj in proposal['regions']:
                if obj['id'].startswith('stone_path'):continue
                if obj['class_id']==12:
                    # 去除树冠提案中的明确红砖透见区域；树皮与不清边缘不由此自动改类。
                    entity=render([obj],image.size)==12
                    redbrick=(rgb[:,:,0].astype(float)>rgb[:,:,1]*1.3)&(rgb[:,:,0]>110)&(rgb[:,:,0].astype(float)>rgb[:,:,2]*1.25)
                    regions+=contour_regions(entity&~redbrick,'right_tree_visible',12)
                else:regions.append(copy.deepcopy(obj))
            # 不能把踏石之间的草一块涂为铺装；仅限定区内灰色石面轮廓提案。
            low=rgb.min(2);high=rgb.max(2)
            stone=(low>85)&((high.astype(int)-low.astype(int))<38)
            clip=np.zeros(stone.shape,bool);clip[340:436,485:807]=True
            regions+=contour_regions(stone&clip,'visible_paver',0)
            regions+=[polygon('far_metal_gate_post',5,[[461,145],[465,145],[465,218],[461,218]]),
                      polygon('visible_background_column',5,[[619,26],[663,26],[663,230],[620,230]]),
                      polygon('far_small_contour_uncertain',255,[[389,196],[405,196],[405,224],[389,224]])]
            # 左上画内可确认的树叶仅在窄范围取轮廓，保留背后红砖/横梁。
            green=(rgb[:,:,1].astype(float)>rgb[:,:,0]*1.025)&(rgb[:,:,1].astype(float)>rgb[:,:,2]*1.06)
            corner=np.zeros(green.shape,bool);corner[:60,:142]=True
            regions+=contour_regions(green&corner,'upper_left_tree_leaf',12)
            risk=[{'id':'visible_entry_flight','risk_type':'stair_flight','expected_class_id':3,'points':[[354,277],[928,277],[928,345],[354,345]]}]
            coverage=[{'name':'建筑/固定墙柱','class_id':5},{'name':'上方平台与前景硬铺装/踏石','class_id':0},
                      {'name':'完整可辨梯段','class_id':3},{'name':'草地裸土与踏石间草','class_id':2},
                      {'name':'树干/确定树冠','class_id':12},{'name':'灌木绿篱','class_id':8},
                      {'name':'门内极小暗轮廓','class_id':255,'reason':'无法可靠确定人物/背景归属，不扩大为整幅背景忽略'}]
            limits=['踏石边缘与草地细节为辅助轮廓，需真人确认；没有把普通接缝标路沿','门内一小处暗轮廓确实不可辨，单独255']
        a={**old,'regions':regions,'risk_attributes':risk,'mask':str((data/(ident+'_review_v2.png')).relative_to(ROOT)),
           'human_review':{'status':'pending','source':None},'is_human_ground_truth':False,'training_allowed':False,
           'coverage_status':'pending_full_coverage_human_review','coverage_objects':coverage,'known_limits':limits,
           'revision_parent':{'annotation':str(oldpath.relative_to(ROOT)),'sha256':sha(oldpath),'mask_sha256':sha(ROOT/old['mask'])}}
        save(dst,a);mask=render(regions,image.size);Image.fromarray(mask).save(ROOT/a['mask'])
        colors={0:(235,190,55),2:(135,110,60),3:(240,100,35),5:(45,160,210),6:(240,60,160),8:(90,170,65),12:(20,105,50)}
        col=np.full((*mask.shape,3),145,np.uint8)
        for c,color in colors.items():col[mask==c]=color
        valid=mask!=255;over=rgb.copy();over[valid]=(over[valid]*.5+col[valid]*.5).astype(np.uint8)
        Image.fromarray(over).save(out/(ident+'_review_v2_overlay.png'));Image.fromarray(col).save(out/(ident+'_review_v2_labels.png'))
        _,target,tx=pair({'image':a['image'],'mask':a['mask']});Image.fromarray(target).save(out/(ident+'_review_v2_960_mask.png'))
        Image.fromarray(cv2.resize(over,(960,540),interpolation=cv2.INTER_LINEAR)).save(out/(ident+'_review_v2_960_overlay.png'))
        assert np.array_equal(mask,render(regions,image.size))
        save(out/(ident+'_review_v2_validation.json'),{'repaint_exact':True,'wh':list(image.size),'mode':'L','ids':np.unique(mask).tolist(),
             'ignore_pixels':int((mask==255).sum()),'transform':tx,'human_approved':False,'candidate_forwards':0,'training_steps':0})
        save(out/(ident+'_review_v2_coverage.json'),{'objects':coverage,'known_limits':limits,'human_review':'pending'})
        text=''.join('<li>'+r['name']+'：'+str(r['class_id'])+'</li>'for r in coverage)
        (out/('review_'+ident+'_v2.html')).write_text('<!doctype html><meta charset="utf-8"><title>台阶图覆盖修订</title>'
          '<style>body{font:17px/1.6 system-ui;max-width:1400px;margin:24px auto;background:#f2f5f8;color:#172033}section{background:white;padding:20px;margin:20px 0}img{max-width:100%}</style>'
          f'<h1>{ident}：整图可辨语义覆盖修订v2（待本人复核）</h1><p>新范围草稿，旧批准不扩展。橙3台阶、黄0铺装候选、棕2自然地面、蓝5静态实体、粉6人体、浅绿8其他植被、深绿12树木、灰255不可辨。无距离/通过结论。</p>'
          f'<ul>{text}</ul><section><h2>原图</h2><img src="../../{a["image"]}"><h2>修订叠加</h2><img src="{ident}_review_v2_overlay.png"><h2>类别图</h2><img src="{ident}_review_v2_labels.png"></section>'
          f'<section><details><summary>960完整视场</summary><img src="{ident}_review_v2_960_overlay.png"></details></section>'
          '<p>'+ '；'.join(limits)+f'</p><p><a href="../../{str(dst.relative_to(ROOT))}">可编辑JSON</a> · <a href="../../{a["mask"]}">单通道PNG</a></p>',encoding='utf-8')
        refs=re.findall(r'(?:href|src)="([^"]+)"',(out/('review_'+ident+'_v2.html')).read_text(encoding='utf-8'));assert all((out/r).resolve().is_file()for r in refs)
    print({'pending_review_images':2,'candidate_forwards':0,'training_steps':0})


if __name__=='__main__':main()
