"""修正庭院全图语义草稿的明显提案错误；历史批准文件不改。"""

import copy
import json
import re
import cv2
import numpy as np
from PIL import Image,ImageDraw
from eyeview_structure_batch_v1 import ROOT,polygon,render,save,sha
from semantic13_smoke_v1 import pair


def main():
    data=ROOT/'data/annotation_coverage_revision_v2';out=ROOT/'results/annotation_coverage_revision_v2'
    p=data/'N06D01_review_v2.json'
    if p.exists():assert json.loads(p.read_text(encoding='utf-8'))['human_review']['status']=='pending'
    a=json.loads((data/'N06D01.json').read_text(encoding='utf-8'))
    source=Image.open(ROOT/a['image']).convert('RGB');rgb=np.asarray(source).astype(float)
    regions=copy.deepcopy(a['regions'])
    regions[0]=polygon('visible_building_background',5,[[0,0],[1279,0],[1279,719],[0,719]])
    replacement=[[1034,245],[1025,263],[1012,280],[1007,296],[1013,311],[1032,329],[1064,345],[1105,364],[1154,382],
                 [1205,399],[1254,416],[1279,424],[1279,489],[1225,474],[1172,458],[1129,443],[1083,426],[1053,409],
                 [1022,389],[994,369],[964,346],[939,328],[920,315],[904,300],[898,281],[900,266],[915,252]]
    for r in regions:
        if r['id']=='right_paving':r['points']=replacement
    regions.insert(6,polygon('rear_bare_ground_island',2,[[749,269],[770,263],[853,260],[924,264],[921,274],[894,282],[821,286],[765,288]]))
    # 背景墙上的绿叶提案仅作为手工限定区域内的轮廓辅助；不采纳误含建筑的整块SAM提案。
    r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
    envelope=Image.new('L',source.size,0)
    ImageDraw.Draw(envelope).polygon([(1192,43),(1218,39),(1241,48),(1247,68),(1274,78),(1279,107),(1268,139),(1254,160),(1223,172),(1194,160),(1169,140),(1157,109),(1168,86)],fill=1)
    selected=(np.asarray(envelope)!=0)&(g>r*1.035)&(g>b*.9)&(g>35)
    contours,hierarchy=cv2.findContours(selected.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        additions=[]
        for n,c in enumerate(contours):
            if hierarchy[0,n,3]!=-1 or len(c)<3 or cv2.contourArea(c)<2:continue
            obj=polygon(f'far_palm_leaf_{n}',12,c.reshape(-1,2).tolist());child=hierarchy[0,n,2]
            while child!=-1:
                if len(contours[child])>=3:obj['holes'].append(contours[child].reshape(-1,2).tolist())
                child=hierarchy[0,child,0]
            obj['origin']='assistant_envelope_color_assisted_leaf_draft';additions.append(obj)
        # 前景灌木覆盖后方棕榈；草稿仍由用户确认叶缘与孔洞。
        insertion=next(i for i,x in enumerate(regions)if x['id'].startswith('right_shrub'))
        regions[insertion:insertion]=additions
    a.update(regions=regions,mask=str((data/'N06D01_review_v2.png').relative_to(ROOT)),
        coverage_status='pending_full_coverage_human_review',
        ignore_reason_register=[{'kind':'boundary_uncertainty','region':'fine_foliage_edges','reason':'细小叶缘/建筑透见孔洞逐像素仍待真人确认，未用工具输出冒充真值'}],
        human_review={'status':'pending','source':None},training_allowed=False,is_human_ground_truth=False)
    save(p,a);mask=render(regions,source.size);Image.fromarray(mask).save(data/'N06D01_review_v2.png')
    colors={0:(235,190,55),2:(135,110,60),5:(45,160,210),8:(90,170,65),10:(165,65,220),11:(180,105,35),12:(20,105,50)}
    col=np.full((*mask.shape,3),145,np.uint8)
    for c,color in colors.items():col[mask==c]=color
    over=rgb.astype(np.uint8);valid=mask!=255;over[valid]=(over[valid]*.5+col[valid]*.5).astype(np.uint8)
    Image.fromarray(over).save(out/'N06D01_review_v2_overlay.png');Image.fromarray(col).save(out/'N06D01_review_v2_labels.png')
    for name,box in [('vegetation',(0,0,1280,350)),('ground',(0,250,1280,720)),('object',(625,235,800,445))]:
        detail=Image.new('RGB',((box[2]-box[0])*2,box[3]-box[1]));detail.paste(source.crop(box));detail.paste(Image.fromarray(over).crop(box),(box[2]-box[0],0));detail.save(out/f'N06D01_review_v2_{name}.png')
    item={'image':a['image'],'mask':a['mask']};_,target,tx=pair(item);Image.fromarray(target).save(out/'N06D01_review_v2_960_mask.png')
    Image.fromarray(cv2.resize(over,(960,540),interpolation=cv2.INTER_LINEAR)).save(out/'N06D01_review_v2_960_overlay.png')
    assert np.array_equal(mask,render(a['regions'],source.size))
    checklist=[{'object':'建筑/固定外墙','class_id':5},{'object':'草地与裸土','class_id':2},{'object':'弯道、横向铺装和远端通道','class_id':0},
        {'object':'树干、可辨树冠、远处棕榈可见叶片','class_id':12},{'object':'圆灌木和绿篱','class_id':8},
        {'object':'石块/石条实体','class_id':5},{'object':'椅子可见轮廓和细腿','class_id':10},{'object':'上下可见纸箱','class_id':11}]
    save(out/'N06D01_review_v2_coverage.json',{'items':checklist,'status':'pending_user_review','not_complete_ground_truth':True,
        'uncertain':'远景叶缘/孔洞与自然地面边界仍需核对','not_invented_classes':'未凭接缝创造路沿或虚构车道/路人'})
    (out/'review_N06D01_v2.html').write_text('<!doctype html><meta charset="utf-8"><title>庭院覆盖修订v2</title><style>body{font:17px/1.6 system-ui;max-width:1500px;margin:24px auto;background:#f2f5f8;color:#172033}section{padding:20px;background:white;margin:20px 0}img{max-width:100%}</style>'
      '<h1>N06D01覆盖修订v2：草地、树木、灌木、铺装和建筑补入</h1><p>新草稿，尚未批准；旧局部标签和评估保留历史。'
      '棕2自然地面、黄0硬铺装、深绿12树木（含树冠）、浅绿8灌木、蓝5建筑/石块、紫10椅子、赭11纸箱。颜色不是通行结论。</p>'
      '<section><img src="N06D01_review_v2_overlay.png"><img src="N06D01_review_v2_labels.png"></section>'
      '<section><h2>树木/灌木/建筑：原图／修订</h2><img src="N06D01_review_v2_vegetation.png"></section>'
      '<section><h2>地面与铺装边界：原图／修订</h2><img src="N06D01_review_v2_ground.png"></section>'
      '<section><h2>椅子纸箱</h2><img src="N06D01_review_v2_object.png"><details><summary>960输入预览</summary><img src="N06D01_review_v2_960_overlay.png"></details></section>'
      '<p>已拒绝把红色建筑一起选中的树冠工具提案。细叶边缘/孔洞与铺装边界需重点确认；没有把普通砖缝或装饰边标路沿。'
      '<a href="../../data/annotation_coverage_revision_v2/N06D01_review_v2.json">可编辑JSON</a> · <a href="../../data/annotation_coverage_revision_v2/N06D01_review_v2.png">单通道PNG</a></p>',encoding='utf-8')
    refs=re.findall(r'(?:href|src)="([^"]+)"',(out/'review_N06D01_v2.html').read_text(encoding='utf-8'));assert all((out/r).resolve().is_file()for r in refs)
    save(out/'N06D01_review_v2_validation.json',{'repaint_exact':True,'mode':'L','dtype':str(mask.dtype),'wh':list(source.size),
        'ids':np.unique(mask).tolist(),'transform':tx,'links_passed':len(refs),'human_approved':False,'new_quality_forwards':0,'training_steps':0})
    print({'pending_review':'N06D01_v2','links':len(refs),'training_steps':0})


if __name__=='__main__':main()
