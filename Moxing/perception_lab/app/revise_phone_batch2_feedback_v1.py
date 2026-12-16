"""仅修订用户指出的B05/B06，保留旧版、孔洞与待审状态。"""

import copy
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw

from annotation_pilot_v1 import rasterize, region_mask
from build_phone_annotation_batch2_20261104 import region
from semantic13_expansion_v1 import panel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/phone_annotation_batch2_20261104"
OUT = ROOT / "results/phone_annotation_batch2_20261104"
REV = "r2-user-feedback-20261104"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def chair_regions(rgb, annotation):
    """只以可确认椅面和靠背作为强种子，复杂孔洞保持忽略。"""
    rough = np.zeros(rgb.shape[:2], np.uint8)
    polygons = [
        [(1040,1079),(1055,1000),(1230,911),(1272,858),(1360,786),(1412,774),(1418,820),(1445,817),(1468,788),(1525,748),(1618,694),(1645,692),(1648,710),(1620,748),(1585,775),(1595,830),(1600,875),(1580,900),(1595,950),(1650,1079)],
        [(1090,936),(1105,930),(1205,951),(1254,968),(1249,984),(1222,982),(1160,960),(1092,947)],
        [(1440,740),(1448,734),(1535,750),(1545,758),(1538,768),(1500,765),(1450,749)],
        [(1228,837),(1236,829),(1325,840),(1347,850),(1338,861),(1312,857),(1251,846)],
        [(1580,950),(1594,944),(1649,1079),(1631,1079)],
        [(1430,952),(1444,946),(1489,1079),(1474,1079)],
    ]
    for polygon in polygons:
        cv2.fillPoly(rough, [np.asarray(polygon,np.int32)], 1)
    expanded = cv2.dilate(rough, np.ones((31,31),np.uint8))
    gc = np.where(expanded,cv2.GC_PR_BGD,cv2.GC_BGD).astype(np.uint8)
    gc[rough != 0] = cv2.GC_PR_FGD
    old_mask = rasterize(annotation, (rgb.shape[1],rgb.shape[0]))
    gc[old_mask == 10] = cv2.GC_FGD
    seeds = [(1140,1040,1210,1068),(1320,930,1340,975),(1550,815,1565,855),(1500,930,1520,942)]
    for x0,y0,x1,y1 in seeds:
        gc[y0:y1,x0:x1] = cv2.GC_FGD
    gc[old_mask == 5] = cv2.GC_BGD
    background_seeds=[(1080,870,1180,910),(1275,865,1285,880),(1340,710,1410,735),
                      (1510,1010,1580,1055),(1660,980,1680,1040)]
    for x0,y0,x1,y1 in background_seeds:
        gc[y0:y1,x0:x1] = cv2.GC_BGD
    cv2.setRNGSeed(20261104)
    cv2.grabCut(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),gc,None,np.zeros((1,65),np.float64),
                np.zeros((1,65),np.float64),8,cv2.GC_INIT_WITH_MASK)
    foreground = np.isin(gc,[cv2.GC_FGD,cv2.GC_PR_FGD]).astype(np.uint8)
    # 本图浅暖色地板与灰黑椅子不同；可疑暖亮像素只排除，不据颜色认成地面真值。
    warm_suspect=(rgb[:,:,0].astype(np.int16)-rgb[:,:,2].astype(np.int16)>10)&(rgb.mean(2)>100)
    foreground[warm_suspect]=0
    wh=(rgb.shape[1],rgb.shape[0]);rows=[]
    outer,_=cv2.findContours(expanded,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for i,c in enumerate(outer):
        p=cv2.approxPolyDP(c,1,True).reshape(-1,2).tolist()
        if len(p)>=3:
            rows.append(region(f'near_chair_uncertain_{i}',255,p,wh,'椅子辅助候选外带未确认部分排除；内部由后写可见椅子覆盖'))
    contours,hierarchy=cv2.findContours(foreground,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    assert hierarchy is not None
    for i,c in enumerate(contours):
        if hierarchy[0,i,3]!=-1 or cv2.contourArea(c)<20:
            continue
        p=cv2.approxPolyDP(c,.8,True).reshape(-1,2).tolist()
        if len(p)<3:
            continue
        rows.append(region(f'near_chair_visible_{i}',10,p,wh,'前景交叠椅子的实际可见部件，不补遮挡；工具辅助仍待真人复核'))
        child=hierarchy[0,i,2]
        while child!=-1:
            p=cv2.approxPolyDP(contours[child],.7,True).reshape(-1,2).tolist()
            if len(p)>=3 and cv2.contourArea(contours[child])>=3:
                rows.append(region(f'near_chair_hole_{child}',255,p,wh,'椅间空隙保留忽略，不被外轮廓吞成实体'))
            child=hierarchy[0,child,0]
    return rows,{"method":"manual_foreground_seeds_OpenCV_GrabCut","seed":20261104,
                 "iterations":8,"rough_polygons":polygons,"sure_fg_rectangles":seeds,
                 "sure_background_rectangles":background_seeds,
                 "image_specific_uncertainty_filter":{"R_minus_B_gt":10,"RGB_mean_gt":100,"action":"exclude_only_not_assign_ground","not_runtime_perception_rule":True},
                 "old_confirmed_chair_patches_used_as_seed":True,"is_human_ground_truth":False}


def rail_regions(wh):
    lines = [
        ("handrail_top",[(0,814),(40,811),(53,794),(671,3),(703,0),(90,811),(76,832),(46,850),(0,856)]),
        ("near_post",[(75,813),(101,822),(112,1079),(78,1079)]),
        ("diagonal_bar_1",[(105,1079),(119,1079),(760,45),(752,45)]),
        ("diagonal_bar_2",[(186,1079),(201,1079),(731,151),(720,149)]),
        ("diagonal_bar_3",[(255,1079),(268,1079),(727,242),(717,240)]),
        ("middle_post",[(455,315),(479,320),(483,734),(474,746),(460,743)]),
        ("far_post",[(610,75),(626,75),(633,434),(619,437)]),
        ("top_post",[(710,0),(722,0),(724,232),(712,233)]),
        ("near_cross_support",[(107,903),(281,951),(298,969),(282,978),(109,928)]),
        ("middle_mount",[(358,834),(403,842),(407,852),(371,850),(358,846)]),
    ]
    return [region('rail_'+name,5,p,wh,'按原图可见金属杆件描边；孔洞保留原背景，不按外接框填满') for name,p in lines]


def refresh(sid,a,item,lut):
    work=Image.open(ROOT/item['working_image']).convert('RGB');rgb=np.asarray(work);w,h=work.size
    mask=rasterize(a,work.size)
    path=DATA/'annotations'/f'{sid}.json';save(path,a)
    Image.fromarray(mask).save(DATA/'masks'/f'{sid}.png')
    shapes=[{'label':str(r['class_id']),'points':[[round(x/1000*(w-1)),round(y/1000*(h-1))] for x,y in r['points']],
             'description':r['id'],'shape_type':'polygon','group_id':None,'flags':{'human_review_pending':True}} for r in a['regions']]
    save(DATA/'labelme_exports'/f'{sid}.json',{'version':'5.5.0','imagePath':f'../working_images/{sid}.png','imageData':None,
         'imageWidth':w,'imageHeight':h,'flags':{'human_review_pending':True},'shapes':shapes})
    recovered=Image.new('L',work.size,255);draw=ImageDraw.Draw(recovered)
    for shape in shapes:
        draw.polygon([tuple(p) for p in shape['points']],fill=int(shape['label']))
    assert np.array_equal(np.asarray(recovered),mask)
    assert np.array_equal(np.asarray(Image.open(DATA/'masks'/f'{sid}.png')),mask)
    alpha=np.where(mask==255,.08,.45)[...,None]
    overlay=Image.fromarray((rgb*(1-alpha)+lut[mask]*alpha).astype(np.uint8));overlay.save(OUT/f'{sid}_overlay.jpg',quality=94)
    panel([work,overlay,Image.fromarray(lut[mask])],[sid+'原图','用户反馈后修订草稿','灰色未参与监督'],OUT/f'{sid}_review.jpg',270)
    if sid=='N04B05':
        crop=(950,650,1720,1080)
    else:
        crop=(0,0,850,1080)
    panel([work.crop(crop),overlay.crop(crop)],[sid+'圈出区域原图','修订后待复核'],OUT/f'{sid}_detail.jpg',280 if sid=='N04B05' else 600)
    small=cv2.resize(mask,(960,540),interpolation=cv2.INTER_NEAREST);smrgb=cv2.resize(rgb,(960,540),interpolation=cv2.INTER_LINEAR)
    panel([Image.fromarray(smrgb),Image.fromarray((smrgb*.55+lut[small]*.45).astype(np.uint8))],
          ['960×540有效输入','网络补边544×960'],OUT/f'{sid}_input960.jpg',270)
    item.update(annotation_sha256=sha(path),mask_sha256=sha(DATA/'masks'/f'{sid}.png'),
                status='assistant_revision_pending_human_review',human_review='pending',annotation_revision=REV)
    return mask,{'id':sid,'working_wh':[w,h],'input_valid_wh':[960,540],'input_tensor_hw':[544,960],
                 'mask_uint8':mask.dtype==np.uint8,'labelme_raster_exact':True,
                 'class_pixels':{str(i):int((mask==i).sum()) for i in range(13)},
                 'input_class_pixels':{str(i):int((small==i).sum()) for i in range(13)},
                 'valid_fraction':float((mask!=255).mean()),
                 'vanished_classes':[i for i in range(13) if np.any(mask==i) and not np.any(small==i)],
                 'human_review':'pending','annotation_revision':REV}


def main():
    manifest=read(DATA/'manifest.json')
    if any(x.get('annotation_revision')==REV for x in manifest['items']):
        raise FileExistsError('本次修订已存在，不自动覆盖')
    archive=OUT/'feedback_revision_20261104';archive.mkdir(exist_ok=False)
    images=[Path(r'C:/Users/Amy/AppData/Local/Temp/codex-clipboard-ac406820-b115-42fd-aa5f-13e9aa4a1a5a.png'),
            Path(r'C:/Users/Amy/AppData/Local/Temp/codex-clipboard-106e22e4-384b-47be-950a-356cca81a9b8.png')]
    for i,p in enumerate(images,1):
        target=archive/f'user_marked_{i}.png';shutil.copy2(p,target);assert sha(target)==sha(p)
    save(archive/'user_feedback.json',{'date':'2026-11-04','reply':'有位置需要修改','statement':'这些部分你看是否有问题',
         'scope':['B06左侧栏杆','B05前景椅子','B05右侧黄色地面标签'],
         'status':'changes_requested_not_approval','all6_human_review':'pending','source':'本聊天回复与两张红框截图'})
    unchanged={x['id']:(x['annotation_sha256'],x['mask_sha256']) for x in manifest['items'] if x['id'] not in ['N04B05','N04B06']}
    schema=read(DATA/'label_schema.json');lut=np.full((256,3),145,np.uint8)
    for r in schema['classes']:
        lut[r['id']]=r['rgb']
    technical=read(OUT/'technical_checks.json');revision_rows=[]
    for sid in ['N04B05','N04B06']:
        item=next(x for x in manifest['items'] if x['id']==sid);path=ROOT/item['annotation'];a=read(path)
        assert a['human_review']['status']=='pending' and sha(path)==item['annotation_sha256']
        before=copy.deepcopy(a);old_mask=np.asarray(Image.open(ROOT/item['mask'])).copy()
        shutil.copy2(path,archive/f'{sid}_before.json');shutil.copy2(ROOT/item['mask'],archive/f'{sid}_before_mask.png')
        shutil.copy2(OUT/f'{sid}_overlay.jpg',archive/f'{sid}_before_overlay.jpg')
        work=Image.open(ROOT/item['working_image']).convert('RGB');w,h=work.size
        if sid=='N04B05':
            floor=next(x for x in a['regions'] if x['id']=='floor_gap')
            a['regions'].remove(floor)
            floor=region('floor_context_expanded',0,[(1200,750),(1650,850),(1870,870),(1870,1060),(1150,1060)],work.size,
                         '扩展可确认的前景椅子邻接地面；椅子/孔洞/候选边界后写覆盖，不只标孤立黄色小块')
            a['regions'].append(floor)
            extra,assist=chair_regions(np.asarray(work),before)
            a['regions']+=extra;a['boundary_assistance_feedback_revision']=assist
            target_ids=[r['id'] for r in extra if r['class_id']==10]
            a['risk_regions'].append({'id':'foreground_chairs_visible','risk_type':'static_obstacle','shape_type':'polygon',
                'points':[[1000/(w-1)*1000,680/(h-1)*1000],[1700/(w-1)*1000,680/(h-1)*1000],[1700/(w-1)*1000,1000],[1000/(w-1)*1000,1000]],
                'region_ids':target_ids,'expected_class_ids':[10],'review_status':'pending','metric_status':'not_scored_pending_human',
                'note':'交叠前景椅子可见部件联合，不当成单实例，也不补遮挡','height_or_distance_validated':False})
        else:
            additions=rail_regions(work.size);a['regions']+=additions
            a['risk_regions'].append({'id':'left_rail_visible_parts','risk_type':'railing','shape_type':'polygon',
                'points':[[0,0],[800/(w-1)*1000,0],[800/(w-1)*1000,1000],[0,1000]],
                'region_ids':[r['id'] for r in additions],'expected_class_ids':[5],'review_status':'pending',
                'metric_status':'not_scored_pending_human','note':'只计关联可见杆件，开口不计实体像素','height_or_distance_validated':False})
        a.update(annotation_revision=REV,revision_origin='user_feedback_revision',
                 status='assistant_revision_pending_human_review',human_review={'status':'pending','reviewer':None},
                 is_human_ground_truth=False,training_allowed=False)
        a['user_feedback']={'statement':'这些部分你看是否有问题','decision':'needs_revision','addressed_in':REV,'requires_rereview':True}
        a['review_questions']=['请复核新增的前景椅子/周围地面或左侧栏杆；空隙和灰色未标区域不能当作实体或通行结论']
        a['known_limits']=[x for x in a.get('known_limits',[]) if 'N04B05' not in x]
        a['known_limits']+=['B05补交叠前景椅子可见部分，未标中远景仍忽略','B06补栏杆，台阶核心之外未精修部分仍忽略','反馈修订未获人工批准，不进入训练']
        mask,row=refresh(sid,a,item,lut)
        technical['rows']=[row if x['id']==sid else x for x in technical['rows']]
        panel([work,Image.open(archive/f'{sid}_before_overlay.jpg'),Image.open(OUT/f'{sid}_overlay.jpg')],
              [sid+'原图','修订前：监督不足','修订后：仍待复核'],OUT/f'{sid}_before_after.jpg',270)
        revision_rows.append({'id':sid,'before_annotation_sha256':sha(archive/f'{sid}_before.json'),
                              'after_annotation_sha256':item['annotation_sha256'],
                              'before_valid_pixels':int((old_mask!=255).sum()),'after_valid_pixels':int((mask!=255).sum()),
                              'changed_pixels':int((old_mask!=mask).sum()),'human_review':'pending'})
    for item in manifest['items']:
        if item['id'] in unchanged:
            assert (sha(ROOT/item['annotation']),sha(ROOT/item['mask']))==unchanged[item['id']]
    save(DATA/'manifest.json',manifest);save(OUT/'technical_checks.json',technical)
    save(archive/'revision_checks.json',{'passed':True,'rows':revision_rows,'other4_unchanged':True,
         'approval_inferred':False,'human_review_pending':6,'new_training_steps':0,'semantic_model_forwards':0,
         'script_sha256':sha(Path(__file__))})
    page=OUT/'review.html';text=page.read_text(encoding='utf-8')
    notice="<p class='note'>用户已反馈B05/B06有位置需要修改；现已补前景椅子、相邻地面和左侧栏杆，仍待复核。其余四张未改，未将本次反馈记为任何图片通过。<a href='review_B05_B06_r2.html'>查看两张修订前后与放大图</a></p>"
    text=text.replace('<h1>',notice+'<h1>',1)
    page.write_text(text,encoding='utf-8')
    cards=''.join(f"<section><h2>{sid}：修订后待复核</h2><img src='{sid}_before_after.jpg'><img src='{sid}_detail.jpg'><details><summary>960输入</summary><img src='{sid}_input960.jpg'></details></section>" for sid in ['N04B05','N04B06'])
    (OUT/'review_B05_B06_r2.html').write_text("<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>B05/B06用户反馈修订</title><style>body{max-width:1450px;margin:24px auto;padding:0 18px;font:17px/1.7 system-ui;background:#f3f6f9}section{background:white;padding:18px;margin:20px 0}img{max-width:100%}</style><h1>B05/B06：修订前后</h1><p>蓝色为其他静态实体，紫色椅子，黄色地面候选，橙色台阶。灰色不参与监督。栏杆仅标杆件不填孔洞，椅子只画实际可见部件，不补遮挡；仍是助手修订草稿。旧32张不重审，本批6张仍待明确确认。</p>"+cards+"<p><a href='review.html'>返回本批6张</a> · <a href='feedback_revision_20261104/revision_checks.json'>修订检查</a></p></html>",encoding='utf-8')
    print(json.dumps({'revised':['N04B05','N04B06'],'other4_unchanged':True,'human_review':'pending','rows':revision_rows},ensure_ascii=False))


if __name__=='__main__':
    main()
