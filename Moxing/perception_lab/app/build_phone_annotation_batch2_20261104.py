"""补六种观察条件的监督草稿；手工区域和边界辅助都须真人复核。"""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from annotation_pilot_v1 import rasterize, region_mask
from semantic13_expansion_v1 import panel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/phone_annotation_batch2_20261104"
OUT = ROOT / "results/phone_annotation_batch2_20261104"


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def specifications():
    return {
        "N04B01": [
            ("walk_floor",0,[(440,1079),(1260,1079),(1060,800),(930,605),(869,514),(832,511),(796,560),(720,672),(612,842)],"目标相邻地面，前景纸箱随后覆盖"),
            ("pillar_nonbox",5,[(25,50),(340,50),(340,1040),(25,1040)],"明确柱体负例，不作纸箱"),
            ("paper_upper",11,[(604,715),(650,708),(673,716),(672,795),(612,802),(605,792)],"较远的上方纸箱可见箱体"),
            ("paper_lower",11,[(600,798),(612,804),(672,795),(670,870),(601,869)],"同布置下方纸箱；不算新实例"),
            ("leaning_unknown",255,[(527,718),(548,710),(589,863),(563,870)],"窄条材质未确认，排除"),
        ],
        "N04B02": [
            ("walk_floor",0,[(270,1079),(1840,1079),(1390,400),(1220,80),(610,80),(500,240),(420,400)],"椅脚与纸箱周围地面，前景/孔洞规则另处理"),
            ("paper_upper",11,[(161,417),(394,343),(448,381),(494,640),(287,734),(221,702)],"近视角纸箱，保留外轮廓和可见顶面"),
            ("paper_lower",11,[(217,701),(289,734),(494,642),(505,855),(475,898),(266,878)],"下方纸箱，遮挡部分不补"),
            ("leaning_unknown",255,[(0,524),(73,591),(254,835),(188,873)],"不确定窄长物，保留忽略"),
        ],
        "N04B03": [
            ("walk_floor",0,[(420,1079),(1400,1079),(980,600),(875,411),(830,411),(730,555),(600,760)],"近人相邻地面；人物随后覆盖"),
            ("pillar_nonperson",5,[(520,100),(620,100),(620,730),(520,730)],"明确柱体负例，未与人体合并"),
        ],
        "N04B04": [
            ("walk_floor",0,[(475,1079),(1340,1079),(1010,650),(889,488),(826,477),(752,566),(640,745)],"全身周围可辨地面，阴影不作为人体"),
            ("pillar_nonperson",5,[(540,80),(605,80),(605,810),(540,810)],"明确柱体局部"),
        ],
        "N04B05": [
            ("table_nonbox",5,[(50,780),(400,739),(790,738),(1060,775),(1100,810),(960,858),(640,916),(310,961),(50,989)],"白色桌面内部作为非纸箱实体负例；并非完整桌子轮廓"),
            ("floor_gap",0,[(1740,925),(1830,925),(1830,1060),(1740,1060)],"右下可确认地面局部；复杂桌椅交叠边缘保守留空"),
            ("chair_back_patch",10,[(1543,783),(1572,767),(1575,794),(1585,831),(1586,857),(1575,875),(1552,882),(1534,875),(1524,853),(1513,826)],"右近景椅背可确认内部；其余交叠部件未精标"),
            ("chair_seat_patch",10,[(1475,913),(1516,905),(1556,920),(1571,937),(1550,955),(1500,964),(1469,953),(1450,935)],"右侧椅面可确认内部，不当作完整轮廓"),
        ],
        "N04B06": [
            ("stairs_visible_core",3,[(380,1079),(465,830),(550,605),(650,360),(730,250),(1385,250),(1660,1079)],"正向台阶可见核心，覆盖踏面/立面；左侧栏杆邻近边界未精修"),
            ("right_wall_nonstair",5,[(1750,180),(1890,180),(1890,900),(1750,900)],"明确右墙负例"),
        ],
    }


def refinement_specs():
    chair=[
        [(488,208),(504,211),(529,246),(571,286),(604,299),(655,333),(692,366),(735,407),(754,461),(747,498),(726,529),(694,558),(655,557),(616,543),(580,519),(557,483),(557,449),(565,416),(548,375),(523,331),(504,282)],
        [(607,553),(650,540),(694,536),(736,501),(762,433),(840,405),(888,401),(942,421),(985,458),(1024,491),(1070,527),(1084,547),(1074,565),(1034,585),(985,608),(931,629),(883,672),(824,698),(773,701),(714,681),(676,656),(638,615)],
        [(603,545),(620,570),(548,774),(524,787)],
        [(918,469),(939,475),(755,1046),(728,1070),(716,1062)],
        [(964,604),(989,598),(1124,835),(1106,850)],
        [(872,695),(897,696),(918,762),(898,769)],
        [(640,272),(660,257),(771,242),(790,246),(793,257),(778,265),(674,293),(652,292)],
        [(881,476),(894,462),(1017,422),(1047,426),(1057,438),(1046,448),(917,490),(896,490)],
    ]
    near=[[(1130,270),(1169,263),(1210,274),(1240,301),(1258,335),(1250,367),(1230,402),(1216,423),(1212,455),(1246,475),(1300,500),(1330,540),(1346,600),(1353,653),(1365,710),(1343,737),(1325,744),(1323,774),(1312,815),(1300,848),(1304,900),(1305,962),(1300,986),(1307,1079),(1001,1079),(1003,1038),(981,1079),(966,1079),(966,1048),(975,997),(979,979),(982,939),(982,895),(983,855),(985,799),(989,778),(979,773),(960,765),(954,749),(958,729),(963,707),(974,669),(987,627),(999,585),(1018,547),(1038,517),(1080,491),(1110,474),(1128,465),(1127,434),(1111,417),(1103,395),(1098,369),(1095,341),(1098,306)]]
    far=[[(844,402),(859,397),(875,405),(884,418),(882,439),(872,450),(874,463),(895,470),(910,496),(924,532),(925,550),(913,560),(913,588),(908,615),(904,637),(900,647),(899,693),(889,737),(876,774),(866,797),(873,809),(871,822),(854,827),(839,822),(831,809),(823,794),(813,775),(811,750),(813,720),(814,680),(814,648),(804,644),(798,627),(797,613),(800,598),(802,567),(801,558),(790,549),(794,529),(800,504),(812,480),(834,466),(836,451),(829,436),(830,419)]]
    return {
        "N04B02":(10,chair,[(600,390,650,450),(780,510,830,550)],"chair"),
        "N04B03":(6,near,[(1150,320,1190,380),(1100,600,1200,800),(1100,1020,1200,1070)],"near_person"),
        "N04B04":(6,far,[(842,420,864,438),(832,490,875,585),(835,650,855,750),(850,445,858,458),(801,590,806,610)],"far_person"),
    }


def region(rid, cid, coords, wh, note):
    w,h=wh
    return {"id":rid,"class_id":cid,"shape_type":"polygon",
            "points":[[float(x)/(w-1)*1000,float(y)/(h-1)*1000] for x,y in coords],
            "note":note,"review_status":"pending",
            **({"ignore_reason":"untraced_or_uncertain_boundary"} if cid==255 else {})}


def assisted_regions(sid, rgb, underlay):
    if sid not in refinement_specs():
        return [],None
    cid,polygons,seeds,prefix=refinement_specs()[sid]
    rough=np.zeros(rgb.shape[:2],np.uint8)
    for points in polygons:
        cv2.fillPoly(rough,[np.asarray(points,np.int32)],1)
    expanded=cv2.dilate(rough,np.ones((31,31),np.uint8))
    gc=np.where(expanded,cv2.GC_PR_BGD,cv2.GC_BGD).astype(np.uint8)
    gc[rough!=0]=cv2.GC_PR_FGD
    for x0,y0,x1,y1 in seeds:
        gc[y0:y1,x0:x1]=cv2.GC_FGD
    # 确认纸箱不能被椅子辅助轮廓吞并；可靠背景仅从目标外部提供。
    gc[underlay==11]=cv2.GC_BGD
    if sid=='N04B03':
        # 目视确认的领口外候选区域不强认人体，最终仍由忽略带排除。
        gc[430:477,1070:1113]=cv2.GC_BGD
    cv2.setRNGSeed(20261104)
    cv2.grabCut(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),gc,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),5,cv2.GC_INIT_WITH_MASK)
    binary=np.isin(gc,[cv2.GC_FGD,cv2.GC_PR_FGD]).astype(np.uint8)
    contours,hierarchy=cv2.findContours(binary,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    rows=[]
    if hierarchy is None:
        raise RuntimeError("边界辅助未得到前景")
    # 先排除候选边界带，再写入确认的前景。辅助未收进来的手指等不能落成地面。
    outside,_=cv2.findContours(expanded,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for j,c in enumerate(outside):
        poly=cv2.approxPolyDP(c,1.0,True).reshape(-1,2).tolist()
        if len(poly)>=3:
            rows.append(region(f'{prefix}_uncertain_band_{j}',255,poly,(rgb.shape[1],rgb.shape[0]),'候选边界带未确认部分排除；后写前景覆盖内部，不把未收进的手指/椅脚当成地面'))
    # 普通多边形＋忽略孔洞，可在Labelme顺序回读；不假填孔洞为实体。
    for i,c in enumerate(contours):
        if hierarchy[0,i,3]!=-1 or cv2.contourArea(c)<12:
            continue
        poly=cv2.approxPolyDP(c,1.0,True).reshape(-1,2).tolist()
        if len(poly)<3:
            continue
        rows.append(region(f'{prefix}_{i}',cid,poly,(rgb.shape[1],rgb.shape[0]),'手工种子＋OpenCV边界辅助，逐物体复核前仍是草稿'))
        child=hierarchy[0,i,2]
        while child!=-1:
            hp=cv2.approxPolyDP(contours[child],.8,True).reshape(-1,2).tolist()
            if len(hp)>=3 and cv2.contourArea(contours[child])>=3:
                rows.append(region(f'{prefix}_hole_{child}',255,hp,(rgb.shape[1],rgb.shape[0]),'可见孔洞/边界暂排除，未当成物体或擅认地面'))
            child=hierarchy[0,child,0]
    return rows,{"method":"OpenCV GrabCut","iterations":5,"seed":20261104,
                 "sure_foreground_rectangles":seeds,"rough_polygons":polygons,
                 "probable_band_kernel":31,"manual_exclusion_rectangles":[[1070,430,1113,477]] if sid=='N04B03' else [],
                 "unconfirmed_band_ignored":True,"contour_epsilon_px":1.0,"is_ground_truth":False}


def main():
    manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    if (DATA/'annotations').exists():
        revisions=DATA/'annotations/revisions';revisions.mkdir(exist_ok=True)
        for item in manifest['items']:
            p=ROOT/item['annotation'];old=json.loads(p.read_text(encoding='utf-8'))
            if old.get('revision_origin')=='user_feedback_revision':
                raise FileExistsError('已有用户反馈专用修订，初稿生成器不能覆盖；请使用对应修订脚本另存版本')
            if old['human_review']['status']!='pending':
                raise FileExistsError('不能覆盖人工批准，只可修订待审草稿')
            assert sha(p)==item['annotation_sha256']
            (revisions/f"{item['id']}_{sha(p)[:12]}.json").write_bytes(p.read_bytes())
    for name in ['annotations','masks','labelme_exports']:
        (DATA/name).mkdir(exist_ok=True)
    schema=json.loads((ROOT/'data/semantic13_expansion_v1/label_schema_draft.json').read_text(encoding='utf-8'))
    schema.update(status='assistant_draft_pending_human_review',human_ground_truth=False,training_allowed=False,reviewed_sample_ids=[],review_scope='新6张的局部监督，未继承旧32张批准')
    save(DATA/'label_schema.json',schema)
    lut=np.full((256,3),145,np.uint8)
    for x in schema['classes']:
        lut[x['id']]=x['rgb']
    checks=[]
    cv2.setNumThreads(2)
    for item in manifest['items']:
        sid=item['id'];work=Image.open(ROOT/item['working_image']).convert('RGB');rgb=np.asarray(work);w,h=work.size
        assert sha(ROOT/item['working_image'])==item['working_sha256']
        regs=[region(rid,cid,pts,work.size,note) for rid,cid,pts,note in specifications()[sid]]
        extra,assist=assisted_regions(sid,rgb,rasterize({'regions':regs},work.size));regs+=extra
        risks=[]
        for cid,kind in [(11,'static_obstacle'),(10,'static_obstacle'),(6,'person_occlusion'),(3,'stair_flight')]:
            chosen=[x for x in regs if x['class_id']==cid]
            if chosen:
                pts=[p for x in chosen for p in x['points']];xs=[p[0] for p in pts];ys=[p[1] for p in pts]
                risks.append({'id':f'class{cid}_visible','risk_type':kind,'shape_type':'polygon','points':[[min(xs),min(ys)],[max(xs),min(ys)],[max(xs),max(ys)],[min(xs),max(ys)]],
                              'region_ids':[x['id'] for x in chosen],'expected_class_ids':[cid],'review_status':'pending','metric_status':'not_scored_pending_human','height_or_distance_validated':False})
        if sid=='N04B02':
            risks.append({'id':'chair_lower_legs','risk_type':'thin_support','shape_type':'polygon',
                          'points':[[515/(w-1)*1000,740/(h-1)*1000],[1140/(w-1)*1000,740/(h-1)*1000],[1140/(w-1)*1000,1000],[515/(w-1)*1000,1000]],
                          'region_ids':[x['id'] for x in regs if x['class_id']==10],'expected_class_ids':[10],
                          'review_status':'pending','metric_status':'not_scored_pending_human','height_or_distance_validated':False})
        ann={'sample_id':sid,'schema_version':'pilot-v0.3-draft1','status':'assistant_draft_pending_human_review',
             'annotation_origin':'助手查看原图后手工多边形；部分椅子/人体用明确种子的OpenCV GrabCut辅助边界，均待真人复核',
             'coordinate_system':'normalized_xy_0_1000_on_oriented_working_image','drafting_preview_wh':[w,h],
             'regions':regs,'risk_regions':risks,'human_review':{'status':'pending','reviewer':None},'is_human_ground_truth':False,'training_allowed':False,
             'source':item,'boundary_assistance':assist,'ground_truth_scope':'仅已勾画的可见区域；灰色255不参与损失/评分，不代表不可走或空旷',
             'known_limits':['同批、同纸箱/同人，不是多实例泛化','N04B03为近距裁切人体，不补画外腿脚','辅助候选边界带未确定部分忽略，不能称完整边界精标','N04B05桌面/椅背局部，N04B06台阶核心；未精修部分忽略','本批未新增真实路沿类4，不以接缝或普通颜色边界冒充'],
             'review_questions':['纸箱轮廓、邻接地面以及椅子/人物辅助边界是否正确？','请核孔洞和未标区域的忽略，人体裁切部分不补；旧32张不重审']}
        mask=rasterize(ann,work.size);assert set(np.unique(mask))<=set(range(13))|{255}
        save(DATA/'annotations'/f'{sid}.json',ann);Image.fromarray(mask).save(DATA/'masks'/f'{sid}.png')
        shapes=[{'label':str(x['class_id']),'points':[[round(a/1000*(w-1)),round(b/1000*(h-1))] for a,b in x['points']],
                 'description':x['id'],'shape_type':'polygon','group_id':None,'flags':{'human_review_pending':True}} for x in regs]
        lm={'version':'5.5.0','imagePath':f'../working_images/{sid}.png','imageData':None,'imageWidth':w,'imageHeight':h,'flags':{'human_review_pending':True},'shapes':shapes}
        save(DATA/'labelme_exports'/f'{sid}.json',lm)
        recovered=Image.new('L',work.size,255);d=ImageDraw.Draw(recovered)
        for x in shapes:d.polygon([tuple(p) for p in x['points']],fill=int(x['label']))
        assert np.array_equal(mask,np.asarray(recovered)) and np.array_equal(mask,np.asarray(Image.open(DATA/'masks'/f'{sid}.png')))
        alpha=np.where(mask==255,.08,.45)[...,None];overlay=Image.fromarray((rgb*(1-alpha)+lut[mask]*alpha).astype(np.uint8));overlay.save(OUT/f'{sid}_overlay.jpg',quality=94)
        panel([work,overlay,Image.fromarray(lut[mask])],[sid+'原图','新增监督草稿','灰色未参与监督'],OUT/f'{sid}_review.jpg',270)
        selected=np.isin(mask,[6,10,11,3]);ys,xs=np.where(selected);crop=(max(0,int(xs.min())-20),max(0,int(ys.min())-20),min(w,int(xs.max())+21),min(h,int(ys.max())+21))
        panel([work.crop(crop),overlay.crop(crop)],[sid+'目标放大','边界/孔洞待审'],OUT/f'{sid}_detail.jpg',550)
        small=cv2.resize(mask,(960,540),interpolation=cv2.INTER_NEAREST);smrgb=cv2.resize(rgb,(960,540),interpolation=cv2.INTER_LINEAR)
        panel([Image.fromarray(smrgb),Image.fromarray((smrgb*.55+lut[small]*.45).astype(np.uint8))],['960×540有效输入','网络补边输入544×960'],OUT/f'{sid}_input960.jpg',270)
        counts={str(cid):int((mask==cid).sum()) for cid in range(13)}
        checks.append({'id':sid,'working_wh':[w,h],'input_valid_wh':[960,540],'input_tensor_hw':[544,960],'mask_uint8':mask.dtype==np.uint8,
                       'labelme_raster_exact':True,'class_pixels':counts,'input_class_pixels':{str(cid):int((small==cid).sum()) for cid in range(13)},
                       'valid_fraction':float((mask!=255).mean()),'vanished_classes':[cid for cid in range(13) if counts[str(cid)] and not np.any(small==cid)],'human_review':'pending'})
        item.update(annotation=f'data/phone_annotation_batch2_20261104/annotations/{sid}.json',mask=f'data/phone_annotation_batch2_20261104/masks/{sid}.png',annotation_sha256=sha(DATA/'annotations'/f'{sid}.json'),mask_sha256=sha(DATA/'masks'/f'{sid}.png'),status='assistant_draft_pending_human_review',human_review='pending')
        print(sid,'draft_ready',flush=True)
    manifest.update(human_review='pending',training_allowed=False,new_labels=6)
    save(DATA/'manifest.json',manifest);save(OUT/'technical_checks.json',{'passed':True,'rows':checks,'scope':'格式/坐标/输入可见性，不代替人工批准','new_training_steps':0,'new_semantic_model_forwards':0})
    cards=[]
    for item in manifest['items']:
        sid=item['id'];c=next(x for x in checks if x['id']==sid)
        links=' · '.join(f"<a href='../../data/phone_annotation_batch2_20261104/{folder}/{sid}.{ext}'>{label}</a>" for folder,ext,label in [('annotations','json','可编辑JSON'),('labelme_exports','json','Labelme'),('masks','png','单通道掩膜')])
        cards.append(f"<section><h2>{sid}：{item['purpose']}</h2><p>助手草稿，待复核；有效标签{c['valid_fraction']:.1%}。{links}</p><img loading='lazy' src='{sid}_review.jpg'><details><summary>放大边界及960输入</summary><img src='{sid}_detail.jpg'><img src='{sid}_input960.jpg'></details></section>")
    page="""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>新增6张变化条件标签复核</title><style>body{max-width:1450px;margin:24px auto;padding:0 18px;font:17px/1.7 system-ui;color:#172033;background:#f3f6f9}section{padding:18px;background:white;margin:20px 0}img{max-width:100%}.note{background:#fff0cc;padding:16px}</style><h1>新增6张：变化条件与相邻负例</h1><p class='note'>棕色纸箱11、紫色椅子10、红色人6、橙色台阶3、黄色地面候选0、蓝色其他实体5。灰色为未标/不确定，排除损失与评分，不代表通行状态。全部待人工复核，旧32张不重审。椅子/人体的边界辅助只是工具草稿，不继承任何人工批准。</p><p>N04B01远纸箱，N04B02近纸箱与完整可见椅子，N04B03近距裁切人体，N04B04背向全身；N04B05只补可确认桌面/椅背和地面，复杂交叠未标；N04B06台阶核心与墙面，非整图边缘精标。本批仍同纸箱、同人、同批次，不算新独立场景。庭院未用于训练抽帧。</p>"""+''.join(cards)+"<p><a href='technical_checks.json'>技术检查</a></p></html>"
    (OUT/'review.html').write_text(page,encoding='utf-8');save(OUT/'generation.json',{'script':str(Path(__file__).relative_to(ROOT)),'sha256':sha(Path(__file__)),'new_labels':6,'human_review':'pending','training_steps':0,'semantic_model_forwards':0})


if __name__=='__main__':
    main()
