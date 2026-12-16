"""仅修三图已确认小区域；保留历史标签，未完成的整图覆盖仍待处理。"""
import copy
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from eyeview_structure_batch_v1 import ROOT, render, polygon, save, sha
from semantic13_smoke_v1 import pair

DATA=ROOT/'data/train_priority_repairs_v1'
OUT=ROOT/'results/train_priority_repairs_v1'
AUTH=ROOT/'results/annotation_self_review_20261107/user_review_delegation.json'
COLORS={0:(235,190,55),1:(210,70,70),2:(135,110,60),3:(240,100,35),4:(240,60,190),5:(45,160,210),6:(40,80,220),7:(130,40,80),8:(100,190,60),9:(225,225,225),10:(165,65,220),11:(180,105,35),12:(10,90,45),255:(110,110,110)}

PATCHES={
'C01':[(12,[(289,541),(291,531),(309,531),(314,540),(315,558),(316,591),(316,623),(315,659),(314,692),(313,720),(314,746),(294,746),(293,710),(291,682),(290,649),(287,626),(286,609),(289,587),(289,562)],'可沿上下连续追踪的棕榈干，修正banana_plants吞入的8；芭蕉叶仍保留8')],
'X17':[(0,[(1687,1278),(1700,1261),(1713,1265),(1728,1272),(1736,1274),(1743,1269),(1754,1261),(1767,1273),(1780,1281),(1792,1278),(1804,1277),(1818,1274),(1819,1318),(1800,1323),(1750,1324),(1700,1322),(1682,1320),(1684,1296)],'右前盆栽枝干右侧明确铺装空隙，保留植株实体边界'),
 (5,[(1576,1327),(1602,1323),(1640,1321),(1681,1321),(1724,1324),(1768,1330),(1804,1338),(1834,1352),(1850,1364),(1565,1364),(1555,1358),(1551,1350),(1555,1342),(1563,1335)],'同一红褐盆体全部明确可见盆沿/内壁，不只修右半；真实前景枝叶随后还原8'),
 (8,[(1648,1321),(1657,1322),(1662,1333),(1670,1344),(1670,1364),(1660,1364),(1658,1347),(1650,1338)],'盆体前方左侧可见木质支干，保留原植株8类口径'),
 (8,[(1670,1321),(1679,1322),(1679,1364),(1665,1364),(1666,1348)],'盆体前方主支干可见部分，不能被盆体5吞掉'),
 (8,[(1582,1325),(1590,1323),(1604,1343),(1615,1364),(1609,1364),(1595,1345)],'盆体左侧细斜支干，不补遮挡后的部分'),
 (8,[(1550,1320),(1560,1318),(1572,1329),(1580,1342),(1570,1347),(1556,1338)],'盆沿左端前景可辨叶片，遮挡处仍为8')],
'X22':[(8,[(92,1460),(112,1467),(137,1486),(140,1505),(132,1516),(116,1514),(105,1502),(99,1484)],'土坡前景可辨完整绿叶A'),
 (8,[(46,1452),(61,1457),(78,1463),(73,1475),(55,1482),(46,1474)],'可辨绿叶B'),
 (8,[(151,1462),(168,1463),(176,1476),(169,1489),(155,1486),(148,1477)],'可辨绿叶C'),
 (8,[(306,1455),(321,1454),(335,1475),(330,1498),(317,1499),(306,1483)],'可辨绿叶D'),
 (8,[(363,1488),(370,1489),(378,1500),(375,1511),(365,1508)],'可辨绿叶E'),
 (8,[(108,1571),(126,1576),(142,1587),(138,1603),(122,1607),(115,1597)],'可辨绿叶F'),
 (8,[(236,1569),(251,1563),(269,1577),(265,1591),(250,1598),(239,1587)],'可辨绿叶G'),
 (8,[(465,1555),(486,1544),(499,1554),(499,1570),(486,1583),(472,1573)],'右侧土坡上的可辨绿叶H'),
 (8,[(314,1672),(330,1685),(340,1708),(333,1730),(314,1740),(304,1720),(305,1693)],'下方可辨绿叶I'),
 (8,[(108,1735),(123,1729),(141,1740),(148,1767),(139,1781),(123,1778),(112,1760)],'下方可辨绿叶J'),
 (255,[(128,1674),(140,1674),(143,1684),(137,1689),(128,1687)],'旧审计锚点(135,1680)过暗且枝叶/地表混合，本批不能确认2或8；最小范围暂忽略，不强行改8')]
}
BOXES={'C01':(260,500,335,800),'X17':(1560,1190,1840,1365),'X22':(0,1400,600,1850)}


def colored(mask):
    rgb=np.zeros((*mask.shape,3),np.uint8)
    for c,v in COLORS.items():rgb[mask==c]=v
    return rgb


def main(ids=None):
    DATA.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    contract_path=ROOT/'configs/eyeview_structure53_v1/contract.json';c=json.loads(contract_path.read_text(encoding='utf-8'))
    selected=set(ids or PATCHES)
    previous=json.loads((OUT/'validation.json').read_text(encoding='utf-8'))if(OUT/'validation.json').exists()else{}
    results=[r for r in previous.get('items',[])if r['id']not in selected]
    for sid,spec in PATCHES.items():
        if sid not in selected:continue
        item=next(r for r in c['items']if r['id']==sid);assert item['split']=='train'
        for k,v in item['binding'].items():assert sha(ROOT/item[k])==v
        a=json.loads((ROOT/item['annotation']).read_text(encoding='utf-8'));source=Image.open(ROOT/item['image']).convert('RGB');w,h=source.size
        before=np.asarray(Image.open(ROOT/item['mask']))
        # 仅把原有归一化坐标按既有规则展开成整数像素；先证明基底逐像素不变。
        regions=copy.deepcopy(a['regions'])
        for r in regions:
            for k in ['points','holes']:
                if k=='points':r[k]=[[round(x/1000*(w-1)),round(y/1000*(h-1))]for x,y in r[k]]
                else:r[k]=[[[round(x/1000*(w-1)),round(y/1000*(h-1))]for x,y in hole]for hole in r.get(k,[])]
            r['review_status']='preserved_historical_geometry'
        assert np.array_equal(before,render(regions,source.size))
        for key in ['risk_regions','risk_attributes']:
            for r in a.get(key,[]):
                if 'points'in r:r['points']=[[round(x/1000*(w-1)),round(y/1000*(h-1))]for x,y in r['points']]
                if 'holes'in r:r['holes']=[[[round(x/1000*(w-1)),round(y/1000*(h-1))]for x,y in hole]for hole in r['holes']]
        patches=[]
        for i,(cid,points,note)in enumerate(spec):
            r=polygon(f'{sid}_confirmed_patch_{i+1}',cid,points);r.update(origin='assistant_manual_visible_boundary_repair',review_status='assistant_reviewed_under_user_authorization',description_zh=note);patches.append(r)
        regions+=patches
        a.update(id=sid,image=item['image'],mask=str((DATA/f'{sid}.png').relative_to(ROOT)),coordinate_system='pixel_xy_on_reference_png',image_wh=[w,h],regions=regions,
          human_review={'status':'not_human_reviewed_delta','source':None},is_human_ground_truth=False,training_allowed=False,
          assistant_review={'status':'assistant_reviewed_under_user_authorization','authorization':str(AUTH.relative_to(ROOT)),'authorization_sha256':sha(AUTH),'human_pixel_review_of_deltas':False},
          scope='仅本批明确错误及必要相邻边界修订；未完成整图覆盖，不自动获得训练准入',coverage_status='coverage_pending',
          revision_parent={'contract':str(contract_path.relative_to(ROOT)),'contract_sha256':sha(contract_path),'item':item},
          repair_scope=[{'region_id':r['id'],'class_id':r['class_id'],'description_zh':r['description_zh']}for r in patches])
        if sid=='X22':a['repair_scope_note']='原审计点(135,1680)放大后过暗，不把该点定为8；本批只修轮廓明确的叶片，不把整坡草土翻类。其余叶缘/未覆盖区域仍待后续处理。'
        mask=render(regions,source.size);allowed=np.zeros(before.shape,bool)
        for r in patches:allowed|=render([dict(r,class_id=1)],source.size)==1
        changed=before!=mask;assert not(changed&~allowed).any()
        target=DATA/f'{sid}.json';save(target,a);Image.fromarray(mask).save(DATA/f'{sid}.png')
        assert np.array_equal(mask,render(json.loads(target.read_text(encoding='utf-8'))['regions'],source.size))
        assert np.array_equal(mask,np.asarray(Image.open(DATA/f'{sid}.png')))
        assert all(0<=x<w and 0<=y<h for r in regions for pts in[r['points']]+r.get('holes',[])for x,y in pts)
        rgb=np.asarray(source);old=(rgb*.55+colored(before)*.45).astype('uint8');new=(rgb*.55+colored(mask)*.45).astype('uint8')
        box=BOXES[sid];raw=source.crop(box);left=Image.fromarray(old).crop(box);right=Image.fromarray(new).crop(box)
        page=Image.new('RGB',(raw.width*3,raw.height+24),'white');page.paste(raw,(0,24));page.paste(left,(raw.width,24));page.paste(right,(raw.width*2,24));ImageDraw.Draw(page).text((2,2),f'{sid} original / old / repaired | source bbox {box}',fill='black');page.save(OUT/f'{sid}_before_after.png')
        preview=Image.fromarray(new);preview.thumbnail((960,960));preview.save(OUT/f'{sid}_full_overlay.png')
        delta=np.zeros((*mask.shape,3),np.uint8);delta[changed]=(255,70,100);Image.fromarray(delta).save(OUT/f'{sid}_delta.png')
        array,small,tx=pair({'image':item['image'],'mask':a['mask']});Image.fromarray(small).save(OUT/f'{sid}_960_mask.png');image960=(array[0].transpose(1,2,0)*255).round().astype('uint8');Image.fromarray((image960*.55+colored(small)*.45).astype('uint8')).save(OUT/f'{sid}_960_overlay.png')
        transitions=[]
        for old_id,new_id in np.unique(np.stack([before[changed],mask[changed]],axis=1),axis=0):transitions.append({'from':int(old_id),'to':int(new_id),'pixels':int(((before==old_id)&(mask==new_id)&changed).sum())})
        results.append({'id':sid,'changed_pixels':int(changed.sum()),'transitions':transitions,'outside_manual_patch_changed_pixels':0,'base_coordinate_conversion_exact':True,'repaint_exact':True,'PNG_roundtrip_exact':True,'coordinates_in_bounds':True,'image_wh':[w,h],'IDs':np.unique(mask).tolist(),'transform_960':tx,'annotation_sha256':sha(target),'mask_sha256':sha(DATA/f'{sid}.png'),'parent_item':item,'coverage_status':'coverage_pending','assistant_review_status':'assistant_reviewed_under_user_authorization','is_human_ground_truth':False,'training_allowed':False})
    save(OUT/'validation.json',{'items':results,'training_steps':0,'quality_NN_forwards':0,'SAM_calls':0,'authorization':str(AUTH.relative_to(ROOT)),'authorization_sha256':sha(AUTH),'script_sha256':sha(Path(__file__))})
    print([{k:r[k]for k in ['id','changed_pixels','transitions']}for r in results])


if __name__=='__main__':main()
