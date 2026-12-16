"""核查反馈修订的坐标、空隙、输入可见性和未改标签，不代替真人验收。"""

import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw

from annotation_pilot_v1 import rasterize, region_mask
from revise_phone_batch2_feedback_v1 import ROOT, DATA, OUT, read, save, sha


def main():
    manifest=read(DATA/'manifest.json');technical=read(OUT/'technical_checks.json')
    archive=OUT/'feedback_revision_20261104';rows=[];visibility=[];probes=[]
    for sid in ['N04B05','N04B06']:
        item=next(x for x in manifest['items'] if x['id']==sid)
        a=read(ROOT/item['annotation']);mask=np.asarray(Image.open(ROOT/item['mask']))
        size=Image.open(ROOT/item['working_image']).size
        assert a['human_review']['status']=='pending' and not a['is_human_ground_truth'] and not a['training_allowed']
        assert sha(ROOT/item['annotation'])==item['annotation_sha256'] and sha(ROOT/item['mask'])==item['mask_sha256']
        assert mask.dtype==np.uint8 and mask.ndim==2 and set(np.unique(mask))<=set(range(13))|{255}
        assert np.array_equal(rasterize(a,size),mask)
        lm=read(DATA/'labelme_exports'/f'{sid}.json');recovered=Image.new('L',size,255);draw=ImageDraw.Draw(recovered)
        for shape in lm['shapes']:
            draw.polygon([tuple(p) for p in shape['points']],fill=int(shape['label']))
        assert np.array_equal(mask,np.asarray(recovered))
        before=np.asarray(Image.open(archive/f'{sid}_before_mask.png'))
        rows.append({'id':sid,'annotation_revision':a['annotation_revision'],
                     'before_annotation_sha256':sha(archive/f'{sid}_before.json'),'after_annotation_sha256':item['annotation_sha256'],
                     'mask_sha256':item['mask_sha256'],'before_valid_fraction':float((before!=255).mean()),
                     'after_valid_fraction':float((mask!=255).mean()),
                     'before_class_pixels':{str(i):int((before==i).sum()) for i in [0,3,5,10]},
                     'after_class_pixels':{str(i):int((mask==i).sum()) for i in [0,3,5,10]},'human_review':'pending'})
        owner=np.full(mask.shape,-1,np.int16)
        for i,region in enumerate(a['regions']):
            owner[region_mask(region,size)]=i
        if sid=='N04B06':
            for i,region in enumerate(a['regions']):
                if region['id'].startswith('rail_'):
                    target=((owner==i)&(mask==5)).astype(np.uint8)
                    small=cv2.resize(target,(960,540),interpolation=cv2.INTER_NEAREST)
                    visibility.append({'id':region['id'],'working_visible_pixels':int(target.sum()),
                                       'input960_visible_pixels':int(small.sum()),'vanished':bool(target.any() and not small.any())})
            points=[(400,450),(425,540),(520,470),(570,450)]
            assert all(mask[y,x]!=5 for x,y in points)
        else:
            points=[(1150,940),(1200,920),(1540,1020),(1380,740)]
            assert all(mask[y,x]!=10 for x,y in points)
        probes.extend({'id':sid,'xy':[x,y],'actual_class_id':int(mask[y,x]),
                       'scope':'原图目视选定的背景空隙点；不表示全边界人工验收'} for x,y in points)
    latest_b06=read(DATA/'annotations/N04B06.json')
    fine_inventory=latest_b06.get('rail_physical_inventory')
    if fine_inventory:
        expected={'rail_under_handrail_first_diagonal','rail_diagonal_bar_1','rail_diagonal_bar_2','rail_diagonal_bar_3'}
        assert set(fine_inventory['first_to_fourth_fine_diagonals'])==expected
        assert expected<={x['id'] for x in visibility}
        b06_mask=np.asarray(Image.open(DATA/'masks/N04B06.png'))
        assert all(b06_mask[y,x]==5 for x,y in fine_inventory['first_diagonal_visible_spine_probes_xy'])
        assert all(b06_mask[y,x]!=5 for x,y in fine_inventory['adjacent_gap_probes_xy'])
    expected_members=11 if fine_inventory else 10
    assert len(visibility)==expected_members and all(x['working_visible_pixels'] and x['input960_visible_pixels'] for x in visibility)
    for item in manifest['items']:
        assert read(ROOT/item['annotation'])['human_review']['status']=='pending'
        assert sha(ROOT/item['annotation'])==item['annotation_sha256'] and sha(ROOT/item['mask'])==item['mask_sha256']
    old=read(ROOT/'configs/e13_preserved_development_v1/contract.json')
    for item in old['items']:
        assert all(sha(ROOT/item[k])==item['binding'][k] for k in ['annotation','mask','approval'])
    result={'passed':True,'rows':rows,'other4_unchanged_from_feedback_start':True,'old32_bindings_unchanged':True,
            'rail_input_visibility':visibility,'sampled_hole_checks':probes,'human_review_pending':6,
            'approval_inferred':False,'new_training_steps':0,'semantic_model_forwards':0,
            'revision_script_sha256':sha(ROOT/'app/revise_phone_batch2_feedback_v1.py'),
            'probe_note':'1170,970经原图放大确认位于椅子扶手，不是空隙；背景检查采用此处列出的可见地面点。'}
    save(archive/'revision_checks.json',result)
    technical['feedback_revision']=result;save(OUT/'technical_checks.json',technical)
    path=OUT/'review.html';text=path.read_text(encoding='utf-8')
    text=text.replace('有效标签9.5%','有效标签15.8%').replace('有效标签44.5%','有效标签49.3%')
    text=text.replace('N04B05只补可确认桌面/椅背和地面，复杂交叠未标','N04B05已补前景交叠椅子可见部件和邻接地面，未确认孔洞/远景仍忽略')
    text=text.replace('N04B06台阶核心与墙面，非整图边缘精标','N04B06补充可见栏杆，杆件不填孔洞；台阶仍是核心监督，不是整图精标')
    path.write_text(text,encoding='utf-8')
    count=0
    for path in [OUT/'review.html',OUT/'review_B05_B06_r2.html']:
        for ref in re.findall(r'''(?:href|src)=["']([^"']+)["']''',path.read_text(encoding='utf-8')):
            assert (path.parent/ref).resolve().is_file(),ref
            count+=1
    delivery=read(OUT/'delivery_checks.json')
    delivery.update(feedback_revision_checks='feedback_revision_20261104/revision_checks.json',
                    current_page_file_references=count,pending_new=6,human_approved_new=0)
    save(OUT/'delivery_checks.json',delivery)
    generation=read(OUT/'generation.json')
    generation.update(base_generator_before_guard_snapshot='feedback_revision_20261104/base_generator_before_feedback_guard.py',
                      feedback_revision_script='app/revise_phone_batch2_feedback_v1.py',feedback_revised_ids=['N04B05','N04B06'])
    save(OUT/'generation.json',generation)
    print(json.dumps({'passed':True,'rows':rows,'visible_rail_members_at960':len(visibility),'links':count,
                      'old32_unchanged':True,'pending_human':6},ensure_ascii=False))


if __name__=='__main__':
    main()
