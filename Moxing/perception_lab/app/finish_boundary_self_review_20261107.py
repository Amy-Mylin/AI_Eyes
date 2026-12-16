"""记录r3批准及用户授权自审，补相邻踏石漏边；不伪称新增人工逐像素真值。"""

import copy
import json
import numpy as np
from PIL import Image
from eyeview_structure_batch_v1 import ROOT,polygon,render,save,sha
from semantic13_smoke_v1 import pair


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def main():
    out=ROOT/'results/annotation_self_review_20261107';data=ROOT/'data/annotation_self_review_20261107'
    assert not out.exists() and not data.exists();out.mkdir();data.mkdir()
    human={'status':'approved','reviewer':'user_single_reviewer','reviewed_at':'2026-11-07',
        'source':'request_user_input_async call_6fe56251814c481093849b3e0403823e','statement':'两张r3通过（已看过）','records':[]}
    for ident in ('N06D02','N06D07'):
        p=ROOT/'data/annotation_boundary_r3_20261107'/(ident+'_r3.json');a=read(p);assert a['human_review']['status']=='pending'
        before=sha(p);masksha=sha(ROOT/a['mask']);a['human_review']={k:human[k]for k in ('status','reviewer','reviewed_at','source','statement')}
        a['is_human_ground_truth']=True;a['coverage_status']='human_approved_r3';save(p,a)
        human['records'].append({'id':ident,'annotation':str(p.relative_to(ROOT)),'before_sha256':before,'after_sha256':sha(p),
            'mask':a['mask'],'mask_sha256':masksha,'geometry_changed':False})
    save(out/'human_r3_approval.json',human)
    authority={'date':'2026-11-07','source':'本聊天用户直接消息，附codex-clipboard-f5e9e45c-d46a-4ac5-9aff-e293e73e00b5.png',
        'verbatim_authorization_excerpt':'你改一下，自审继续就可以了','scope':'当前标注小瑕疵修订和按相同规则完成自审，无需逐处再请求确认；不授权改模型/分组/功能范围',
        'human_pixel_review_of_final_deltas':False}
    save(out/'user_review_delegation.json',authority)
    records=[]
    for ident,parent in [('N06D01','data/annotation_coverage_revision_v2/N06D01_review_v2.json'),
                         ('N06D02','data/annotation_boundary_r3_20261107/N06D02_r3.json'),
                         ('N06D06','data/annotation_coverage_revision_v2/N06D06_review_v2.json'),
                         ('N06D07','data/annotation_boundary_r3_20261107/N06D07_r3.json'),
                         ('N06D11','data/annotation_coverage_revision_v2/N06D11_review_v2.json')]:
        p=ROOT/parent;a=read(p);oldmask=np.asarray(Image.open(ROOT/a['mask']));before_regions=copy.deepcopy(a['regions'])
        if ident=='N06D07':
            a['regions'] += [polygon('penultimate_paver_tip_self_review',0,[[798,393],[812,393],[825,397],[827,399],[825,401],[797,402]]),
                            polygon('third_paver_tip_self_review',0,[[800,383],[804,385],[810,387],[810,389],[799,390]])]
        new=render(a['regions'],(oldmask.shape[1],oldmask.shape[0]));changed=new!=oldmask
        if ident=='N06D07':
            assert set(np.unique(oldmask[changed]))=={2} and set(np.unique(new[changed]))=={0}
            for x,y in [(810,396),(805,387)]:assert new[y,x]==0
            for x,y in [(834,402),(823,390)]:assert new[y,x]==2
        else:assert not changed.any()
        if ident in ('N06D01','N06D02'):
            assert a['human_review']['status']=='approved';finalpath=p;maskpath=ROOT/a['mask'];review_kind='human_reviewed'
        else:
            finalpath=data/(ident+'_self_review.json');maskpath=data/(ident+'_self_review.png');Image.fromarray(new).save(maskpath)
            a['revision_parent']={'annotation':parent,'annotation_sha256':sha(p),'mask':a['mask'],'mask_sha256':sha(ROOT/a['mask'])}
            a['mask']=str(maskpath.relative_to(ROOT));a['human_review']={'status':'not_claimed_for_final_version','source':None}
            a['reference_review']={'status':'assistant_reviewed_under_user_authorization','reviewer':'GPT-6.1 Sol',
                'authorization_record':str((out/'user_review_delegation.json').relative_to(ROOT)),
                'scope':'目视核对原图/轮廓/遮挡/孔洞、类别与边界；非专业双人真值'}
            a['is_human_ground_truth']=False;a['training_allowed']=False;a['coverage_status']='assistant_self_reviewed_reference'
            save(finalpath,a);review_kind='user_authorized_assistant_review'
        assert np.array_equal(new,np.asarray(Image.open(maskpath)))
        record={'id':ident,'image':a['image'],'image_sha256':sha(ROOT/a['image']),'annotation':str(finalpath.relative_to(ROOT)),
            'annotation_sha256':sha(finalpath),'mask':str(maskpath.relative_to(ROOT)),'mask_sha256':sha(maskpath),
            'review_kind':review_kind,'changed_from_parent_pixels':int(changed.sum()),'training_allowed':False}
        records.append(record)
        if ident=='N06D07':
            image=Image.open(ROOT/a['image']).convert('RGB');col=np.asarray(image).copy();palette={0:(235,190,55),2:(135,110,60),3:(240,100,35),5:(45,160,210),6:(240,60,160),8:(90,170,65),12:(20,105,50)}
            for cls,color in palette.items():
                hit=new==cls;col[hit]=(col[hit]*.55+np.array(color)*.45).astype(np.uint8)
            Image.fromarray(col).save(out/'N06D07_final_overlay.png')
            box=(740,365,865,425);w,h=125,60;strip=Image.new('RGB',(w*3,h))
            oldimage=np.asarray(image).copy()
            for cls,color in palette.items():
                hit=oldmask==cls;oldimage[hit]=(oldimage[hit]*.55+np.array(color)*.45).astype(np.uint8)
            for i,img in enumerate((image,Image.fromarray(oldimage),Image.fromarray(col))):strip.paste(img.crop(box),(i*w,0))
            strip.resize((1500,240),Image.Resampling.NEAREST).save(out/'pavers_source_r3_final.png')
            _,target,tx=pair({'image':a['image'],'mask':str(maskpath.relative_to(ROOT))});Image.fromarray(target).save(out/'N06D07_960_mask.png')
    save(out/'current_development_references.json',{'items':records,'source_group':'courtyard_and_adjacent_stairs_20261106',
        'review_authority':authority,'new_model_forwards':0,'training_steps':0,'not_all_human_ground_truth':True})
    save(out/'technical_checks.json',{'canonical_and_PNG_exact':True,'manual_pixel_anchors_passed':4,
        'only_D07_classes_2_to_0_changed':True,'D07_changed_pixels':next(x['changed_from_parent_pixels']for x in records if x['id']=='N06D07'),
        'other_current_reference_masks_unchanged':True,'old_versions_preserved':True,'new_model_forwards':0,'training_steps':0})
    print({'references':len(records),'D07_changed_pixels':records[3]['changed_from_parent_pixels'],'new_forwards':0})


if __name__=='__main__':main()
