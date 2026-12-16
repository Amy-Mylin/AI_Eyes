"""记录较近一图真人批准；保留开发用途，准备同固定候选评测。"""

import json
from PIL import Image
import numpy as np
from eyeview_structure_batch_v1 import ROOT, render, save, sha
from frozen_development_eval_v1 import approval_payload, digest


def main():
    data=ROOT/'data/development_near_scale_20261106';out=ROOT/'results/development_near_scale_20261106'
    proof_path=out/'human_review_N06D02_20261106.json'
    assert not proof_path.exists() and not (data/'manifest.json').exists()
    m=json.loads((data/'draft_manifest.json').read_text(encoding='utf-8'));assert m['human_approved']==0
    row=m['items'][0];assert all(sha(ROOT/row[k])==v for k,v in row['binding'].items())
    p=ROOT/row['annotation'];a=json.loads(p.read_text(encoding='utf-8'));before=sha(p)
    mask=np.asarray(Image.open(ROOT/row['mask']));assert np.array_equal(mask,render(a['regions'],(1280,720)))
    proof={'status':'approved','reviewer':'user_single_reviewer','reviewed_at':'2026-11-06',
        'source':'request_user_input_async call_f2921057c0124a6285aa8793a00d79fc','statement':'N06D02通过（已看过）',
        'source_and_group_reviewed':True,'capture_group_not_in_known_sets':True,
        'scope':'只批准新增较近一图可见标签/忽略范围，整组沿用11月6日同场地新批次开发用途，不进训练'}
    a['human_review']={k:proof[k] for k in ('status','reviewer','reviewed_at','source','statement')}
    a['is_human_ground_truth']=True;save(p,a)
    old=json.loads((ROOT/'data/xiamen_capture_incoming/development_next/manifest.json').read_text(encoding='utf-8'))
    group=old['groups'][0];s=a['source']
    item={'id':row['id'],'split':'new_development','group':group['id'],'image':row['image'],'mask':row['mask'],
        'binding':{k:sha(ROOT/row[k])for k in ('image','mask')},
        'risk_annotation':{'path':row['annotation'],'sha256':sha(p)},
        'source':{'kind':'video','identity':s['video_id'],'path':row['source_video'],'sha256':row['source_sha256'],
                  'timestamp_seconds':s['decoded_pts_seconds'],
                  'extraction':json.dumps({k:s[k]for k in ('requested_seconds','decoded_pts_seconds','native_wh','reference_wh','source_to_reference')},ensure_ascii=False)}}
    proof['records']=[{'id':row['id'],'approved_payload_sha256':digest(approval_payload(item,group)),
        'annotation_sha256_before_review':before,'annotation_sha256_after_review':sha(p),
        'mask_sha256':sha(ROOT/row['mask']),'geometry_changed':False}]
    save(proof_path,proof)
    item['approval']={'path':str(proof_path.relative_to(ROOT)),'sha256':sha(proof_path)}
    save(data/'manifest.json',{'version':'frozen-development-manifest-v1','purpose':'new_development',
        'status':'near_single_frame_user_approved','groups':[group],'items':[item]})
    row['human_review']='approved';row['binding']['annotation']=sha(p)
    m['human_approved']=1;save(data/'draft_manifest.json',m)
    page=out/'review.html';text=page.read_text(encoding='utf-8').replace('待本人复核','用户2026-11-06已看过并通过')
    page.write_text(text,encoding='utf-8')
    print({'approved':1,'mask_geometry_unchanged':True,'training_allowed':False})


if __name__=='__main__':main()
