"""记录新增覆盖两图的真实用户批准；只更新复核元数据，不解除整批暂停。"""

import copy
import json
import numpy as np
from PIL import Image
from eyeview_structure_batch_v1 import ROOT,render,save,sha


def main():
    data=ROOT/'data/annotation_coverage_revision_v2';out=ROOT/'results/annotation_coverage_revision_v2'
    proof_path=out/'human_review_first_two_20261107.json';assert not proof_path.exists()
    proof={'date':'2026-11-07','reviewer':'user_single_reviewer',
        'source':'request_user_input_async call_f2493e8e272e4e2f9e442bff5fdf8473',
        'statement':'两张v2通过（已看过）','scope':'仅T01_review_v2与N06D01_review_v2新增可见覆盖；非其他4图或旧51训练图批准','records':[]}
    for ident in ('T01','N06D01'):
        p=data/(ident+'_review_v2.json');a=json.loads(p.read_text(encoding='utf-8'))
        assert a['human_review']['status']=='pending'
        regions=copy.deepcopy(a['regions']);mask_path=ROOT/a['mask'];mask=np.asarray(Image.open(mask_path));before=sha(p)
        assert np.array_equal(mask,render(regions,(mask.shape[1],mask.shape[0])))
        a['human_review']={'status':'approved','reviewer':proof['reviewer'],'reviewed_at':proof['date'],
                          'source':proof['source'],'statement':proof['statement']}
        a['coverage_status']='user_approved_coverage_v2';a['is_human_ground_truth']=True;a['training_allowed']=False
        save(p,a);assert regions==a['regions']
        proof['records'].append({'id':ident,'annotation':str(p.relative_to(ROOT)),'annotation_sha256_before_review':before,
            'annotation_sha256_after_review':sha(p),'mask':a['mask'],'mask_sha256':sha(mask_path),
            'image':a['image'],'image_sha256':sha(ROOT/a['image']),'geometry_changed':False})
        page=out/('review_'+ident+'_v2.html');t=page.read_text(encoding='utf-8')
        t=t.replace('<h1>','<p style="background:#daf1df;padding:14px">用户已于2026-11-07看过并批准本v2；只批准本图新增覆盖，其他图/整批未放行。</p><h1>',1)
        page.write_text(t,encoding='utf-8')
    save(proof_path,proof)
    gate_path=ROOT/'configs/annotation_coverage_revision_v2/status.json';g=json.loads(gate_path.read_text(encoding='utf-8'))
    g['approved_revisions']=['T01_review_v2','N06D01_review_v2'];g['pending_current_batch']=['N06D06','N06D07','N06D11','N06D02']
    g['approval_record']={'path':str(proof_path.relative_to(ROOT)),'sha256':sha(proof_path)}
    assert not g['training_allowed'] and not g['new_quality_evaluation_allowed'];save(gate_path,g)
    print({'approved_coverage_revisions':2,'geometry_changed':False,'whole_batch_unlocked':False})


if __name__=='__main__':main()
