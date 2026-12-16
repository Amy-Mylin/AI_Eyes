"""用原预测缓存按用户批准的新GT重计；不解除暂停、不运行模型。"""

import json
import numpy as np
from PIL import Image
from eyeview_structure_batch_v1 import ROOT,save,sha
from e13_preserved_development_v1 import summarize
from key_structure_audit_v1 import structure_counts


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def pct(v):return '—' if v is None else f'{v:.2%}'


def main():
    out=ROOT/'results/coverage_v2_cache_rescore_20261107';assert not out.exists()
    proof_path=ROOT/'results/annotation_coverage_revision_v2/human_review_first_two_20261107.json'
    proof=read(proof_path);record=next(r for r in proof['records']if r['id']=='N06D01')
    assert sha(ROOT/record['annotation'])==record['annotation_sha256_after_review']
    assert sha(ROOT/record['mask'])==record['mask_sha256']
    a=read(ROOT/record['annotation']);assert a['human_review']['status']=='approved'
    truth=np.asarray(Image.open(ROOT/record['mask']))
    olddir=ROOT/'results/frozen_development_eval_v1/courtyard4_20261106'
    olditem=next(x for x in read(olddir/'manifest.json')['items']if x['id']=='N06D01')
    assert sha(ROOT/olditem['image'])==record['image_sha256']
    old=np.asarray(Image.open(ROOT/olditem['mask']));valid=truth!=255;oldvalid=old!=255
    out.mkdir();rows=[]
    lines=['# N06D01新增覆盖批准后的缓存重计','',
      '模型和预测完全没有变化，仅更换经用户2026-11-07批准的v2标签。旧局部GT与新覆盖GT分母不同，分数变化不是训练收益或退化。',
      f'旧有效GT {int(oldvalid.sum())}像素；新有效GT {int(valid.sum())}像素。共同有效区域标签变化 {int((oldvalid&valid&(old!=truth)).sum())}像素。',
      '本图重计不代表其余4张已修好，也不解除旧51训练标签覆盖审计门槛。无独立场地或通行结论。','',
      '|候选|地面P/R旧局部|地面P/R新覆盖|自然地面P/R新|树木P/R新|其他植被P/R新|',
      '|---|---:|---:|---:|---:|---:|']
    for arm in ('native_B','native_D','structure53'):
        m=read(olddir/arm/'metrics.json');r=next(x for x in m['images']if x['id']=='N06D01')
        predpath=olddir/arm/'N06D01.png';assert sha(predpath)==r['prediction_sha256']
        pred=np.asarray(Image.open(predpath));assert pred.shape==truth.shape
        cm=np.bincount(13*truth[valid].astype(np.int64)+pred[valid],minlength=169).reshape(13,13)
        metrics=summarize(cm);risks=structure_counts(a,truth,pred,{'id':'N06D01'})
        common=oldvalid&valid&(old==truth)
        commoncm=np.bincount(13*truth[common].astype(np.int64)+pred[common],minlength=169).reshape(13,13)
        row={'candidate':arm,'old_partial':r['fine13'],'new_approved_v2':metrics,'risks':risks,
             'unchanged_GT_common':summarize(commoncm),'cached_prediction':str(predpath.relative_to(ROOT)),
             'cached_prediction_sha256':sha(predpath)};rows.append(row)
        oldg=r['fine13']['classes'][0];new=metrics['classes'];pairs=[oldg,new[0],new[2],new[12],new[8]]
        lines.append('|'+arm+'|'+'|'.join(pct(x['precision'])+'/'+pct(x['recall'])for x in pairs)+'|')
    lines+=['','|类ID|新GT像素|B TP/GT|D TP/GT|53图TP/GT|','|---:|---:|---:|---:|---:|']
    for c in range(13):
        n=rows[0]['new_approved_v2']['classes'][c]['GT']
        if n:lines.append(f'|{c}|{n}|'+ '|'.join(f"{r['new_approved_v2']['classes'][c]['TP']}/{n}"for r in rows)+'|')
    lines+=['','旧局部标签不足以评价新补草地、树木、灌木和建筑区域；新结果仅适用于当前已批准v2。没有按这个单图选默认候选、改阈值或新增训练。',
        '批准绑定、原图一致、原PNG SHA、同形状及各候选新GT分母一致检查通过。复现脚本只读原PNG，不导入/构造模型。']
    assert all(np.array_equal(np.asarray(r['new_approved_v2']['confusion_matrix']).sum(1),np.asarray(rows[0]['new_approved_v2']['confusion_matrix']).sum(1))for r in rows)
    save(out/'comparison.json',{'rows':rows,'old_valid_pixels':int(oldvalid.sum()),'new_valid_pixels':int(valid.sum()),
       'same_GT_denominators':True,'approval_record':str(proof_path.relative_to(ROOT)),'approval_sha256':sha(proof_path),
       'new_model_forwards':0,'training_steps':0,'whole_batch_unlocked':False})
    (out/'覆盖修订缓存重计.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print({'cached_predictions':3,'old_GT':int(oldvalid.sum()),'new_GT':int(valid.sum()),
           'ground_PR':{r['candidate']:[r['new_approved_v2']['ground_precision'],r['new_approved_v2']['ground_recall']]for r in rows},
           'new_forwards':0})


if __name__=='__main__':main()
