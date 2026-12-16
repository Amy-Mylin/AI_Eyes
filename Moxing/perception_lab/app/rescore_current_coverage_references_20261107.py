"""按当前人工/授权自审参考标签重计原5图缓存，分开记录复核来源。"""

import json
import numpy as np
from PIL import Image
from eyeview_structure_batch_v1 import ROOT,save,sha
from e13_preserved_development_v1 import summarize
from key_structure_audit_v1 import structure_counts


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def pct(x):return '未评' if x is None else f'{x:.2%}'


def main():
    refs_path=ROOT/'results/annotation_self_review_20261107/current_development_references.json';refs=read(refs_path)
    out=ROOT/'results/annotation_self_review_20261107/cache_rescore';assert not out.exists();out.mkdir()
    rows=[]
    for item in refs['items']:
        assert sha(ROOT/item['annotation'])==item['annotation_sha256'] and sha(ROOT/item['mask'])==item['mask_sha256']
        a=read(ROOT/item['annotation']);truth=np.asarray(Image.open(ROOT/item['mask']));valid=truth!=255
        cache=ROOT/'results/frozen_development_eval_v1'/('near1_20261106' if item['id']=='N06D02' else 'courtyard4_20261106')
        original=next(r for r in read(cache/'manifest.json')['items']if r['id']==item['id'])
        assert np.array_equal(np.asarray(Image.open(ROOT/original['image']).convert('RGB')),np.asarray(Image.open(ROOT/item['image']).convert('RGB')))
        for arm in ('native_B','native_D','structure53'):
            metrics=read(cache/arm/'metrics.json');old=next(r for r in metrics['images']if r['id']==item['id'])
            png=cache/arm/(item['id']+'.png');assert sha(png)==old['prediction_sha256']
            pred=np.asarray(Image.open(png));assert pred.shape==truth.shape
            cm=np.bincount(13*truth[valid].astype(np.int64)+pred[valid],minlength=169).reshape(13,13)
            rows.append({'id':item['id'],'candidate':arm,'review_kind':item['review_kind'],
                'metrics':summarize(cm),'risks':structure_counts(a,truth,pred,{'id':item['id']}),
                'prediction_path':str(png.relative_to(ROOT)),'prediction_sha256':sha(png),
                'label_path':item['mask'],'label_sha256':item['mask_sha256']})
    lines=['# 当前5图覆盖参考标签缓存重计','',
       '本批标签包含实际人工批准和用户授权助手自审两种来源，逐图记录，不宣称全部为人工真值或独立验收。模型/预测未改变，标签范围不同，不把分数变化解释成训练收益/退化。',
       '5张原预测×3候选，共15个缓存统计；新增模型前向0、训练0。旧51训练标签覆盖审计未完，训练和新质量模型评估继续暂停。','',
       '|图|复核来源|有效参考像素|B地面P/R|D地面P/R|53图地面P/R|','|---|---|---:|---:|---:|---:|']
    for item in refs['items']:
        subset=[r for r in rows if r['id']==item['id']];s=subset[0]['metrics']
        assert all(np.array_equal(np.asarray(r['metrics']['confusion_matrix']).sum(1),np.asarray(s['confusion_matrix']).sum(1))for r in subset)
        review='用户已看过批准' if item['review_kind']=='human_reviewed' else '按用户授权助手自审'
        lines.append(f"|{item['id']}|{review}|{s['valid_pixels']}|"+'|'.join(pct(r['metrics']['ground_precision'])+'/'+pct(r['metrics']['ground_recall'])for r in subset)+'|')
    lines+=['','|图|53图自然地面R|53图树木R|53图台阶R|53图椅子R|53图纸箱R|','|---|---:|---:|---:|---:|---:|']
    for item in refs['items']:
        row=next(r for r in rows if r['id']==item['id'] and r['candidate']=='structure53')
        lines.append('|'+item['id']+'|'+'|'.join(pct(row['metrics']['classes'][i]['recall'])for i in [2,12,3,10,11])+'|')
    selfrow=next(r for r in rows if r['id']=='N06D11' and r['candidate']=='structure53')['metrics']['classes'][6]
    lines += ['',f"D11新增人6仅为拍摄者自身可见鞋腿：53图候选TP/GT={selfrow['TP']}/{selfrow['GT']}。不作为完整路人、动态行人或冲突识别能力证据。",
       '地面像素召回高但精确率低仍是主要问题之一；缺类时未评而非通过。此报告不自动排序/选默认，不给实际距离、通过或行走结论。',
       '授权自审不会自动解除训练来源/标签语义审计，也不改变整批开发组用途。原PNG、旧批准和旧版本均保留。']
    save(out/'metrics.json',{'rows':rows,'reference_registry_sha256':sha(refs_path),'new_model_forwards':0,'training_steps':0,
        'review_sources_separated':True,'independent_test':0,'not_all_human_ground_truth':True})
    (out/'覆盖参考标签重计.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print({'cached_predictions':len(rows),'new_model_forwards':0,'training_steps':0})


if __name__=='__main__':main()
