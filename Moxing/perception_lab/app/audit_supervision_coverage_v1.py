"""按实际训练合同和批准掩膜盘点监督，不把画面出现或类外框当物体实例。"""

import numpy as np
from pathlib import Path
from PIL import Image
from eyeview_structure_batch_v1 import ROOT,save,sha
from frozen_development_eval_v1 import read
from semantic13_smoke_v1 import pair


def main():
    out=ROOT/'results/supervision_coverage_v1';assert not out.exists();out.mkdir()
    contract_path=ROOT/'configs/eyeview_structure53_v1/contract.json';contract=read(contract_path)
    records=[]
    for item in contract['items']:
        if item['split']!='train':continue
        assert all(sha(ROOT/item[k])==v for k,v in item['binding'].items())
        a=read(ROOT/item['annotation']);_,target,_=pair(item)
        source=a.get('source',a.get('provenance',{}))
        source=source if isinstance(source,dict) else {}
        classes={}
        for c in (10,11):
            ys,xs=np.where(target==c)
            classes[str(c)]={'input_label_pixels':int(len(xs)),
                'class_union_bbox_wh':None if not len(xs) else [int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1)],
                'bbox_scope':'同图该类所有标注像素的联合外框，不是单个实例尺寸',
                'partial_or_cut_status':'需结合原图/已知限制；不由外框推断完整'}
        has_paper=classes['11']['input_label_pixels']>0
        records.append({'id':item['id'],'annotation':item['annotation'],'image':item['image'],
            'classes':classes,'source_video':source.get('source_video'),'video_id':source.get('video_id'),
            'requested_seconds':source.get('requested_seconds'),'instance_identity':'not_systematically_registered',
            'supervised_negative_pixels_for_box':int(np.isin(target,[0,5,10]).sum()),
            'box_positive':has_paper,'known_limits':a.get('known_limits',[]),
            'foreground_context_note':a.get('scope',a.get('ground_truth_scope',''))})
    assert len(records)==51
    papers=[r for r in records if r['box_positive']]
    chair=[r for r in records if r['classes']['10']['input_label_pixels']]
    registry=read(ROOT/'data/xiamen_capture_v1/phone_source_registry.json')
    scenes=read(ROOT/'data/xiamen_capture_incoming/phone_originals_20261104/scene_groups.json')
    nov4=[r for r in scenes['items'] if r['id'] in {f'N04V{i:02d}'for i in range(1,8)}]
    assert len(nov4)==7
    old=[{k:r.get(k)for k in ('id','preferred_path','description','scene_attributes','leakage_group','capture_round')}for r in registry['recording_families']]
    public=[i['id']for i in contract['items']if i['split']=='train' and i['id'].startswith('X')]
    result={'contract_sha256':sha(contract_path),'train_images':51,'chair_positive_images':len(chair),
        'box_positive_images':len(papers),'box_positive_source_videos':sorted({r['source_video']for r in papers if r['source_video']}),
        'records':records,'allowed_candidate_source_pool':{'nov1_recording_families':old,'nov4_indoor7':nov4,'already_train_public_images':public},
        'scope':'合同明确进入训练的标签像素盘点；旧候选视频不因此获准直接训练，仍需对应新标签批准',
        'new_training_steps':0,'new_model_forwards':0,'nov6_development_kept_out':True}
    save(out/'coverage.json',result)
    lines=['# 已允许训练来源的监督覆盖盘点','',
       f'以当前实际51张训练图为基线，纸箱正例{len(papers)}图、椅子正例{len(chair)}图。逐项核对当前合同绑定，统计真实960输入标签；没有新增模型前向或训练。',
       '图数、同图连通块和类别联合外框都不当作独立物体实例数。未做逐个物体完整/裁切人工清点，未知保持未知。','',
       '|纸箱正例图|来源视频|请求秒|960纸箱标签像素|该类联合外框宽×高|','|---|---|---:|---:|---|']
    for r in papers:
        c=r['classes']['11'];lines.append(f"|{r['id']}|{r['video_id'] or Path(r['source_video']).name}|{r['requested_seconds']}|{c['input_label_pixels']}|{c['class_union_bbox_wh']}|")
    lines+=['','结论：当前纸箱监督只来自11月4日的两段楼内视频N04V03/V05，5张正例不等于5个独立实例或5种背景。已有正例内含不同图内像素尺度，不能仅因新远景失败就断言训练中完全没有小纸箱。',
        '已有候选素材：两段原片尚有未标时刻，可补遮挡/边缘，但仍同组同背景，继续密集抽帧不足以补室外迁移。旧11月1日登记来源有教室、椅子等候选描述，尚不能由描述认定新纸箱实例存在或不存在。公开图中未形成已审纸箱正例；这不是对全部未标区域物体不存在的证明。',
        '已标负例：每图分别记录地面0、静态实体5、椅子10的有效像素数；有负例不代表已覆盖所有易混材质/外观，不能由像素总数宣布负例充分。',
        '明确监督缺口：允许训练集合中尚无本次确认过的室外纸箱正例/对应背景对照。11月6日5张已审开发标签不能为填缺口回流训练，保护庭院原片继续保护。是否已有其他可许可训练的互补室外箱子/新实例，只能进一步从允许候选中实际核实，当前不伪造覆盖。',
        '下一步只针对互补训练监督来源做选择：优先核实既有允许候选里不同背景/不同实例的可用画面；确实没有再提出最小补拍要求。暂不重复同原片中间帧标注或训练，不据此扩大模型。',
        '', '复现：.venv/Scripts/python.exe app/audit_supervision_coverage_v1.py；已有目录拒绝覆盖。coverage.json保留51图逐项数值和已登记候选来源，未改任何标签或分组。']
    (out/'监督覆盖盘点.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print({'train':len(records),'chair_positive':len(chair),'paper_positive':len(papers),'paper_source_videos':len(result['box_positive_source_videos']),'new_forwards':0})


if __name__=='__main__':main()
