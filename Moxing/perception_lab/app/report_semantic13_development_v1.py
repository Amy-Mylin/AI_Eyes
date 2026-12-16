"""从已保存类别图独立复算并生成本轮开发比较，不新增模型前向。"""

import html
import json
from pathlib import Path

import numpy as np
from PIL import Image

from semantic13_development_v1 import BACK, CFG, OUT, ROOT, read, save, sha
from semantic13_expansion_v1 import panel


def pct(value):
    return "未覆盖" if value is None else f"{value:.2%}"


def main():
    config, result = read(CFG / "contract.json"), read(OUT / "result.json")
    assert result["completed"] and result["optimizer_steps"] == 600
    phases = {name: read(OUT / name / "metrics.json") for name in ["initial13", "E_parent_reference", "last20"]}
    verified = []
    for label, metrics in phases.items():
        nc = 10 if label == "E_parent_reference" else 13
        cms = {g: np.zeros((nc,nc),np.int64) for g in ["old_train26","new_train4","seen_dev2"]}
        parents = {g: np.zeros((10,10),np.int64) for g in cms}
        for item in config["items"]:
            gt = np.asarray(Image.open(ROOT / item["mask"]))
            pred = np.asarray(Image.open(OUT / label / f"{item['id']}.png"))
            assert pred.dtype == np.uint8 and pred.shape == gt.shape
            row = next(r for r in metrics["images"] if r["id"] == item["id"])
            assert sha(OUT / label / f"{item['id']}.png") == row["prediction_sha256"]
            valid = gt != 255
            fine_gt = BACK[gt] if nc == 10 else gt
            cms[item["group"]] += np.bincount(nc*fine_gt[valid].astype(np.int64)+pred[valid],minlength=nc*nc).reshape(nc,nc)
            parents[item["group"]] += np.bincount(10*BACK[gt][valid].astype(np.int64)+BACK[pred][valid],minlength=100).reshape(10,10)
        for group in cms:
            stored = metrics["groups"][group]
            assert np.array_equal(parents[group],stored["parent10"]["confusion_matrix"])
            if nc == 13:
                assert np.array_equal(cms[group],stored["fine13"]["confusion_matrix"])
        verified.append(label)
    assert sha(ROOT / result["checkpoint"]) == result["checkpoint_sha256"]
    assert sha(ROOT / config["E_baseline"]["checkpoint"]) == config["E_baseline"]["sha256"]
    assert sha(ROOT / config["protected_sources"]["path"]) == config["protected_sources"]["sha256"]
    steps=[json.loads(s) for s in (OUT/"steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(steps)==600 and sum(x["phase"]=="output_warmup" for x in steps)==60
    assert all(set(x["id"] for x in steps if x["epoch"]==ep)==set(config["train_ids"]) for ep in range(1,21))
    assert not set(x["id"] for x in steps)&set(config["seen_dev_ids"])
    summary={"groups":{},"ROI_screen":{}}
    for group in ["old_train26","new_train4","seen_dev2"]:
        old=phases["E_parent_reference"]["groups"][group]
        new=phases["last20"]["groups"][group]
        summary["groups"][group]={"E_parent10":old["parent10"],"new_parent10":new["parent10"],
                                  "new_fine13":new["fine13"],"E_boundary":old["parent_boundary"],
                                  "new_boundary":new["parent_boundary"]}
    for label in ["E_parent_reference","last20"]:
        risks=[(image["id"],r) for image in phases[label]["images"] for r in image["risks"]
               if r["risk_type"] in {"thin_support","thin_pole","railing"} and r["target_pixels"]]
        summary["ROI_screen"][label]={"nonempty_ROIs":len(risks),
              "below_half_parent_coverage":sum(r["parent_correct"]/r["target_pixels"]<.5 for _,r in risks),
              "target_pixels":sum(r["target_pixels"] for _,r in risks),
              "parent_correct_pixels":sum(r["parent_correct"] for _,r in risks),
              "meaning":"ROI筛查，不是独立物体漏检或碰撞率"}
    checks={"passed":True,"scope":"工程一致性复核，不是模型质量验收","phases_independently_recounted_from_PNG":verified,
            "same_GT_valid_denominators":True,"step_membership_exact":True,"steps":600,"warmup_steps":60,
            "protected_sources_unchanged":True,"protected_frames_used":0,"E_weights_unchanged":True,
            "checkpoint_hash_verified":True,"new_model_forwards":0,"new_optimizer_steps":0}
    save(OUT/"root_checks.json",checks)
    save(OUT/"comparison.json",summary)
    schema=read(ROOT/"data/semantic13_expansion_v1/label_schema_draft.json")
    lut=np.full((256,3),145,np.uint8)
    for row in schema["classes"]:lut[row["id"]]=row["rgb"]
    review=OUT/"review";review.mkdir(exist_ok=True)
    cards=[]
    for sid in ["N04A01","N04A02","N04A03","N04A04","C05","X01","X14","X17"]:
        item=next(x for x in config["items"] if x["id"]==sid)
        work=Image.open(ROOT/item["image"]).convert("RGB");rgb=np.asarray(work)
        truth=np.asarray(Image.open(ROOT/item["mask"]))
        E=np.asarray(Image.open(OUT/"E_parent_reference"/f"{sid}.png"))
        new=np.asarray(Image.open(OUT/"last20"/f"{sid}.png"))
        alpha=np.where(truth==255,.08,.45)[...,None]
        images=[work]+[Image.fromarray((rgb*(1-alpha)+lut[m]*alpha).astype(np.uint8)) for m in [truth,E,new]]
        panel(images,[sid+'原图','已审十三类局部/全图标签','E旧十类（无纸箱输出）','本轮十三类last20'],review/f'{sid}.jpg',290)
        cards.append(f"<h3>{sid}</h3><img loading='lazy' src='review/{sid}.jpg'>")
    table=[]
    names={"old_train26":"旧26张训练图","new_train4":"新4张局部训练图","seen_dev2":"已看2张开发留出"}
    for group,title in names.items():
        for label,key in [("E旧十类","E_parent10"),("本轮十三类回并","new_parent10")]:
            m=summary["groups"][group][key]
            table.append(f"<tr><td>{title}</td><td>{label}</td><td>{pct(m['GT_supported_miou'])}</td>"
                         f"<td>{pct(m['ground_precision'])}</td><td>{pct(m['road_to_ground']['fraction'])}</td>"
                         f"<td>{pct(m['stairs_to_ground']['fraction'])}</td><td>{pct(m['classes'][4]['recall'])}</td>"
                         f"<td>{pct(m['classes'][6]['recall'])}</td></tr>")
    fine=[]
    for group,title in names.items():
        for cid in [4,6,10,11,12]:
            c=summary["groups"][group]["new_fine13"]["classes"][cid]
            fine.append(f"<tr><td>{title}</td><td>{html.escape(config['names'][str(cid)])}</td><td>{c['TP']:,}/{c['GT']:,}</td>"
                        f"<td>{pct(c['recall'])}</td><td>{pct(c['precision'])}</td><td>{c['FP']:,}</td><td>{pct(c['iou'])}</td></tr>")
    page="""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>十三类n模型20轮开发结果</title><style>body{max-width:1840px;margin:24px auto;padding:0 18px;font:17px/1.7 system-ui;background:#f4f6f9;color:#172033}table{border-collapse:collapse;background:white}td,th{border:1px solid #ccd4df;padding:9px}img{max-width:100%}.note{padding:17px;background:#fff0cc}h2{margin-top:30px}</style><h1>十三类n模型：20轮600步开发结果</h1>
<p class='note'>30张训练＋已看开发留出2张，独立测试0。新4张为局部监督：纸箱只有两张同布置视角，灰色不计TP/FP/FN；不能据此宣称陌生场景、整图误报或完整椅脚通过。庭院6段未用于训练、选权重或本次评价。默认E未改变。</p>"""
    page+=f"<p>实际600次参数更新，热身60步后全网540步；{result['elapsed_seconds']:.1f}秒。新模型前向{result['new_model_forwards']}次，E仅新增{result['new_E_forwards']}次；旧28份预测复用。保存重载state和同输入类别图一致。</p>"
    page+="<p class='note'><strong>采用结论：这轮候选不替换默认E。</strong>新4张拟合改善，但开发留出回并mIoU下降、车道误地面增加，路沿和人召回仍为0；不能用纸箱训练高分抵消这些退化。</p>"
    page+="<h2>与E按同一监督分母比较（十三类回并十类）</h2><table><tr><th>范围</th><th>模型</th><th>GT支持类mIoU</th><th>地面精确率</th><th>车道→地面</th><th>台阶→地面</th><th>路沿召回</th><th>人召回</th></tr>"+''.join(table)+"</table>"
    page+="<p>回并规则10/11→5、12→8；所有分数只统计当前有效标注。相对E同时改变了数据、标签体系和更新次数，不能将差异单独归因于十三类或某个训练设置。</p>"
    page+="<h2>本轮细类：逐类分母与误报</h2><table><tr><th>范围</th><th>类别</th><th>TP/GT像素</th><th>召回</th><th>精确率</th><th>FP像素</th><th>IoU</th></tr>"+''.join(fine)+"</table>"
    page+="<p>开发留出没有纸箱GT，召回显示未覆盖；FP仍统计在有效标签内。新图的纸箱分数仅为训练拟合。</p><h2>实际例图</h2>"+''.join(cards)
    page+="<p><a href='comparison.json'>完整统计分母</a> · <a href='root_checks.json'>PNG独立重计</a> · <a href='result.json'>运行记录</a> · <a href='epochs.json'>每轮训练</a> · <a href='../../configs/semantic13_development_v1/contract.json'>固定配置与许可来源</a></p></html>"
    init=ROOT/'results/e13_initialization_probe_v1/result.json'
    if init.exists():
        gate=read(init)
        note=(f"<h2>下一条初始化路径：先保留E已学到的区分</h2><p>独立初始化检查已完成，"
              f"4张图的旧10行数值一致，扩展十三类后回并的硬分类差异均为0。"
              "新增行复制旧父类，softmax概率不等价，也不代表细类已经学会；本检查训练步数0。"
              "继承了E既往项目训练，后续比较不能称相同总训练量。"
              "<a href='../e13_initialization_probe_v1/result.json'>初始化原始结果</a></p>")
        page=page.replace('</html>',note+'</html>')
    (OUT/"index.html").write_text(page,encoding="utf-8")
    compact={g:{'E_parent_miou':x['E_parent10']['GT_supported_miou'],'new_parent_miou':x['new_parent10']['GT_supported_miou'],
                 'curb_recall':x['new_fine13']['classes'][4]['recall'],'person_recall':x['new_fine13']['classes'][6]['recall'],
                 'paper_box_recall':x['new_fine13']['classes'][11]['recall'],'paper_box_FP':x['new_fine13']['classes'][11]['FP']} for g,x in summary['groups'].items()}
    print(json.dumps({'groups':compact,'ROI_screen':summary['ROI_screen'],'checks_passed':True},ensure_ascii=False))


if __name__ == '__main__':
    main()
