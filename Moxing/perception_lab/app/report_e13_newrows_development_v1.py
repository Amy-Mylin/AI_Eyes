"""对新三行实验做PNG重计，报告固定地面收缩代价与细类误报。"""

from pathlib import Path
import html
import json

import numpy as np
from PIL import Image

from e13_preserved_development_v1 import BACK, ROOT, read, save, sha
from annotation_pilot_v1 import region_mask
from semantic13_expansion_v1 import panel

OUT = ROOT / "results/e13_newrows_development_v1"
CFG = ROOT / "configs/e13_newrows_development_v1"
GROUPS = {"old_train26": "旧26训练", "new_train4": "首批新4训练", "new_train6": "本批新6训练", "seen_dev2": "已看开发2"}


def frac(n, d):
    return {"numerator": int(n), "denominator": int(d), "fraction": float(n / d) if d else None}


def pct(value):
    return "未覆盖" if value is None else f"{value:.2%}"


def main():
    config, result = read(CFG / "contract.json"), read(OUT / "result.json")
    assert result["completed"] and result["engineering_pass"] and result["optimizer_steps"] == 720
    metrics = {p: read(OUT / p / "metrics.json") for p in ["E_parent_reference", "initial13", "last20"]}
    refs = {r["id"]: r for r in read(OUT / "E_reference_manifest.json")}
    ground, false_positive_rows, paper_confusion = [], [], []
    matrices = {p: {g: np.zeros((13, 13), np.int64) for g in GROUPS} for p in ["initial13", "last20"]}
    for item in config["items"]:
        sid = item["id"]
        gt = np.asarray(Image.open(ROOT / item["mask"]))
        valid = gt != 255
        assert sha(ROOT / refs[sid]["path"]) == refs[sid]["sha256"]
        baseline = np.asarray(Image.open(ROOT / refs[sid]["path"]))
        for phase in ["initial13", "last20"]:
            path = OUT / phase / f"{sid}.png"
            pred = np.asarray(Image.open(path))
            original = next(r for r in metrics[phase]["images"] if r["id"] == sid)
            assert sha(path) == original["prediction_sha256"]
            assert pred.shape == gt.shape and pred.dtype == np.uint8 and set(np.unique(pred)) <= set(range(13))
            cm = np.bincount(13 * gt[valid].astype(np.int64) + pred[valid], minlength=169).reshape(13, 13)
            matrices[phase][item["group"]] += cm
            if phase == "initial13":
                assert np.array_equal(BACK[pred], baseline)
            else:
                assert not ((pred == 0) & (baseline != 0)).any()
        # 新类只能抢标签；逐类记录在旧0～9监督上的误报，而不是只看总地面变少。
        confusion = cm
        false_positive_rows.append({"id": sid, "group": item["group"],
            "newclass_FP_on_old_GT": {str(c): {"total": int(confusion[:10, c].sum()),
                "by_GT_0_to_9": confusion[:10, c].tolist()} for c in [10, 11, 12]},
            "newclass_FP_all_valid": {str(c): int(confusion[:, c].sum() - confusion[c, c]) for c in [10, 11, 12]}})
        paper_confusion.append({"id": sid, "group": item["group"], "GT_paper": int(confusion[11].sum()),
                                "predicted_as_ids_0_to_12": confusion[11].tolist()})
        eg, fg = baseline == 0, pred == 0
        removed = eg & ~fg
        ground.append({"id": sid, "group": item["group"],
            "E_ground_retained_all": frac((eg & fg).sum(), eg.sum()),
            "E_ground_retained_valid": frac((eg & fg & valid).sum(), (eg & valid).sum()),
            "removed_true_ground": int((removed & (gt == 0)).sum()),
            "removed_false_ground": int((removed & valid & (gt != 0)).sum()),
            "ground_GT": int((gt == 0).sum()),
            "new_obstacle_labels_on_ground_GT": {str(c): int(((gt == 0) & (pred == c)).sum()) for c in [10, 11, 12]}})
    for phase in matrices:
        for group in GROUPS:
            cm = matrices[phase][group]
            assert np.array_equal(cm, metrics[phase]["groups"][group]["fine13"]["confusion_matrix"])
            parent = np.zeros((10, 10), np.int64)
            for a in range(13):
                for b in range(13):
                    parent[BACK[a], BACK[b]] += cm[a, b]
            assert np.array_equal(parent, metrics[phase]["groups"][group]["parent10"]["confusion_matrix"])
    step_rows = [json.loads(line) for line in (OUT / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(step_rows) == 720 and [r["step"] for r in step_rows] == list(range(1, 721))
    import random
    for epoch in range(1, 21):
        expected = config["train_ids"].copy()
        random.Random(config["seed"] + epoch).shuffle(expected)
        actual = [r for r in step_rows if r["epoch"] == epoch]
        assert [r["id"] for r in actual] == expected and all(r["phase"] == "new_rows_only" for r in actual)
    compact, roi_summary = {}, {}
    for g in GROUPS:
        compact[g] = {}
        for phase, data in metrics.items():
            m = data["groups"][g]["parent10"]
            fine = data["groups"][g]["fine13"]
            compact[g][phase] = {"parent_miou": m["GT_supported_miou"], "fine_miou": fine["GT_supported_miou"] if fine else None,
                "ground_precision": m["ground_precision"], "ground_recall": m["ground_recall"],
                "road_to_ground": m["road_to_ground"], "stairs_to_ground": m["stairs_to_ground"],
                "curb_to_ground": m["curb_to_ground"], "curb_recall": m["classes"][4]["recall"],
                "person_recall": m["classes"][6]["recall"],
                "fine_classes": {str(c): fine["classes"][c] for c in [10, 11, 12]} if fine else None}
            risks = [r for image in data["images"] if image["group"] == g for r in image["risks"]
                     if r["risk_type"] in {"thin_pole", "thin_support", "railing"} and r["target_pixels"]]
            roi_summary.setdefault(g, {})[phase] = {"nonempty_ROIs": len(risks),
                "below_half_parent_coverage": sum(r["parent_correct"] / r["target_pixels"] < .5 for r in risks),
                "target_pixels": sum(r["target_pixels"] for r in risks),
                "parent_correct_pixels": sum(r["parent_correct"] for r in risks),
                "fine_correct_pixels": sum(r["fine_correct"] for r in risks), "as_ground": sum(r["as_ground"] for r in risks)}
        a = [(x["id"], r["id"], r["target_pixels"]) for x in metrics["initial13"]["images"] if x["group"] == g for r in x["risks"]]
        b = [(x["id"], r["id"], r["target_pixels"]) for x in metrics["last20"]["images"] if x["group"] == g for r in x["risks"]]
        assert a == b
    ground_group, fp_group = {}, {}
    for g in GROUPS:
        selected = [r for r in ground if r["group"] == g]
        ground_group[g] = {k: frac(sum(r[k]["numerator"] for r in selected), sum(r[k]["denominator"] for r in selected))
                           for k in ["E_ground_retained_all", "E_ground_retained_valid"]}
        ground_group[g].update({k: sum(r[k] for r in selected) for k in ["removed_true_ground", "removed_false_ground", "ground_GT"]})
        fp = [r for r in false_positive_rows if r["group"] == g]
        fp_group[g] = {str(c): {"total_FP_on_old_GT": sum(r["newclass_FP_on_old_GT"][str(c)]["total"] for r in fp),
                               "total_FP_all_valid": sum(r["newclass_FP_all_valid"][str(c)] for r in fp),
                               "by_GT_0_to_9": np.sum([r["newclass_FP_on_old_GT"][str(c)]["by_GT_0_to_9"] for r in fp], axis=0).tolist()}
                       for c in [10, 11, 12]}
    save(OUT / "comparison.json", {"groups": compact, "ground_cost": ground_group, "newclass_false_positives": fp_group,
        "same_visible_ROI": roi_summary, "scope": "冻结＋新增监督＋类权重组合；非单变量因果比较，独立test0，不采用默认"})
    save(OUT / "ground_cost.json", {"groups": ground_group, "images": ground})
    save(OUT / "newclass_false_positives.json", {"groups": fp_group, "images": false_positive_rows})
    save(OUT / "paper_confusion.json", paper_confusion)
    # B06逐根只计最终可见所属像素，沿用已批准r3，不把遮挡/孔洞补成杆件。
    b06 = next(x for x in config["items"] if x["id"] == "N04B06")
    annotation = read(ROOT / b06["annotation"])
    truth = np.asarray(Image.open(ROOT / b06["mask"]))
    old = np.asarray(Image.open(ROOT / refs["N04B06"]["path"]))
    final = np.asarray(Image.open(OUT / "last20/N04B06.png"))
    owner = np.full(truth.shape, -1, np.int16)
    for i, region in enumerate(annotation["regions"]):
        owner[region_mask(region, (truth.shape[1], truth.shape[0]))] = i
    bar_rows = []
    for i, region in enumerate(annotation["regions"]):
        if region["id"].startswith("rail_"):
            selected = (owner == i) & (truth == region["class_id"])
            bar_rows.append({"id": region["id"], "visible_GT_pixels": int(selected.sum()),
                "E_parent_correct": int(((old == 5) & selected).sum()),
                "last_parent_correct": int(((BACK[final] == 5) & selected).sum()),
                "E_as_ground": int(((old == 0) & selected).sum()),
                "last_as_ground": int(((final == 0) & selected).sum())})
    save(OUT / "B06_same_visible_bar_ROIs.json", {"scope": "同一r3实际可见所属像素，255及后画前景覆盖排除", "rows": bar_rows})
    assert sha(ROOT / result["checkpoint"]) == result["checkpoint_sha256"]
    assert sha(ROOT / config["E_baseline"]["checkpoint"]) == config["E_baseline"]["sha256"]
    assert sha(ROOT / config["protected_sources"]["path"]) == config["protected_sources"]["sha256"]
    save(OUT / "report_checks.json", {"passed": True, "prediction_masks_recounted": 76,
        "same_valid_GT_and_visible_ROI": True, "fixed_720_step_order": True,
        "all38_initial_parent_equals_E": True, "all38_final_ground_subset_E": True,
        "E_checkpoint_and_protected_sources_unchanged": True, "new_model_forwards": 0, "new_optimizer_steps": 0})
    schema = read(ROOT / "data/semantic13_expansion_v1/label_schema_draft.json")
    lut = np.full((256, 3), 145, np.uint8)
    for row in schema["classes"]:
        lut[row["id"]] = row["rgb"]
    review = OUT / "review"
    review.mkdir(exist_ok=True)
    cards = []
    for sid in ["N04A01", "N04A02", "N04B01", "N04B02", "N04B03", "N04B05", "N04B06", "C05", "X01", "X14"]:
        item = next(x for x in config["items"] if x["id"] == sid)
        work = Image.open(ROOT / item["image"]).convert("RGB")
        rgb = np.asarray(work)
        truth = np.asarray(Image.open(ROOT / item["mask"]))
        masks = [truth, np.asarray(Image.open(ROOT / refs[sid]["path"])), np.asarray(Image.open(OUT / "last20" / f"{sid}.png"))]
        alpha = np.where(truth == 255, .08, .45)[..., None]
        views = [work] + [Image.fromarray((rgb * (1-alpha) + lut[m] * alpha).astype(np.uint8)) for m in masks]
        panel(views, [sid + "原图", "人工局部标签", "E旧十类", "新三行720步"], review / f"{sid}.jpg", 320)
        cards.append(f"<h3>{sid}</h3><img loading='lazy' src='review/{sid}.jpg'>")
    rows, fine_rows, ground_rows = [], [], []
    for g, title in GROUPS.items():
        for phase, name in [("E_parent_reference", "E/初始父类"), ("last20", "本轮末20")]:
            m = compact[g][phase]
            rows.append(f"<tr><td>{title}</td><td>{name}</td><td>{pct(m['parent_miou'])}</td><td>{pct(m['ground_precision'])}</td>"
                f"<td>{pct(m['ground_recall'])}</td><td>{pct(m['road_to_ground']['fraction'])}</td><td>{pct(m['stairs_to_ground']['fraction'])}</td>"
                f"<td>{pct(m['curb_to_ground']['fraction'])}</td><td>{pct(m['person_recall'])}</td><td>{pct(m['curb_recall'])}</td></tr>")
        for c in [10, 11, 12]:
            m = compact[g]["last20"]["fine_classes"][str(c)]
            fine_rows.append(f"<tr><td>{title}</td><td>{html.escape(config['names'][str(c)])}</td><td>{m['TP']:,}</td><td>{m['FP']:,}</td>"
                f"<td>{m['FN']:,}</td><td>{pct(m['recall'])}</td><td>{fp_group[g][str(c)]['total_FP_on_old_GT']:,}</td></tr>")
        m = ground_group[g]
        ground_rows.append(f"<tr><td>{title}</td><td>{pct(m['E_ground_retained_all']['fraction'])}</td>"
            f"<td>{pct(m['E_ground_retained_valid']['fraction'])}</td><td>{m['removed_true_ground']:,}</td><td>{m['removed_false_ground']:,}</td></tr>")
    seen = compact["seen_dev2"]["last20"]
    # 只读报告，不把工程不变量或局部训练高分当成可部署结论。
    conclusion = (f"本轮工程通过，新增细类质量目标失败，不采用。固定20轮720步，旧10行权重、全部非输出状态和38图旧10行raw数值不变；"
        f"seen2父类mIoU {pct(seen['parent_miou'])}、ground recall {pct(seen['ground_recall'])}。"
        "4张训练纸箱223,664个GT像素TP为0；树木训练和seen2召回均0。椅子旧26/新4/新6训练召回仅5.07%/10.22%/16.76%，"
        "并在旧0～9有效GT产生36,292/21/9,665个椅子FP。"
        "仅输出新三行具有学习能力，人6/路沿4被冻结，新增人体/台阶主要是新细类的负例约束；不能声称修复其零召回。"
        "本轮没有支持按同一约束直接加轮的证据；保留失败候选和数据，不改变默认E，不自动追加训练或切换结构。")
    page = "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>仅训新三行720步</title><style>body{max-width:1900px;margin:24px auto;padding:0 18px;font:17px/1.65 system-ui;color:#172033;background:#f4f6f9}table{border-collapse:collapse;background:white}th,td{border:1px solid #ccd4df;padding:8px}img{max-width:100%}.note{padding:15px;background:#fff0cc}</style><h1>保留E旧能力的参数约束：仅训新增三行</h1>"
    page += f"<p class='note'>{html.escape(conclusion)}</p><p>36训练＋已看开发2，独立test0；旧26／首批新4／本批新6／seen2分组。纸箱仍同一布置多视角，灰色255排除，不称独立泛化。庭院保护素材未推理、训练或选参。</p>"
    page += f"<p>CE新增三类权重={config['class_weights'][10:]}，旧类均1；数据/计数只来自36训练。一次冻结＋新监督＋权重组合，不作单变量归因。实际候选前向{result['new_model_forwards']}，E新增{result['new_E_forwards']}（复用32）；训练{result['training_elapsed_seconds']:.1f}秒。</p>"
    page += "<h2>同一有效GT回并十类</h2><table><tr><th>范围</th><th>阶段</th><th>mIoU</th><th>地面P</th><th>地面R</th><th>车道→地面</th><th>台阶→地面</th><th>路沿→地面</th><th>人R</th><th>路沿R</th></tr>" + "".join(rows) + "</table>"
    page += "<h2>地面收缩的代价</h2><p>旧10 logits固定只限制新类竞争；最终父类mask仍可变化。ground子集检查不是成功标准。下表同时列出有效GT上牺牲的真地面与去掉的误地面。</p><table><tr><th>范围</th><th>E地面保留全图</th><th>有效GT中保留</th><th>失去真地面像素</th><th>去掉误地面像素</th></tr>" + "".join(ground_rows) + "</table>"
    page += "<h2>新增细类TP/FP/FN及旧标签误报</h2><p>seen2没有纸箱GT时召回为未覆盖，FP仍统计；其他GT上的新类预测均计FP。</p><table><tr><th>范围</th><th>类别</th><th>TP</th><th>FP</th><th>FN</th><th>R</th><th>旧0～9 GT上的FP</th></tr>" + "".join(fine_rows) + "</table>"
    page += "<h2>具体失败与可支持的判断</h2><p>N04B02纸箱141,878像素中138,482仍分其他静态实体5，3,051分地面、345分椅子，纸箱命名0；并非完全没有实体分割。N04B03/B04人体分别5,443/2,290像素被新增椅子标签抢走，人召回仍0。X01/X14有效标签指标完全保持E，原有车道/台阶/路沿误地面未修复。纸箱和树木行已实际更新，不能归为未执行训练；也不能单凭这次约束实验认定n容量不足或证明其他路线必然成功。</p>"
    page += "<h2>同一可见细结构ROI</h2><pre>" + html.escape(json.dumps(roi_summary, ensure_ascii=False, indent=2)) + "</pre><h2>关键例图</h2>" + "".join(cards)
    page += "<p><a href='comparison.json'>分组完整比较</a> · <a href='label_audit.json'>工作图与输入类别计数</a> · <a href='B06_same_visible_bar_ROIs.json'>B06同一可见杆件逐根统计</a> · <a href='newclass_false_positives.json'>新类FP明细</a> · <a href='ground_cost.json'>地面代价</a> · <a href='final_old10_logits_gate.json'>全38旧logits</a> · <a href='state_invariants.json'>首步/每轮状态不变量</a> · <a href='result.json'>运行记录</a> · <a href='复现说明.md'>复现说明</a></p></html>"
    (OUT / "index.html").write_text(page, encoding="utf-8")
    (OUT / "复现说明.md").write_text(
        "# 新三行720步开发实验\n\n" + conclusion + "\n\n"
        "既有环境：`.venv/Scripts/python.exe`，依赖版本与本地loss源码SHA见 `configs/e13_newrows_development_v1/contract.json`。未安装依赖或修改服务/默认模型。\n\n"
        "实际命令（从 E:/AI_Eyes/Moxing/perception_lab 执行）：\n\n"
        "```powershell\n.venv/Scripts/python.exe app/record_phone_batch2_review_v1.py\n"
        ".venv/Scripts/python.exe app/prepare_e13_newrows_development_v1.py\n"
        ".venv/Scripts/python.exe app/e13_newrows_development_v1.py\n"
        ".venv/Scripts/python.exe app/report_e13_newrows_development_v1.py\n```\n\n"
        "前三项均有已存在保护，不能在原目录重启或追加训练；报告重计不进行模型前向。准备过程中旧首4批准采用历史字段，首次通用review_is_current不兼容而退出；已按原审批事件SHA核验修正，没有改旧标签或发生训练。\n\n"
        "唯一初始化：`models/e13_initialization_probe_v1/E_expanded13_initial.pt`，SHA=" + config["initialization_checkpoint"]["sha256"] + "。没有从两轮失败last20续训。主/aux四个最终输出tensor仅10/11/12行可更新，AdamW组内decay0，只对新3行手工0.01衰减，lr1e-4。旧梯度/矩为0，非输出/BN完全冻结。普通13类argmax，13→10映射10/11→5、12→8。\n\n"
        f"实际20×36={result['optimizer_steps']}步；候选前向{result['new_model_forwards']}（起始38＋训练720＋末轮38＋重载1），E新增6，复用32。权重SHA={result['checkpoint_sha256']}。\n\n"
        "保留初始/最终76份mask、E新增6份、旧10行raw压缩数组、首步/每轮/最终状态检查、新行变动、严格重载与关键例图。76 PNG重新计数通过，720步顺序及ROI分母对应。无异常/OOM/GT漂移、没有自动best/延长或清理旧证据。报告为开发质量诊断，独立test0；不输出距离、通行或行走结论。\n", encoding="utf-8")
    print(json.dumps({"groups": compact, "ground_cost": ground_group, "FP": fp_group, "ROI": roi_summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
