"""汇总原生人物迁移及后续有界适配，使用缓存，不新增模型前向。"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from e13_preserved_development_v1 import ROOT, BACK, read, save, summarize

OUT = ROOT / "results/native_person_ab_v1"
TITLES = {"A": "随机人物行，全参数", "B": "继承人物行，全参数",
          "C": "继承人物行，仅输出层", "D": "仅输出层，较快头学习率", "E": "D之后低LR全参数适配",
          "F": "人物行硬冻结，仅适配其他输出行"}


def parent(summary):
    fine = np.asarray(summary["confusion_matrix"])
    matrix = np.zeros((10, 10), np.int64)
    for i in range(13):
        for j in range(13):
            matrix[BACK[i], BACK[j]] += fine[i, j]
    return summarize(matrix)


def ratio(value):
    return "未预测" if value is None else f"{value:.2%}"


def main():
    arms = {}
    for arm in TITLES:
        if not (OUT / arm / "result.json").exists():
            continue
        result = read(OUT / arm / "result.json")
        if not result["completed"]:
            continue
        metrics = read(OUT / arm / "metrics.json")
        arms[arm] = {"result": result, "metrics": metrics,
                     "seen_parent10": parent(metrics["by_split"]["seen"])}
    assert {"A", "B"} <= set(arms)
    # 相同逐图标签分母核对，禁止把不同集合的聚合分数直接比较。
    for arm, values in arms.items():
        for baseline, current in zip(arms["A"]["metrics"]["rows"], values["metrics"]["rows"]):
            assert baseline["id"] == current["id"]
            assert np.array_equal(np.asarray(baseline["fine13"]["confusion_matrix"]).sum(1),
                                  np.asarray(current["fine13"]["confusion_matrix"]).sum(1))
    a_steps = [json.loads(x)["id"] for x in (OUT / "A/steps.jsonl").read_text().splitlines()]
    for arm in ("B", "C", "D", "F"):
        if arm in arms:
            current = [json.loads(x)["id"] for x in (OUT / arm / "steps.jsonl").read_text().splitlines()]
            assert current == a_steps
    save(OUT / "comparison.json", {"arms": arms, "same_GT_denominators": True,
         "A_B_C_D_same_training_ID_order": True, "independent_test": 0,
         "E_is_stage2_not_single_factor_control": True})
    lines = ["# 原生人物知识迁移与适配对照", "", "同n、13类schema、960全画面，未增加在线分支。",
             "A/B只改变主/aux四个最终tensor的目标6行，是否继承原ADE person12；其他初态逐值相等。",
             "原ADE主/aux人物raw logit与B初态在X14同输入最大差均0；概率和argmax不保证保持。",
             "各臂固定40轮、46训练/2已看开发、1840更新、1937真实前向，dummy另1；E从D40再适配40轮。F另增加1次初态raw检查，共1938真实前向。",
             "初态门槛另3次真实前向。没有按开发图选best，没有扩大原臂预算。",
             "", "|臂|方案|开发人体TP/GT|FP|精确率|召回率|开发地面P/R|", "|---|---|---:|---:|---:|---:|---:|"]
    for arm, values in arms.items():
        seen = values["metrics"]["by_split"]["seen"]
        person = seen["classes"][6]
        ground = seen["classes"][0]
        lines.append(f"|{arm}|{TITLES[arm]}|{person['TP']}/{person['GT']}|{person['FP']}|{ratio(person['precision'])}|{ratio(person['recall'])}|{ratio(ground['precision'])}/{ratio(ground['recall'])}|")
    lines += ["", "|臂|训练纸箱P/R|训练椅子P/R|开发车道误地面|开发台阶误地面|", "|---|---:|---:|---:|---:|"]
    for arm, values in arms.items():
        train = values["metrics"]["by_split"]["train"]["classes"]
        p = values["seen_parent10"]
        lines.append(f"|{arm}|{ratio(train[11]['precision'])}/{ratio(train[11]['recall'])}|{ratio(train[10]['precision'])}/{ratio(train[10]['recall'])}|{ratio(p['road_to_ground']['fraction'])}|{ratio(p['stairs_to_ground']['fraction'])}|")
    lines += ["", "解释：A/B支持显式人物初始化在这个有界配方下有价值，不证明全场景泛化或最终安全。",
              "C只冻结非输出状态，人物行仍可学习；C/D非输出参数/全部buffers终值逐值不变。D仅将C输出头初始LR提高10倍，不更换特征或扩大网络。",
              "C较弱不能单凭此判断冻结表征无用；D较快校准后有改善，但误报与其他类代价仍需看。E是两阶段整体改进，不作和B的单因素因果声明。",
              "F与D同初态及配方，额外固定人物输出行；非输出状态、人物行终值及人物raw逐值保持（最大差0）。开发人物召回97.75%但精确率30.16%，说明保住单行raw不能保证13类竞争后的误报可接受；不采用硬冻结人物行。",
              "C/D最早preparation的trainable_parameters计数误含冻结参数，控制台固定文案也不准确；范围以requires_grad、冻结终值检查及合同为准，后续代码已修正这些观测字段。",
              "seen人物GT全部来自X14，且两张开发图已反复参与分析、无椅子/纸箱GT；独立测试仍0。原E只是历史参照，不能与这些新初始化/历史直接作单因素比较。所有候选保持开发角色，不自动替换默认。",
              "", "复现：prepare_native_person_ab_v1.py准备相同初态及数值门槛，再执行n_fit_baseline_v1.py --job-config configs/native_person_ab_v1/{A/B/C/D/E/F}_job.json。已有目录拒绝覆盖；各臂合同和实际源码快照保留。"]
    (OUT / "原生人物迁移对照报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = read(ROOT / "configs/native_person_ab_v1/B_run/contract.json")
    item = next(x for x in config["items"] if x["id"] == "X14")
    original = np.asarray(Image.open(ROOT / item["image"]).convert("RGB"))
    truth = np.asarray(Image.open(ROOT / item["mask"]))
    ys, xs = np.where(truth == 6)
    box = (max(0, xs.min()-50), max(0, ys.min()-50), min(truth.shape[1], xs.max()+51), min(truth.shape[0], ys.max()+51))
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 23)
    canvas = Image.new("RGB", (1500, 290), "#f5f6f8")
    draw = ImageDraw.Draw(canvas)
    for col, arm in enumerate((None, "A", "B")):
        label = "原图" if arm is None else TITLES[arm]
        draw.text((col*500+10, 12), label, font=font, fill="#182238")
        array = original.astype(float)
        if arm:
            mask = np.asarray(Image.open(OUT / arm / "X14.png"))
            tp = (mask == 6) & (truth == 6)
            fp = (mask == 6) & (truth != 6) & (truth != 255)
            array[tp] = array[tp]*.4 + np.asarray([235, 55, 160])*.6
            array[fp] = array[fp]*.4 + np.asarray([255, 40, 40])*.6
        image = Image.fromarray(array.astype(np.uint8)[box[1]:box[3], box[0]:box[2]])
        image.thumbnail((490, 190))
        canvas.paste(image, (col*500+5, 55))
    draw.text((10, 255), "粉＝正确人体；红＝误报。仅展示人体，地形指标见报告；不是独立测试。", font=font, fill="#182238")
    canvas.save(OUT / "person_transfer_comparison.png")
    print({"arms": list(arms), "A_B_person_recall": [arms[k]["metrics"]["by_split"]["seen"]["classes"][6]["recall"] for k in ("A", "B")]})


if __name__ == "__main__":
    main()
