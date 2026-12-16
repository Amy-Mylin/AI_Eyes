"""复用B缓存，与G联合细类初始化对照；全程不新增模型前向。"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from e13_preserved_development_v1 import ROOT, read, save

OUT = ROOT / "results/native_person_ab_v1"


def pct(x):
    return "无分母/未预测" if x is None else f"{x:.2%}"


def main():
    values = {a: read(OUT / a / "metrics.json") for a in ("B", "G")}
    assert read(OUT / "G/result.json")["completed"]
    orders = {a: [__import__("json").loads(x)["id"] for x in (OUT / a / "steps.jsonl").read_text().splitlines()]
              for a in ("B", "G")}
    assert orders["B"] == orders["G"]
    for a, b in zip(values["B"]["rows"], values["G"]["rows"]):
        assert a["id"] == b["id"]
        assert np.array_equal(np.asarray(a["fine13"]["confusion_matrix"]).sum(1),
                              np.asarray(b["fine13"]["confusion_matrix"]).sum(1))
    lines = ["# G：联合原生细类初始化的固定对照", "",
        "保持同n/13/960，G从不可变B_initial开始，只增加最终main/aux四tensor的目标chair10←ADE chair19、tree12←ADE tree4；原person6及其余状态与B初态逐值一致。",
        "三原生行的main/aux raw logit与源150类同输入最大差均0；不承诺概率/argmax保持。chair/tree只作初始化先验，项目标签定义不改，不复制box或平均多行。",
        "匹配旧B的48标签＝46训练＋2已看开发，40轮1840步；使用全新optimizer，同LR/顺序/loss/BN/FP32。没有混入新49/53图，旧B只复用缓存。",
        "结论只评估椅子与树木两行一起继承的策略，不分别归因；seen2无椅子GT，不报虚构椅子开发召回。",
        "", "|集合|类|B精确率/召回|G精确率/召回|GT像素|", "|---|---|---:|---:|---:|"]
    for split in ("train", "seen"):
        for c, name in ((0,"地面"),(3,"台阶"),(4,"路沿"),(6,"人"),(10,"椅子"),(11,"纸箱"),(12,"树木")):
            b, g = [values[a]["by_split"][split]["classes"][c] for a in ("B", "G")]
            lines.append(f"|{split}|{name}|{pct(b['precision'])}/{pct(b['recall'])}|{pct(g['precision'])}/{pct(g['recall'])}|{b['GT']}|")
    cross = {}
    lines += ["", "检查抢分类及地形代价：", "", "|集合|错误|B错误/GT|G错误/GT|", "|---|---|---:|---:|"]
    for split in ("train", "seen"):
        cross[split] = {}
        for gt, preds, label in ((6,[10,12],"人物误椅/树"),(0,[10,12],"地面误椅/树"),
                                  (3,[0],"台阶误地面"),(1,[0],"车道误地面")):
            rows = []
            for arm in ("B", "G"):
                cm = np.asarray(values[arm]["by_split"][split]["confusion_matrix"])
                row = {"errors": int(cm[gt,preds].sum()), "GT": int(cm[gt].sum())}
                row["fraction"] = row["errors"] / row["GT"] if row["GT"] else None
                rows.append(row)
            cross[split][label] = dict(zip(("B", "G"), rows))
            lines.append(f"|{split}|{label}|{rows[0]['errors']}/{rows[0]['GT']} ({pct(rows[0]['fraction'])})|"
                         f"{rows[1]['errors']}/{rows[1]['GT']} ({pct(rows[1]['fraction'])})|")
    histories = {a: read(OUT / a / "history.json") for a in ("B", "G")}
    lines += ["", "固定20/40轮观测（预定主结果为40轮，不选best）：", "",
              "|轮数|臂|开发人P/R|开发树P/R|训练椅子P/R|", "|---:|---|---:|---:|---:|"]
    for index, epoch in enumerate((20,40)):
        for arm in ("B","G"):
            value = histories[arm][index]
            person, tree = [value["by_split"]["seen"]["classes"][c] for c in (6,12)]
            chair = value["by_split"]["train"]["classes"][10]
            lines.append(f"|{epoch}|{arm}|{pct(person['precision'])}/{pct(person['recall'])}|"
                         f"{pct(tree['precision'])}/{pct(tree['recall'])}|{pct(chair['precision'])}/{pct(chair['recall'])}|")
    result = read(OUT / "G/result.json")
    roi = {a: read(OUT / a / "key_structure_audit/counts.json") for a in ("B", "G")}
    roi_tables = {a: {(r["split"],r["group"]): r for r in v["summary"]} for a,v in roi.items()}
    lines += ["", "匹配37个风险ROI（不含新X18或眼位四图）：", "",
              "|集合/风险|GT像素|B细类正确/误地面|G细类正确/误地面|", "|---|---:|---:|---:|"]
    for key,b in roi_tables["B"].items():
        g = roi_tables["G"][key]
        assert b["GT"] == g["GT"]
        lines.append(f"|{'/'.join(key)}|{b['GT']}|{b['fine_correct']/b['GT']:.2%}/{b['as_walking_surface']/b['GT']:.2%}|"
                     f"{g['fine_correct']/g['GT']:.2%}/{g['as_walking_surface']/g['GT']:.2%}|")
    lines += ["", "决定：G树木有收益，但人物召回及旧开发台阶/路沿代价更差，不替换默认，不继续拆行扫参或按20轮挑best。此结论针对本次联合初始化配方，不证明所有原生细类迁移策略无效。"]
    lines += ["", f"G新增{result['optimizer_steps']}更新/{result['real_image_forwards']}真实前向、dummy另1，清醒耗时{result['system_awake_elapsed_seconds']:.2f}秒。初态门槛另2前向/1dummy。",
              "保存重载raw逐值一致、BN统计保持、相同GT分母及全部1840个训练ID顺序通过。独立测试0，默认E10未替换，未在目标硬件运行。",
              "像素指标来自现有有效GT，灰色忽略不当背景；不是实际危险事件、距离或身体通过验证。",
              "复现：prepare_native_fine_G_v1.py后执行n_fit_baseline_v1.py --job-config configs/native_person_ab_v1/G_job.json。已有目录拒绝覆盖。"]
    save(OUT / "G/matched_B_comparison.json", {"by_arm": values, "cross_errors": cross, "risk_ROIs": roi,
        "same_ID_order": True, "same_GT_denominators": True, "independent_test": 0})
    (OUT / "G/联合细类初始化对照.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    config = read(ROOT / "configs/native_person_ab_v1/G_run/contract.json")
    item = next(x for x in config["items"] if x["id"] == "X14")
    original = np.asarray(Image.open(ROOT / item["image"]).convert("RGB"))
    gt = np.asarray(Image.open(ROOT / item["mask"]))
    colors = {0: np.array([240,190,50]), 3: np.array([245,100,30]),
              6: np.array([240,50,160]), 10: np.array([160,60,220]), 12: np.array([30,130,60])}
    canvas = Image.new("RGB", (1500,450), "#f5f6f8")
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",22)
    draw = ImageDraw.Draw(canvas)
    for n, arm in enumerate((None,"B","G")):
        rgb = original.copy()
        if arm:
            pred = np.asarray(Image.open(OUT / arm / "X14.png"))
            for c,color in colors.items():
                selected = pred == c
                rgb[selected] = (rgb[selected]*.48 + color*.52).astype(np.uint8)
        image = Image.fromarray(rgb)
        image.thumbnail((490,365))
        canvas.paste(image,(n*500+5,45))
        draw.text((n*500+10,8),"原图" if arm is None else arm,font=font,fill="#142233")
    draw.text((10,410),"同一已看开发图；黄地面、橙台阶、粉人、紫椅、绿树。不是独立验收。",font=font,fill="#142233")
    canvas.save(OUT / "G/B_G_X14.png")
    print({"seen_cross_errors": cross["seen"], "G_result": result})


if __name__ == "__main__":
    main()
