"""按相同GT集合汇总连续精修，新增图只报告训练拟合，不充当独立验证。"""

import json
import html
from pathlib import Path

import numpy as np
from PIL import Image

from e13_preserved_development_v1 import summarize

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ratio(x):
    return "无分母/未预测" if x is None else f"{x:.2%}"


def main():
    stages = [
        ("data49", "results/native_person_ab_v1/E", "results/native_person_data49_v1", {"X18", "X21"}),
        ("eyeview53", "results/native_person_data49_v1", "results/eyeview_structure53_v1", {"S01", "S02", "O01", "O02"}),
    ]
    for title, source_dir, target_dir, new_ids in stages:
        target = ROOT / target_dir
        if not (target / "result.json").exists() or not read(target / "result.json")["completed"]:
            continue
        before = read(ROOT / source_dir / "metrics.json")
        after = read(target / "metrics.json")
        old = {r["id"]: r for r in before["rows"]}
        current = {r["id"]: r for r in after["rows"]}
        common = sorted((set(old) & set(current)) - new_ids)
        matched = {}
        for split in ("train", "seen"):
            ids = [i for i in common if current[i]["split"] == split]
            matrices = []
            for rows in (old, current):
                matrices.append(sum((np.asarray(rows[i]["fine13"]["confusion_matrix"], np.int64) for i in ids),
                                    np.zeros((13, 13), np.int64)))
            assert np.array_equal(matrices[0].sum(1), matrices[1].sum(1))
            matched[split] = {"ids": ids, "before": summarize(matrices[0]), "after": summarize(matrices[1])}
        result = read(target / "result.json")
        lines = [f"# {title} 已审增补与固定低LR精修", "",
                 "保持n/13类/完整画面960/FP32、官方无加权loss；恢复完整模型和AdamW状态，骨干1e-6、头1e-5固定20轮。",
                 "数据、乱序和更新数同时变化，属于连续开发，不作单因素数据效果或独立泛化结论。",
                 f"实际新增{result['optimizer_steps']}更新/{result['real_image_forwards']}真实前向，dummy另{result['constructor_dummy_forwards']}；"
                 f"清醒耗时{result['system_awake_elapsed_seconds']:.2f}秒。",
                 f"保存重载raw逐值一致={result['strict_reload_raw_exact']}，BN统计保持={result['BN_buffers_unchanged']}。",
                 "", "相同旧标签集合对照（排除新增或被扩充的图，避免GT分母变化）：", "",
                 "|集合|图数|类别|之前P/R|之后P/R|GT像素|", "|---|---:|---|---:|---:|---:|"]
        for split, value in matched.items():
            for c, name in ((0, "地面候选"), (3, "台阶"), (4, "路沿"), (6, "人"), (10, "椅子"), (11, "纸箱"), (12, "树干")):
                a, b = value["before"]["classes"][c], value["after"]["classes"][c]
                lines.append(f"|{split}|{len(value['ids'])}|{name}|{ratio(a['precision'])}/{ratio(a['recall'])}|"
                             f"{ratio(b['precision'])}/{ratio(b['recall'])}|{b['GT']}|")
        lines += ["", "新增/扩充图只报告训练标签内的拟合：", "", "|图|类别ID|TP/GT像素|召回|", "|---|---:|---:|---:|"]
        additions = []
        for ident in sorted(new_ids):
            row = current[ident]
            additions.append(row)
            for c in row["fine13"]["classes"]:
                if c["GT"]:
                    lines.append(f"|{ident}|{c['id']}|{c['TP']}/{c['GT']}|{ratio(c['recall'])}|")
        lines += ["", "标签均有用户明确单人复核、来源/批准SHA绑定；灰色255不计监督。新增眼位素材来自同轮旧视频，不是新场地或新独立测试。",
                  "本表P/R仅在现有有效标签范围内统计；局部ignore不能自动计作背景或漏检无关区域。独立测试仍0，旧开发2图已反复查看。",
                  "fit_gate只检查旧地面/椅子/纸箱拟合，不代表全类别或部署验收。默认E10没有替换；无目标板/深度/整机测试。",
                  f"复现：.venv/Scripts/python.exe app/n_fit_baseline_v1.py --job-config configs/native_person_ab_v1/{'data49' if title=='data49' else 'eyeview53'}_job.json。结果目录拒绝覆盖；executed_source.py保留实际源码。"]
        payload = {"matched_old": matched, "new_or_extended": additions, "result": result,
                   "same_GT_denominators": True, "independent_test": 0}
        (target / "matched_comparison.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        (target / "已审增补精修报告.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
        if title == "eyeview53":
            preview(target)
        print({"stage": title, "common": {s: len(v["ids"]) for s,v in matched.items()}, "new_or_extended": sorted(new_ids)})


def preview(target):
    config = read(ROOT / "configs/eyeview_structure53_v1/contract.json")
    palette = np.array([(235,190,55),(170,60,65),(135,110,60),(240,100,35),(230,40,60),
                        (45,160,210),(245,60,160),(70,95,210),(80,155,70),(160,175,190),
                        (165,65,220),(170,100,35),(25,115,55)],np.uint8)
    sections = []
    for ident in ("S01","S02","O01","O02","X01","X14"):
        item = next(x for x in config["items"] if x["id"] == ident)
        original = Image.open(ROOT / item["image"]).convert("RGB")
        truth = np.asarray(Image.open(ROOT / item["mask"]))
        predicted = np.asarray(Image.open(target / f"{ident}.png"))
        assert truth.shape == predicted.shape
        rgb = np.asarray(original)
        gt_color = np.full(rgb.shape,145,np.uint8)
        valid = truth != 255
        gt_color[valid] = palette[truth[valid]]
        maskview = Image.fromarray(gt_color)
        predicted_rgb = (rgb*.55 + palette[predicted]*.45).astype(np.uint8)
        image = Image.fromarray(predicted_rgb)
        original.thumbnail((640,480)); maskview.thumbnail((640,480)); image.thumbnail((640,480))
        strip = Image.new("RGB",(original.width*3,original.height),(245,245,245))
        for n,current in enumerate((original,maskview,image)):
            strip.paste(current,(n*original.width,0))
        strip.save(target / f"{ident}_result_strip.png")
        red = np.zeros((*truth.shape,3),np.uint8)
        errors = valid & np.isin(truth,[3,4,5,6,7,10,11,12]) & (predicted==0)
        red[:] = rgb
        red[errors] = (rgb[errors]*.3 + np.array([255,30,30])*.7).astype(np.uint8)
        risky = Image.fromarray(red)
        risky.thumbnail((960,720))
        risky.save(target / f"{ident}_risk_as_ground.png")
        role = "已看开发图，未参与训练但反复用于分析" if item["split"] == "seen" else "本轮新增已审训练图"
        sections.append(f'<section><h2>{ident}：{role}</h2><p>从左到右：原图／已批准标签（灰255未标）／当前模型预测叠加。</p>'
                        f'<img src="{ident}_result_strip.png"><details><summary>风险GT误成地面候选：{int(errors.sum())}像素</summary>'
                        f'<p>红色只显示有效GT内指定风险类误成类别0；没有红色也不代表正确或可走。</p>'
                        f'<img src="{ident}_risk_as_ground.png"></details></section>')
    (target / "review.html").write_text('<!doctype html><meta charset="utf-8"><title>53图精修结果与失败</title>'
        '<style>body{font-family:system-ui;max-width:1550px;margin:24px auto;background:#f2f5f8;color:#142233}'
        'section{padding:20px;background:white;margin:24px 0}img{max-width:100%;height:auto}</style>'
        '<h1>53图精修：训练有进步，旧开发台阶与路沿仍失败</h1>'
        '<p>51训练＋2已看开发，独立测试0。来源为已有照片与同轮原视频；本页是训练结果观察，不请求重复标签审批。'
        '新图台阶和椅子拟合不代表新场地验证。当前候选不替换默认E10；无深度或通行判断。</p>'
        '<p>黄地面候选、橙台阶、红路沿、蓝静态实体、粉人、紫椅子、棕纸箱、深绿树；其他类颜色见既定schema。</p>'
        '<p><a href="已审增补精修报告.md">数字与分母报告</a> · '
        '<a href="old49_structure_audit/关键结构检查.md">相同旧49图结构统计</a></p>' + ''.join(sections),encoding="utf-8")


if __name__ == "__main__":
    main()
