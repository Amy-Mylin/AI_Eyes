"""复用43图实验缓存，按旧39、新2及已看开发分开报告。"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from e13_preserved_development_v1 import ROOT, read, save, summarize, BACK

OUT = ROOT / "results/n_person43_development_v1"


def aggregate(rows):
    matrix = sum((np.asarray(r["fine13"]["confusion_matrix"]) for r in rows),
                 np.zeros((13, 13), dtype=np.int64))
    return summarize(matrix)


def parent(fine):
    matrix = np.asarray(fine["confusion_matrix"])
    merged = np.zeros((10, 10), dtype=np.int64)
    for i in range(13):
        for j in range(13):
            merged[BACK[i], BACK[j]] += matrix[i, j]
    return summarize(merged)


def ratio(value):
    return "未预测" if value is None else f"{value:.2%}"


def main():
    result = read(OUT / "result.json")
    assert result["completed"] and result["strict_reload_raw_exact"]
    cfg = read(ROOT / "configs/n_person43_development_v1/contract.json")
    baseline = read(ROOT / "results/n_convergence39_v1/metrics.json")
    final = read(OUT / "metrics.json")
    history = read(OUT / "history.json")
    new_ids = set(cfg["added_person_ids"])
    old_rows = [r for r in final["rows"] if r["split"] == "train" and r["id"] not in new_ids]
    new_rows = [r for r in final["rows"] if r["id"] in new_ids]
    groups = {"old39": aggregate(old_rows), "new2": aggregate(new_rows), "seen2": final["by_split"]["seen"]}
    for old, new in [(baseline["by_split"]["train"], groups["old39"]),
                     (baseline["by_split"]["seen"], groups["seen2"])]:
        assert np.array_equal(np.asarray(old["confusion_matrix"]).sum(1),
                              np.asarray(new["confusion_matrix"]).sum(1))
    counts = Counter(json.loads(line)["id"] for line in (OUT / "steps.jsonl").read_text().splitlines())
    assert len(counts) == 41 and set(counts.values()) == {80}
    assert not any(item["id"] in counts for item in cfg["items"] if item["split"] == "seen")
    for sid in ["X12", "X16", "X14"]:
        item = next(x for x in cfg["items"] if x["id"] == sid)
        truth = np.asarray(Image.open(ROOT / item["mask"]))
        pred = np.asarray(Image.open(OUT / f"{sid}.png"))
        valid = truth != 255
        cm = np.bincount(13 * truth[valid].astype(np.int64) + pred[valid], minlength=169).reshape(13, 13)
        expected = next(x for x in final["rows"] if x["id"] == sid)["fine13"]["confusion_matrix"]
        assert np.array_equal(cm, expected)
    comparison = {"baseline39": baseline["by_split"], "current": groups,
                  "parent_seen2_baseline": parent(baseline["by_split"]["seen"]),
                  "parent_seen2_current": parent(groups["seen2"]), "independent_test": 0}
    save(OUT / "comparison.json", comparison)
    save(OUT / "minimal_checks.json", {"approved_labels": 43, "train_images": 41, "updates_each": 80,
         "seen_updates": 0, "same_old39_and_seen_denominators": True,
         "PNG_samples_recounted": ["X12", "X16", "X14"], "extra_model_forwards": 0})
    lines = ["# 人物r2新增监督训练报告", "", "2026-11-05，用户明确批准r2两张（已看过）。",
             "仅批准元数据更新，掩膜与几何未改；原核心草稿不冒充完整标注。43份已审＝41训练＋2已看开发，独立测试0。",
             "", "保持n/960及同一E扩13初态，无额外类权重/增强；固定80轮，每20轮检查，不按开发图选最好轮。",
             "与旧39图80轮相比，新增2图使总更新多160次且乱序改变，不能断言所有变化唯一来自新图内容。",
             f"实际3280更新，{result['real_image_forwards']}次真实前向，构造器dummy另1；耗时{result['elapsed_seconds']:.2f}秒。",
             "", "|同一旧39张训练GT|旧P/R|新增两图后P/R|", "|---|---:|---:|"]
    for cid, name in [(0, "地面"), (3, "台阶"), (4, "路沿"), (6, "人"), (10, "椅子"), (11, "纸箱"), (12, "树木")]:
        old = baseline["by_split"]["train"]["classes"][cid]
        new = groups["old39"]["classes"][cid]
        lines.append(f"|{name}|{ratio(old['precision'])}/{ratio(old['recall'])}|{ratio(new['precision'])}/{ratio(new['recall'])}|")
    lines += ["", "|检查点|训练人体P/R|开发人体P/R|开发台阶召回|", "|---|---:|---:|---:|"]
    for point in history:
        train = point["by_split"]["train"]["classes"][6]
        seen = point["by_split"]["seen"]["classes"][6]
        stairs = point["by_split"]["seen"]["classes"][3]
        lines.append(f"|{point['step']//41}|{ratio(train['precision'])}/{ratio(train['recall'])}|{ratio(seen['precision'])}/{ratio(seen['recall'])}|{ratio(stairs['recall'])}|")
    lines += ["", "新两图训练表现另列："]
    for r in new_rows:
        person = r["fine13"]["classes"][6]
        lines.append(f"- {r['id']}：人体TP/GT={person['TP']}/{person['GT']}，P/R={ratio(person['precision'])}/{ratio(person['recall'])}。")
    lines += ["", "seen2无椅子/纸箱GT，也已反复查看，不用于独立泛化声明。未默认部署。",
              "最小验收：批准源绑定、同分母、训练次数/seen隔离、三图PNG回读，以及程序内保存重载与BN统计检查通过。",
              "", "复现：工程根目录 .venv/Scripts/python.exe app/n_fit_baseline_v1.py --person-r2；已有结果目录拒绝覆盖。",
              "固定合同、实际源码、每步loss及每20轮checkpoint均保留；默认E与庭院用途不改。"]
    (OUT / "人物r2训练报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print({"completed": True, "seen_person": groups["seen2"]["classes"][6],
           "seen_parent_miou": comparison["parent_seen2_current"]["GT_supported_miou"]})


if __name__ == "__main__":
    main()
