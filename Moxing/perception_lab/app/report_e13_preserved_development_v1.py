"""复算E保留初始化结果，并与E、上一轮fresh十三类按相同监督比较。"""

import hashlib
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image

from semantic13_expansion_v1 import panel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/e13_preserved_development_v1"
CFG = ROOT / "configs/e13_preserved_development_v1"
FRESH = ROOT / "results/semantic13_development_v1"
BACK = np.arange(256, dtype=np.uint8)
BACK[10], BACK[11], BACK[12] = 5, 5, 8
GROUPS = {"old_train26": "旧26张训练图", "new_train4": "新4张局部训练图", "seen_dev2": "已看开发留出2张"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(value):
    return "未覆盖" if value is None else f"{value:.2%}"


def main():
    config, result = read(CFG / "contract.json"), read(OUT / "result.json")
    assert result["completed"] and result["optimizer_steps"] == 600
    sources = {
        "E": read(ROOT / config["E_reference_metrics"]["path"]),
        "fresh13": read(FRESH / "last20/metrics.json"),
        "preserved13": read(OUT / "last20/metrics.json"),
    }
    original = read(ROOT / config["previous_fresh_contract"]["path"])
    assert sha(ROOT / config["previous_fresh_contract"]["path"]) == config["previous_fresh_contract"]["sha256"]
    assert config["items"] == original["items"]
    # 旧基线已完成PNG独立重计；这次只重计新产生的起始/末轮输出。
    for phase in ["initial13", "last20"]:
        stored = read(OUT / phase / "metrics.json")
        matrices = {g: np.zeros((13, 13), np.int64) for g in GROUPS}
        parents = {g: np.zeros((10, 10), np.int64) for g in GROUPS}
        for item in config["items"]:
            gt = np.asarray(Image.open(ROOT / item["mask"]))
            p = OUT / phase / f"{item['id']}.png"
            pred = np.asarray(Image.open(p))
            assert pred.dtype == np.uint8 and pred.shape == gt.shape and set(np.unique(pred)) <= set(range(13))
            expected = next(x for x in stored["images"] if x["id"] == item["id"])
            assert sha(p) == expected["prediction_sha256"]
            valid = gt != 255
            matrices[item["group"]] += np.bincount(13 * gt[valid].astype(np.int64) + pred[valid], minlength=169).reshape(13, 13)
            parents[item["group"]] += np.bincount(10 * BACK[gt][valid].astype(np.int64) + BACK[pred][valid], minlength=100).reshape(10, 10)
        for group in GROUPS:
            assert np.array_equal(matrices[group], stored["groups"][group]["fine13"]["confusion_matrix"])
            assert np.array_equal(parents[group], stored["groups"][group]["parent10"]["confusion_matrix"])
            if phase == "initial13":
                assert np.array_equal(parents[group], sources["E"]["groups"][group]["parent10"]["confusion_matrix"])
    rows = [json.loads(x) for x in (OUT / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    previous = [json.loads(x) for x in (FRESH / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(previous) == 600
    assert all(all(a[k] == b[k] for k in ["step", "epoch", "id", "phase", "valid_pixels", "training_mask_sha256"])
               for a, b in zip(rows, previous))
    assert sum(x["phase"] == "output_warmup" for x in rows) == 60
    assert sha(ROOT / result["checkpoint"]) == result["checkpoint_sha256"]
    assert sha(ROOT / config["E_baseline"]["checkpoint"]) == config["E_baseline"]["sha256"]
    assert sha(ROOT / config["protected_sources"]["path"]) == config["protected_sources"]["sha256"]
    comparisons = {g: {name: metrics["groups"][g] for name, metrics in sources.items()} for g in GROUPS}
    screens = {}
    for name, metrics in sources.items():
        risks = [r for image in metrics["images"] for r in image["risks"]
                 if r["risk_type"] in {"thin_pole", "thin_support", "railing"} and r["target_pixels"]]
        screens[name] = {"nonempty_ROIs": len(risks),
                         "below_half_parent_coverage": sum(r["parent_correct"] / r["target_pixels"] < .5 for r in risks),
                         "target_pixels": sum(r["target_pixels"] for r in risks),
                         "parent_correct_pixels": sum(r["parent_correct"] for r in risks)}
    save(OUT / "comparison.json", {"groups": comparisons, "ROI_screen": screens,
         "scope": "同一GT有效像素；新4仅局部训练拟合，独立测试0。继承E额外520步历史，不是同总训练量因果比较。"})
    save(OUT / "root_checks.json", {"passed": True, "scope": "工程一致性复核，不是质量验收",
         "new64_prediction_masks_recounted": True, "initial_all32_parent_CM_equals_E": True,
         "same_600_step_order_GT_and_phase": True, "checkpoint_hash_verified": True,
         "E_and_protected_sources_unchanged": True, "new_optimizer_steps": 0, "new_model_forwards": 0})
    schema = read(ROOT / "data/semantic13_expansion_v1/label_schema_draft.json")
    lut = np.full((256, 3), 145, np.uint8)
    for row in schema["classes"]:
        lut[row["id"]] = row["rgb"]
    review = OUT / "review"
    review.mkdir(exist_ok=True)
    cards = []
    for sid in ["N04A01", "N04A02", "N04A03", "N04A04", "C05", "X01", "X14", "X17"]:
        item = next(x for x in config["items"] if x["id"] == sid)
        work = Image.open(ROOT / item["image"]).convert("RGB")
        rgb, truth = np.asarray(work), np.asarray(Image.open(ROOT / item["mask"]))
        masks = [truth, np.asarray(Image.open(FRESH / "E_parent_reference" / f"{sid}.png")),
                 np.asarray(Image.open(FRESH / "last20" / f"{sid}.png")),
                 np.asarray(Image.open(OUT / "last20" / f"{sid}.png"))]
        alpha = np.where(truth == 255, .08, .45)[..., None]
        views = [work] + [Image.fromarray((rgb * (1-alpha) + lut[m] * alpha).astype(np.uint8)) for m in masks]
        panel(views, [sid+"原图", "已审有效标签", "E旧十类", "上轮fresh十三类", "本轮保留E十三类"], review / f"{sid}.jpg", 290)
        cards.append(f"<h3>{sid}</h3><img loading='lazy' src='review/{sid}.jpg'>")
    table = []
    for group, title in GROUPS.items():
        for name, label in [("E", "E旧十类"), ("fresh13", "上轮fresh13"), ("preserved13", "本轮保留E13")]:
            m = comparisons[group][name]["parent10"]
            table.append(f"<tr><td>{title}</td><td>{label}</td><td>{pct(m['GT_supported_miou'])}</td>"
                         f"<td>{pct(m['ground_precision'])}</td><td>{pct(m['road_to_ground']['fraction'])}</td>"
                         f"<td>{pct(m['stairs_to_ground']['fraction'])}</td><td>{pct(m['classes'][4]['recall'])}</td>"
                         f"<td>{pct(m['classes'][6]['recall'])}</td></tr>")
    fine = []
    for group, title in GROUPS.items():
        for cid in [4, 6, 10, 11, 12]:
            c = comparisons[group]["preserved13"]["fine13"]["classes"][cid]
            fine.append(f"<tr><td>{title}</td><td>{html.escape(config['names'][str(cid)])}</td><td>{c['TP']:,}/{c['GT']:,}</td>"
                        f"<td>{pct(c['recall'])}</td><td>{c['FP']:,}</td><td>{pct(c['iou'])}</td></tr>")
    page = """<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>保留E初始化十三类训练对照</title><style>body{max-width:2300px;margin:24px auto;padding:0 18px;font:17px/1.7 system-ui;background:#f4f6f9;color:#172033}table{border-collapse:collapse;background:white}td,th{border:1px solid #ccd4df;padding:9px}img{max-width:100%}.note{background:#fff0cc;padding:16px}</style><h1>保留E能力后训练十三类：单候选对照</h1><p class='note'>30张训练＋已看开发留出2，独立测试0。新4张局部监督，纸箱同一布置两视角；灰色不评分，不宣称整图误报已受控。庭院6段保持保护，默认E未改变。初始化继承E既往520步，再更新600步；不能与fresh600称相同总训练量。</p>"""
    page += f"<p>全部32图训练前父类硬分类与E逐像素一致；本轮实际20轮600步、{result['elapsed_seconds']:.1f}秒，前60步热身后540步全网。与上轮600步数据、顺序、GT和阶段逐项相同。新模型前向{result['new_model_forwards']}次，E输出32份全部复用，E新增前向0。</p>"
    page += "<h2>同一GT、回并十类比较</h2><table><tr><th>范围</th><th>模型</th><th>GT支持类mIoU</th><th>地面精确率</th><th>车道→地面</th><th>台阶→地面</th><th>路沿召回</th><th>人召回</th></tr>" + "".join(table) + "</table>"
    page += "<h2>本轮十三类关键分母</h2><table><tr><th>范围</th><th>类别</th><th>TP/GT像素</th><th>召回</th><th>FP像素</th><th>IoU</th></tr>" + "".join(fine) + "</table><p>留出无纸箱GT，召回未覆盖但FP仍报告；训练纸箱高分不替代陌生实例验证。</p><h2>实际例图</h2>" + "".join(cards)
    page += "<p><a href='comparison.json'>完整统计与ROI分母</a> · <a href='root_checks.json'>PNG独立重计</a> · <a href='initial_parent_gate.json'>全32图初始化门槛</a> · <a href='result.json'>运行记录</a> · <a href='../../configs/e13_preserved_development_v1/contract.json'>固定配置</a></p></html>"
    (OUT / "index.html").write_text(page, encoding="utf-8")
    compact = {}
    for group in GROUPS:
        compact[group] = {}
        for name in sources:
            m = comparisons[group][name]["parent10"]
            c = None if name == "E" else comparisons[group][name]["fine13"]["classes"][11]
            compact[group][name] = {"parent_miou": m["GT_supported_miou"], "ground_precision": m["ground_precision"],
                                    "road_to_ground": m["road_to_ground"]["fraction"],
                                    "stairs_to_ground": m["stairs_to_ground"]["fraction"],
                                    "paper_box_recall": c["recall"] if c else None,
                                    "paper_box_FP": c["FP"] if c else None}
    print(json.dumps({"groups": compact, "ROI_screen": screens, "checks_passed": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
