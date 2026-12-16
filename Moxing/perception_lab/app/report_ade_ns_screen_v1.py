"""一次n/s筛选的一页结果；只读已有输出，展示成功和退化，不重跑模型。"""
import colorsys
import html
import json
from pathlib import Path
import shutil
import statistics

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from annotation_pilot_v1 import font
from semantic10_metrics_v1 import rasterize_owner, region_mask
from training_gate_v1 import ROOT, read, save, sha
import pretrain_source_R1_v1 as r1

OUT = ROOT / "results/ade_ns_screen_v1"
R1 = ROOT / "results/pretrain_source_R1_v1"
FOCUS = {"X01": "curb_edge", "X04": "road_candidate_error", "X14": "wet_stairs", "X17": "stairs",
         "C03": "stair_railing", "C05": "chair_thin_legs", "C14": "visible_partial_foot", "C17": "small_legs"}


def percent(value):
    return "缺少对应类别" if value is None else f"{value:.2%}"


def count_rate(count, total):
    return f"{count:,}/{total:,}（{count/total:.2%}）"


def performance_summary(role):
    path = OUT / ("performance_"+role+".json")
    if not path.exists():
        return {"completed": False, "error": "未取得性能记录"}
    record = read(path)
    if not record["completed"]:
        return record
    samples = {}
    for sid in ("C05", "X01"):
        rows = [r for r in record["rows"] if r["sample"] == sid and not r["warmup"]]
        assert len(rows) == 5
        samples[sid] = {key: {"median": statistics.median(r[key] for r in rows), "min": min(r[key] for r in rows), "max": max(r[key] for r in rows)}
            for key in ("preprocess_decode_ms", "copy_and_forward_ms", "restore_with_temp_IO_ms", "full_pipeline_ms")}
        samples[sid].update(GPU_peak_allocated_bytes=max(r["GPU_allocated_peak_bytes"] for r in rows),
                            GPU_peak_reserved_bytes=max(r["GPU_reserved_peak_bytes"] for r in rows))
    return {"completed": True, "model": record["model"], "samples": samples, "process_memory": record["process_memory"]}


def images(quality, scope):
    bindings = read(R1 / "input_bindings.json")
    names = read(R1 / "ADE150_model.json")["original_names"]
    palette = np.array([np.array(colorsys.hsv_to_rgb((k*.61803398875)%1, .72, .95))*255 for k in range(150)], np.uint8)
    folder = OUT / "compare"
    folder.mkdir()
    gallery = []
    for sid in scope["samples"]:
        item = next(x for x in bindings if x["id"] == sid)
        raw = np.asarray(Image.open(ROOT / item["files"]["image"]["path"]).convert("RGB")).copy()
        truth = np.asarray(Image.open(ROOT / item["files"]["mask"]["path"])).copy()
        ann = read(ROOT / item["files"]["annotation"]["path"])
        _, owner, ids = rasterize_owner(ann, (truth.shape[1], truth.shape[0]))
        roi = next(x for x in ann["risk_regions"] if x["id"] == FOCUS[sid])
        target = region_mask(roi, (truth.shape[1], truth.shape[0])) & np.isin(owner, [ids.index(k) for k in roi["region_ids"]])
        target &= np.isin(truth, roi["expected_class_ids"]) & (truth != 255)
        y, x = np.where(target)
        margin = max(24, round(max(x.max()-x.min(), y.max()-y.min())*.08))
        box = (max(0, int(x.min())-margin), max(0, int(y.min())-margin), min(raw.shape[1], int(x.max())+margin+1), min(raw.shape[0], int(y.max())+margin+1))
        marked = raw.astype(np.float32)
        marked[target] = marked[target]*.25 + np.array([255, 220, 20])*.75
        parts = [("原图", Image.fromarray(raw)), ("黄色：已有GT可见目标", Image.fromarray(marked.astype(np.uint8)))]
        q = next(x for x in quality["records"] if x["id"] == sid)
        used = set()
        for role, path in (("n", ROOT/q["n_prediction"]), ("s", ROOT/q["prediction"])):
            pred = np.asarray(Image.open(path)).copy()
            used.update(int(k) for k in np.unique(pred))
            overlay = (raw.astype(np.float32)*.3 + palette[pred].astype(np.float32)*.7).astype(np.uint8)
            parts.append((role+"：原ADE150类预测", Image.fromarray(overlay)))
        sheet = Image.new("RGB", (1600, 940), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), sid+" / "+FOCUS[sid]+"：同一原类、颜色、输入与恢复；完整图和GT固定放大", font=font(20), fill="black")
        draw.text((12, 40), "黄=已有GT目标，仅限定诊断分母；n/s使用同一150类色表。类别图例在页面中，curb无对应类。", font=font(16), fill="black")
        for col, (label, part) in enumerate(parts):
            left = col*400
            draw.text((left+8, 74), label, font=font(17), fill="black")
            for top, value, bounds in ((104, part, (388, 430)), (575, part.crop(box), (388, 340))):
                view = ImageOps.contain(value, bounds)
                sheet.paste(view, (left+(400-view.width)//2, top+(bounds[1]-view.height)//2))
        draw.text((12, 546), "按预先已有GT目标放大，只用于显示；不按s预测选裁框或改变分母", font=font(16), fill="black")
        path = folder / (sid+".png")
        sheet.save(path)
        legend = []
        for k in sorted(used):
            color = tuple(int(v) for v in palette[k])
            legend.append(f"<span class='legend'><i style='background:rgb{color}'></i>{k} {html.escape(r1.ADE_ZH[k])} ({html.escape(names[str(k)])})</span>")
        gallery.append({"id": sid, "path": str(path.relative_to(OUT)), "sha256": sha(path), "focus": FOCUS[sid],
            "target_pixels": int(target.sum()), "display_crop": list(box), "legend_html": "".join(legend)})
    return gallery


def main():
    scope = read(OUT / "metric_scope.json")
    diagnostic = read(OUT / "diagnostic.json")
    quality = read(OUT / "quality_result.json")
    assert quality["completed"] and diagnostic["scope_sha256"] == sha(OUT / "metric_scope.json")
    assert not (OUT / "summary.json").exists()
    perf = {role: performance_summary(role) for role in ("n", "s")}
    ninfo = read(R1 / "ADE150_model.json")
    sinfo = read(OUT / "s_model.json")
    assert ninfo["original_names"] == sinfo["native_names"]
    for info in (ninfo, sinfo):
        assert sha(ROOT / info["path"]) == info["sha256"]
    primary, comparison = [], []
    for spec in scope["ROI_rows"]:
        n = next(x for x in diagnostic["rows"] if x["model"] == "n" and x["sample"] == spec["sample"] and x["ROI"] == spec["ROI"])
        s = next(x for x in diagnostic["rows"] if x["model"] == "s" and x["sample"] == spec["sample"] and x["ROI"] == spec["ROI"])
        assert n["target_pixels"] == s["target_pixels"]
        row = {"sample": spec["sample"], "ROI": spec["ROI"], "ADE_expected_ids": spec["ADE_expected_ids"],
               "GT_target": n["target_pixels"], "kind": spec["kind"], "n": n, "s": s}
        comparison.append(row)
        if spec["primary"]:
            primary.append(row)
    gallery = images(quality, scope)
    conclusion = ("s未在本轮固定目标上持续改善：两处椅脚提升、一处栏杆退化、局部足部仍零覆盖。"
                  "本轮证据不支持仅为解决这些错误直接把n替换为s；若优先轻量，建议保留n作为当前研发基线，"
                  "同时保留s的局部收益供用户取舍。最终模型由用户决定，本次不作部署定案。")
    perf_rows = []
    for role in ("n", "s"):
        if not perf[role]["completed"]:
            continue
        for sid, values in perf[role]["samples"].items():
            perf_rows.append({"model": role, "sample": sid, **values})
    summary = {"question": "同源ADE150的s是否持续改善八张已看开发图的关键错误且成本可接受", "conclusion": conclusion,
        "primary": primary, "limited_ROI_comparison": comparison, "models": {"n": {"parameters": ninfo["parameter_count_unfused"], "bytes": (ROOT/ninfo["path"]).stat().st_size, "sha256": ninfo["sha256"]},
        "s": {"parameters": sinfo["parameter_count_unfused"], "bytes": sinfo["bytes"], "sha256": sinfo["sha256"]}},
        "performance": perf, "quality_source_reuse": "n eight predictions reused from R1; s exactly8 forwards",
        "performance_forward_counts": {"n": 14, "s": 14}, "no_training_or_export": True, "default_unchanged": True, "board_tested": False,
        "metric_scope_sha256": sha(OUT / "metric_scope.json"), "curb_class_gap": True, "full150_to10_miou": False,
        "limits": ["仅8张已看开发图，无独立泛化结论", "floor/sidewalk/path与GT0不完全等价，不代表可通行", "集合覆盖不是全图细类precision或实例漏检率",
                   "短测每尺寸2热身+5计时，未隔离背景负载；restore含150类临时I/O，不是最终13类或盒端时延"]}
    save(OUT / "summary.json", summary)
    primary_md = "\n".join(f"| {r['sample']}/{r['ROI']} | {r['GT_target']:,} | {r['n']['covered_pixels']:,} ({percent(r['n']['target_set_coverage'])}) | {r['s']['covered_pixels']:,} ({percent(r['s']['target_set_coverage'])}) |" for r in primary)
    timing_md = "\n".join(f"| {r['model']}/{r['sample']} | {r['preprocess_decode_ms']['median']:.2f} | {r['copy_and_forward_ms']['median']:.2f} | {r['restore_with_temp_IO_ms']['median']:.2f} | {r['full_pipeline_ms']['median']:.2f} ({r['full_pipeline_ms']['min']:.2f}～{r['full_pipeline_ms']['max']:.2f}) | {r['GPU_peak_allocated_bytes']/2**20:.2f}/{r['GPU_peak_reserved_bytes']/2**20:.2f} |" for r in perf_rows)
    md = f"""# ADE n/s一次性筛选

{conclusion}

固定8张X01/X04/X14/X17/C03/C05/C14/C17，原ADE150类别完全相同；同长边960、FP32、batch1、RGB/255、全视场补边及R1完整多通道恢复。n质量预测全部复用，s新增8次质量前向；在看s之前冻结metric_scope.json，未按预测改集合/分母或删坏图。

| 重点目标 | 共同GT分母 | n目标集合覆盖 | s目标集合覆盖 |
| --- | ---: | ---: | ---: |
{primary_md}

补充限定诊断：C03台阶覆盖9.90%→52.63%；X17台阶97.90%→94.83%；X14湿台阶两者均0。X04道路ROI的road6覆盖100%→85.51%，s另有14.49%误作明确地面集合。全部15处ROI含分子、明确地面{{3,11,52}}/road{{6}}比例和类别缺口见summary.json/diagnostic.json，不拼150→10总mIoU。curb无专门对应类别，两处路沿coverage为null。原GT0与ADE地板/人行道/路径定义不同，不能把其集合覆盖直接当通行准确率。已有GT0上的椅子/人/台阶类冲突仅在有效GT范围报告，不是全图细类precision。

n/s参数量：{ninfo['parameter_count_unfused']:,}/{sinfo['parameter_count_unfused']:,}；原权重实际bytes：{(ROOT/ninfo['path']).stat().st_size:,}/{sinfo['bytes']:,}。s官方v8.4.0资产SHA={sinfo['sha256']}，本地8.4.194直接加载150类。许可范围沿用R1个人项目研发记录，最终商业用途未定。

## 规定的短测（毫秒，中位数；完整流程另列范围）

| 模型/图 | 解码预处理 | 复制＋前向 | 恢复含临时I/O | 完整流程median（min～max） | GPU allocated/reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
{timing_md}

模型各独立进程依次测，每尺寸2热身＋5计时，常驻模型、CUDA同步。完整流程包含读图、预处理、H2D/forward/D2H和原图150类恢复，PNG编码与页面生成不在计时内。恢复包含memmap临时写入/flush/unlink；其耗时占大头，完整流程里s偶尔更快不能解释为网络更快，也不能当最终13类部署或盒端成绩。只报告5个小样本及原始数据，不给P95/SLA结论。

n/s实际Python进程峰RSS：{perf['n'].get('process_memory',{}).get('peak_rss_bytes')}/{perf['s'].get('process_memory',{}).get('peak_rss_bytes')} bytes；均从实际PID内部采集，非整机总内存。没有终止用户进程。PC增量成本和最终计算盒可接受性分开，未做板端/整机验证。

本次已停止，不追加训练、导出、更多模型或重复测试，默认不变。原始数据：quality_result.json、diagnostic.json、performance_n/s.json；源文件、输入/权重/输出SHA保留。本页[index.html](index.html)含共用色表的完整图、固定GT放大和中文图例。
"""
    (OUT / "筛选结果.md").write_text(md, encoding="utf-8")
    primary_html = "".join(f"<tr><td>{r['sample']}/{r['ROI']}</td><td>{r['GT_target']:,}</td><td>{count_rate(r['n']['covered_pixels'],r['GT_target'])}</td><td>{count_rate(r['s']['covered_pixels'],r['GT_target'])}</td></tr>" for r in primary)
    all_rows = "".join(f"<tr><td>{r['sample']}/{r['ROI']}</td><td>{r['ADE_expected_ids']}</td><td>{r['GT_target']:,}</td><td>{percent(r['n']['target_set_coverage'])}→{percent(r['s']['target_set_coverage'])}</td><td>{r['n']['explicit_ground_pixels']:,}→{r['s']['explicit_ground_pixels']:,}</td><td>{r['n']['road_pixels']:,}→{r['s']['road_pixels']:,}</td><td>{r['kind']}</td></tr>" for r in comparison)
    timing_html = "".join(f"<tr><td>{r['model']}/{r['sample']}</td><td>{r['preprocess_decode_ms']['median']:.2f}</td><td>{r['copy_and_forward_ms']['median']:.2f}</td><td>{r['restore_with_temp_IO_ms']['median']:.2f}</td><td>{r['full_pipeline_ms']['median']:.2f} ({r['full_pipeline_ms']['min']:.2f}～{r['full_pipeline_ms']['max']:.2f})</td><td>{r['GPU_peak_allocated_bytes']/2**20:.2f}/{r['GPU_peak_reserved_bytes']/2**20:.2f}</td></tr>" for r in perf_rows)
    gallery_html = "".join(f"<h3>{g['id']} / {g['focus']}</h3><img loading='lazy' src='{g['path']}'><details><summary>n/s共同原类中文图例</summary>{g['legend_html']}</details>" for g in gallery)
    page = f"""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>ADE n/s一次筛选</title><style>body{{max-width:1600px;margin:28px auto;padding:0 18px;font:16px/1.7 system-ui;color:#172033;background:#f8fafc}}.note{{background:#fff1f2;border-left:6px solid #d97706;padding:18px}}img{{max-width:100%;border:1px solid #cbd5e1}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{border:1px solid #cbd5e1;padding:7px;text-align:left}}.scroll{{overflow:auto}}.legend{{display:inline-block;margin:4px 12px 4px 0}}.legend i{{display:inline-block;width:18px;height:18px;vertical-align:middle;margin-right:5px;border:1px solid #475569}}a{{color:#0369a1}}details{{margin:14px 0}}</style>
<h1>ADE20K同源n/s：一次筛选结果</h1><p class='note'>{html.escape(conclusion)}</p><p>只看固定8张已看开发图，不是独立评测。相同150原类、长边960、FP32、batch1；n质量结果直接复用R1，s只跑8图。没有训练、导出或更换默认。</p>
<p><a href='筛选结果.md'>简短中文结果</a> · <a href='summary.json'>汇总JSON</a> · <a href='metric_scope.json'>s前冻结范围</a> · <a href='diagnostic.json'>全部ROI分子/分母</a></p><h2>预先冻结的四个重点目标</h2><div class='scroll'><table><tr><th>目标</th><th>共同GT</th><th>n覆盖</th><th>s覆盖</th></tr>{primary_html}</table></div>
<p>椅脚有提升，栏杆集合覆盖退化，局部足部仍未命中。不能只看“误地面减少”就当成目标类别正确；缺少curb类则直接保留缺口。</p><details><summary>全部15处限定ROI：覆盖、明确地面、road及定义差异</summary><p>明确地面={{3,11,52}}、road={{6}}；对象ROI中视作误分，ground/road自身目标不把同集合命中称错误。GT0定义不同，不代表可通行。表中地面/road均列原分子，共同分母在GT列。</p><div class='scroll'><table><tr><th>ROI</th><th>冻结ADE集合</th><th>GT分母</th><th>覆盖 n→s</th><th>地面像素 n→s</th><th>road像素 n→s</th><th>边界</th></tr>{all_rows}</table></div><a href='diagnostic.json'>有效GT0/1范围内的限定冲突计数也在原始诊断JSON中，非全图细类精度</a></details>
<h2>PC短测与成本</h2><p>参数：n={ninfo['parameter_count_unfused']:,}，s={sinfo['parameter_count_unfused']:,}；权重：{(ROOT/ninfo['path']).stat().st_size:,}/{sinfo['bytes']:,} bytes。每模型独立进程、每尺寸2热身+5计时；以下均ms中位数，完整流程附范围。</p><div class='scroll'><table><tr><th>模型/图</th><th>解码预处理</th><th>复制+forward</th><th>恢复含临时I/O</th><th>完整median(min～max)</th><th>GPU allocated/reserved MiB</th></tr>{timing_html}</table></div><p class='note'>150类原图恢复含memmap临时I/O，主导了完整耗时。不能据此宣称s网络更快，不能当13类部署、目标板或整机延迟。小样本短测，背景负载未隔离。</p>
<h2>完整图与固定GT放大：成功、退化都保留</h2>{gallery_html}<p>floor/path/sidewalk不代表可通行，box不证明纸箱材质。没有150→10总mIoU、全图细类precision或实例漏检率。最终模型由用户决定；本轮已停止。</p></html>"""
    (OUT / "index.html").write_text(page, encoding="utf-8")
    save(OUT / "display_manifest.json", [{k: v for k, v in row.items() if k != "legend_html"} for row in gallery])
    for source in (Path(__file__), ROOT / "app/ade_ns_screen_v1.py"):
        shutil.copyfile(source, OUT / (source.stem+"_"+sha(source)[:16]+".py"))
    print(json.dumps({"entry": str(OUT / "index.html"), "one_shot_screen_completed": True, "new_report_forward_calls": 0,
                      "primary_result": "2 improved / 1 degraded / 1 tied at zero", "no_training_or_export": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
