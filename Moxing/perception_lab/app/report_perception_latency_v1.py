"""10.6一页交付：原基线只读复用，保留像素差、冷次退化与实际存档成本。"""
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
import cv2
from runtime import ROOT, imwrite
from training_gate_v1 import read, save, sha

OUT = ROOT / "results/perception_latency_v1"


def pct_stats(values):
    return {"p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)), "max": max(values)}


def main():
    selection = read(OUT / "selection.json")
    comparison = read(OUT / "gpu_comparison.json")
    contract = read(ROOT / "configs/perception_latency_v1/contract.json")
    results = []
    for base in contract["old_baseline"]:
        sid = base["id"]
        assert sha(ROOT/base["summary_path"]) == base["summary_sha256"]
        assert sha(ROOT/base["frames_path"]) == base["frames_sha256"]
        old = read(ROOT/base["summary_path"])
        new = read(OUT/("video_"+sid)/"summary.json")
        old_rows = [json.loads(x) for x in (ROOT/base["frames_path"]).read_text().splitlines()]
        old_total = pct_stats([r["pipeline_ms"]+r["save_protocol_ms"] for r in old_rows])
        folder = OUT/("video_"+sid)
        records = [json.loads(x) for x in (folder/"perception_results.jsonl").read_text().splitlines()]
        sampled = [r for r in records if r["mask"]["diagnostics_collected"]]
        assert len(sampled) == new["diagnostics_saved_masks"]
        assert all(b["completed_monotonic_ns"]-a["completed_monotonic_ns"] >= 1_000_000_000 for a,b in zip(sampled,sampled[1:]))
        for r in records:
            mask = r["mask"]
            if mask["diagnostics_collected"]:
                assert sha(folder/mask["path"]) == mask["file_sha256"]
            else:
                assert mask["storage"] == "memory_only" and all(mask[k] is None for k in ("path","file_sha256","array_sha256","present_class_ids"))
        source = folder/"processed.mp4"
        cap = cv2.VideoCapture(str(source))
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        preview = folder/"preview_8s.mp4"
        command = [shutil.which("ffmpeg"), "-v", "error", "-i", str(source), "-an", "-vf", f"setpts={8/(count/fps):.12g}*PTS",
                   "-r", "12", "-t", "8", "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart", str(preview)]
        if preview.exists():
            raise RuntimeError("已有预览，不重复转码")
        subprocess.run(command, check=True, capture_output=True)
        save(folder/"preview_note.json", {"kind":"uniform_processed_frame_preview_not_realtime","command":command,
            "new_model_forwards":0,"raw_processed_duration_s":count/fps,"source_pts":new["source_pts_range_processed"]})
        cap = cv2.VideoCapture(str(preview));cap.set(cv2.CAP_PROP_POS_MSEC,4000);ok,image=cap.read();cap.release();assert ok
        imwrite(folder/"poster.jpg",image)
        results.append({"id":sid,"old":old,"new":new,"old_pipeline_plus_save":old_total,
            "sampled_masks":len(sampled),"memory_only_results":len(records)-len(sampled),
            "short_speed_screen_pass":new["fresh_results_per_second"]>=10 and new["latency"]["pipeline_plus_save_ms"]["p95"]<=200})
    save(OUT/"summary.json", {"selection":selection,"videos":results,"quality_accepted":False,"default_model_changed":False,
        "cold_regression_preserved":True,"model_timing_boundary_changed_for_D2H":True,"no_video_pixelwise_pairing":True,
        "old_baseline_not_rerun":True,"video_runs_each":1,"warmup_old_and_new":0,"no_training_export_or_board_test":True})
    lines=[]
    for r in results:
        o,n=r["old"],r["new"]
        lines.append(f"|{r['id']}|{o['fresh_results_per_second']:.2f}→{n['fresh_results_per_second']:.2f}|{o['latency']['postprocess_ms']['p50']:.2f}→{n['latency']['postprocess_ms']['p50']:.2f}|{o['latency']['save_protocol_ms']['p50']:.2f}→{n['latency']['save_protocol_ms']['p50']:.2f}|{r['old_pipeline_plus_save']['p50']:.2f}/{r['old_pipeline_plus_save']['p95']:.2f}→{n['latency']['pipeline_plus_save_ms']['p50']:.2f}/{n['latency']['pipeline_plus_save_ms']['p95']:.2f}|{o['first_result_timing']['pipeline_ms']:.2f}→{n['first_result_timing']['pipeline_ms']:.2f}|{o['processed']}→{n['processed']}/{r['sampled_masks']}|")
    table="|段|未过期结果/秒|恢复P50 ms|存档协议P50 ms|pipeline+save P50/P95 ms|冷首结果 ms|处理帧→新帧/存档数|\n|---|---|---|---|---|---|---|\n"+"\n".join(lines)
    text=f"""# e10-dev时延优化结果

采用抽样诊断＋唯一CUDA连续恢复候选，原E/FP32/960/十类/原图坐标和300ms展示规则不变。两段各一次、0预热，与旧基线0预热对齐。本机短片达到此次≥10未过期更新/秒和P95≤200ms的速度初筛；不是持续保证、质量或安全验收，也不是CM5成绩。

{table}

首结果明显退化到1.58/1.21秒，各有一帧计算过期并隐藏。八图第一张CUDA恢复冷次1583.58ms，不剔除或复测；恢复中位{selection['opencv_restore_median_ms']:.2f}→{selection['cuda_restore_median_ms']:.2f}ms，降低{selection['restore_median_speedup']:.2%}，满足预设20%工程门槛。不能把model_ms中D2H搬运边界改变说成神经网络提速，前向+恢复合计及全流程另列。

八图均最终连续logits allclose(rtol1e-3,atol1e-4)，7图mask无差，C14原图(y,x)=(1015,710)一像素从5变0，其GT为0；全图/有效区变化比、类/全部ROI的新增误0/正确减少/误0增加预算与ground P/R下降门槛均通过。门槛在前向前冻结，仅工程启发式。完整CM、ROI分母与差异NPZ在eight_image和gpu_comparison.json，不能称逐像素全等或质量改善。

首个成功结果及此后至少间隔1秒存档，时钟是本run completed_monotonic_ns；非采样帧仍有真实在线mask/ID/尺寸检查，JSON标memory_only且path/文件SHA/数组SHA/类别集为null，不复用旧证据。原full/OpenCV模式仍可显式使用。新视频因丢帧列表不同，不与旧视频作同帧像素对照。

预览为已处理帧等间隔放慢/重复到约8秒，不是真实逐帧调度。旧基线、冷次、原始processed.mp4均保留。显示绘制/编码、新结果/秒、解码、恢复、存档、RSS与Torch allocated/reserved分开见各summary。新GPU恢复增加了显存占用，不能用PC CUDA路径外推CM5。

使用README新显式命令：--profile e10-dev --precision fp32 --diagnostics sampled --postprocess cuda --warmup-frames 0。旧默认模型不换；四张13类语义已批准但完整训练未准入。没有新训练/安装/导出/相机/麦克风/板端操作。本轮不追加优化或视频。
"""
    (OUT/"优化结果.md").write_text(text,encoding="utf-8")
    eight="".join(f"<tr><td>{r['id']}</td><td>{r['numeric_allclose']}</td><td>{r['different_pixels_full']}/{r['full_pixels']}</td><td>{r['different_pixels_valid']}/{r['valid_GT_pixels']}</td><td>{r['reference_restore_ms_including_D2H']:.2f}</td><td>{r['cuda_restore_ms_including_mask_D2H']:.2f}</td><td>{r['all_image_gates_passed']}</td></tr>" for r in comparison['images'])
    html_rows="".join(f"<tr><td>{r['id']}</td><td>{r['old']['fresh_results_per_second']:.2f}→{r['new']['fresh_results_per_second']:.2f}</td><td>{r['old']['latency']['postprocess_ms']['p50']:.2f}→{r['new']['latency']['postprocess_ms']['p50']:.2f}</td><td>{r['old']['latency']['save_protocol_ms']['p50']:.2f}→{r['new']['latency']['save_protocol_ms']['p50']:.2f}</td><td>{r['new']['latency']['pipeline_plus_save_ms']['p50']:.2f}/{r['new']['latency']['pipeline_plus_save_ms']['p95']:.2f}</td><td>{r['old']['first_result_timing']['pipeline_ms']:.2f}→{r['new']['first_result_timing']['pipeline_ms']:.2f}</td></tr>" for r in results)
    videos="".join(f"<h3>{r['id']}</h3><p>等间隔抽样预览，非真实逐帧调度。处理{r['new']['processed']}帧、保存诊断{r['sampled_masks']}份、内存结果{r['memory_only_results']}份；输入丢弃{r['new']['stats']['dropped_input']}、显示丢弃{r['new']['stats']['dropped_display']}、计算过期{r['new']['stats']['expired']}、显示隐藏{r['new']['display_overlays_hidden']}，错误{len(r['new']['errors'])}。</p><video controls preload='metadata' poster='video_{r['id']}/poster.jpg' src='video_{r['id']}/preview_8s.mp4'></video><p><a href='video_{r['id']}/summary.json'>含绘制/编码/资源的完整摘要</a> · <a href='video_{r['id']}/perception_results.jsonl'>逐帧协议</a> · <a href='video_{r['id']}/processed.mp4'>原始处理帧快放</a></p>" for r in results)
    page=f"""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>e10-dev时延优化</title><style>body{{max-width:1450px;margin:28px auto;padding:0 18px;font:16px/1.7 system-ui;color:#172033;background:#f8fafc}}.warning{{padding:18px;background:#fff1f2;border-left:6px solid #d97706}}table{{border-collapse:collapse;background:white;width:100%}}td,th{{padding:7px;border:1px solid #cbd5e1;text-align:left}}.scroll{{overflow:auto}}video{{max-width:100%;max-height:720px;background:#111}}a{{color:#0369a1}}</style><h1>e10-dev：抽样诊断＋CUDA连续恢复</h1><p class='warning'>本机两段短片未过期结果约20.49/21.11次每秒；含存档P95约50.08/47.92ms。<b>冷首结果反而慢到1.58/1.21秒，过期隐藏；C14存在一像素真实差异。</b>这是本次工程速度初筛，质量仍未验收，不能作安全、持续时延或CM5保证。</p><p><a href='优化结果.md'>简短结果</a> · <a href='summary.json'>前后全部指标</a> · <a href='selection.json'>采用决定</a> · <a href='gpu_comparison.json'>八图数值/CM/全部ROI</a> · <a href='../../configs/perception_latency_v1/contract.json'>冻结门槛</a> · <a href='../perception_candidate_v1/index.html'>旧基线入口</a> · <a href='../semantic13_annotation_pilot_v1/review.html'>四图新语义已批准</a></p><h2>相同文件时段，各一次；旧基线不重跑</h2><div class='scroll'><table><tr><th>段</th><th>未过期结果/秒</th><th>恢复P50 ms</th><th>存档协议P50 ms</th><th>新pipeline+save P50/P95</th><th>冷首结果旧→新 ms</th></tr>{html_rows}</table></div><p>旧/新预热均0。model_ms搬运计时边界不同，不据此宣称网络本身提速；组合forward_restore_ms、pipeline+save及显示/编码均另存。新增GPU显存开销见summary，不能移植成CM5结论。</p><h2>唯一CUDA候选的八图门槛</h2><p>最终连续logits allclose、各图变化比≤0.1%、各类和ROI预算max(1,floor(.001*N))、ground P/R下降≤0.1个百分点，全部通过；这些只是预先固定的工程启发式。恢复中位105.90→27.70ms，降低73.84%。首图冷次CUDA恢复1583.58ms保留，没有剔除或重试。</p><div class='scroll'><table><tr><th>图</th><th>allclose</th><th>全图差/分母</th><th>有效区差/分母</th><th>参考恢复ms</th><th>CUDA恢复ms</th><th>全部门槛</th></tr>{eight}</table></div><p>C14原图(1015,710)：参考5→候选0，GT=0，完整差异在NPZ。没有把低分辨率类别图nearest放大，没有分组插值、裁画面或改变模型。每图只有一次共享E前向，额外全logits复制不计入生产恢复时间。</p><h2>实际处理预览</h2>{videos}<h2>保留边界</h2><p>每帧仍在内存生成原图mask；只有首成功及此后每秒至多一份存PNG/SHA/类别集，非采样字段null/memory_only。300ms规则、VFR decoder媒体时间与曝光null不变；深度/距离/通行仍不可用。四张新语义通过不代表完整训练准入，纸箱仍缺。CM5只读准备由主控独立记录，本执行未接板，本轮无训练/导出/更多模型或算法。</p></html>"""
    (OUT/"index.html").write_text(page,encoding="utf-8")
    print(json.dumps({"latency_delivery_complete":True,"entry":str(OUT/"index.html"),"new_model_forwards_in_report":0},ensure_ascii=False))


if __name__ == "__main__":
    main()
