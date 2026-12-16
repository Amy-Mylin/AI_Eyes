"""候选单页交付：只汇总现有烟测、转码预览并链接主控试标，不再模型前向。"""
import html
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from runtime import ROOT, imwrite
from training_gate_v1 import read, save, sha

OUT = ROOT / "results/perception_candidate_v1"


def probe(path):
    command = [shutil.which("ffprobe"), "-v", "error", "-show_entries",
               "format=duration:stream=codec_name,width,height,avg_frame_rate,nb_frames", "-of", "json", str(path)]
    return json.loads(subprocess.check_output(command, text=True, encoding="utf-8"))


def main():
    rows = []
    for sid in ("V002", "V009"):
        folder = OUT / ("video_"+sid)
        summary = read(folder / "summary.json")
        assert not summary["errors"] and summary["processed"] > 0
        raw = folder / "processed.mp4"
        original = probe(raw)
        duration = float(original["format"]["duration"])
        target = folder / "preview_8s.mp4"
        if target.exists():
            raise RuntimeError("已有8秒预览，不覆盖或重复转码")
        # 只把已保存处理帧放慢并重复到8秒，绝不重跑模型或伪作真实逐帧调度。
        command = [shutil.which("ffmpeg"), "-v", "error", "-i", str(raw), "-an", "-vf", f"setpts={8/duration:.12g}*PTS",
                   "-r", "12", "-t", "8", "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
                   "-threads", "2", "-movflags", "+faststart", str(target)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        info = probe(target)
        cap = cv2.VideoCapture(str(target))
        cap.set(cv2.CAP_PROP_POS_MSEC, 4000)
        ok, frame = cap.read()
        cap.release()
        assert ok
        imwrite(folder / "preview_poster.jpg", frame)
        display = [json.loads(x) for x in (folder / "display.jsonl").read_text().splitlines()]
        definite_hidden = sum(x["display_age_ms"] > 300 for x in display)
        uncertain_hidden = sum(x["display_age_ms"] <= 300 < x["display_age_ms"]+x["display_record_ms"] for x in display)
        metadata = {"kind": "uniform_processed_frame_preview_not_realtime", "new_model_forwards": 0,
            "source_processed_video": {"path": "processed.mp4", "sha256": sha(raw), "duration_s": duration},
            "processed_frames": summary["processed"], "source_pts_range": summary["source_pts_range_processed"],
            "original_fast_preview_acceleration_approx": (summary["source_pts_range_processed"][1]-summary["source_pts_range_processed"][0])/duration,
            "preview": "preview_8s.mp4", "preview_duration_s": float(info["format"]["duration"]), "codec": "h264",
            "explanation": "已处理帧等间隔抽样回看，放慢/重复成约8秒，不是真实逐帧调度、不是8秒连续实时输出",
            "display_hidden_definite_min": definite_hidden, "display_hidden_possible_additional": uncertain_hidden,
            "display_count_limit": "旧display日志未单列绘制后精确隐藏标志，给确定下界和可能附加数，不伪造精确次数",
            "ffmpeg_command": command}
        save(folder / "preview_metadata.json", metadata)
        rows.append({"id": sid, "summary": summary, "preview": metadata})
    image = read(OUT / "image_C05/perception_result.json")
    schema = read(ROOT / "configs/perception_candidate_v1/e10-dev.json")
    readiness = {"state": "preparation_only", "current_reference": "docs/CM5候选评估准备清单.md",
        "target": "existing_CM5_4GB_test_reuse_baseline", "board_connected_this_task": False, "two_workday_window_started": False,
        "PC_E_torch_FP32_file_candidate_available": True, "E_target_CPU_or_NCNN_package_ready": False,
        "current_target_OS_dependencies_verified": False, "SC0874_capture_started": False,
        "valid_depth_available": False, "RGB_depth_timestamp_calibration_ready": False,
        "joint_geometry_motion_offline_interaction_samples_ready": False, "power_temperature_margin_measured": False,
        "missing": ["当前CM5在线身份/ARM64系统/运行器核验", "与E实际权重和十类协议绑定的目标运行包",
                    "SC0874实际采集/时间戳/排队", "有效深度与同步标定", "真实几何/运动/离线交互代表负载", "联合内存/温升/余量"],
        "old_19class_or_8step_package_is_not_E": True, "board_performance_claim": None}
    save(OUT / "cm5_readiness.json", readiness)
    checks13 = read(ROOT / "results/semantic13_annotation_pilot_v1/technical_checks.json")
    summary = {"candidate": schema, "image_C05": {"status": image["status"], "label_schema_version": image["label_schema_version"],
        "E_reference_different_pixels": read(OUT / "protocol_checks.json")["C05_mask_E_reference_different_pixels"]},
        "video_smokes": rows, "protocol_checks": read(OUT / "protocol_counterexamples.json"),
        "semantic13_review": {"path": "results/semantic13_annotation_pilot_v1/review.html", "technical_pass": checks13["passed"],
            "human_review": "pending", "training_allowed": False, "paper_box_positive_examples": 0},
        "cm5_readiness": readiness, "quality_accepted": False, "default_changed": False,
        "new_training_steps": 0, "new_postprocessing_forward_calls": 0}
    approval_path = ROOT / "results/semantic13_annotation_pilot_v1/human_review_first_four_20261102.json"
    if approval_path.exists():
        approval = read(approval_path)
        if approval.get("event") == "explicit_user_semantic13_first_four_approval":
            summary["semantic13_review"].update(human_review="approved", full_training_admission=False,
                approval_event={"path": str(approval_path.relative_to(ROOT)), "sha256": sha(approval_path), "statement": approval.get("statement")})
    save(OUT / "candidate_summary.json", summary)
    legend = "".join(f"<span class='legend'><i style='background:rgb{tuple(c)}'></i>{key} {html.escape(image['classes'][str(key)])}</span>"
                     for key, c in enumerate(image["model"]["colors_RGB"]))
    body = []
    md_rows = []
    for row in rows:
        sid, s = row["id"], row["summary"]
        span = s["source_pts_range_processed"]
        latency = s["latency"]
        md_rows.append(f"| {sid} | {span[0]:.6f}～{span[1]:.6f} | {s['processed']} | {s['new_results_per_second']:.2f}/{s['fresh_results_per_second']:.2f} | {latency['pipeline_ms']['p50']:.2f}/{latency['pipeline_ms']['p95']:.2f} | {s['stats']['dropped_input']} | {s['stats']['expired']} |")
        timing = "".join(f"<tr><td>{title}</td><td>{latency[key]['p50']:.2f}</td><td>{latency[key]['p95']:.2f}</td></tr>" for key, title in
            (("decode_ms", "解码（单列）"), ("model_ms", "前向与输出复制"), ("postprocess_ms", "连续logits恢复"),
             ("save_protocol_ms", "mask保存与协议"), ("pipeline_ms", "模型管线，不含排队/保存"), ("result_age_ms", "呈现接收到计算完成")))
        body.append(f"""<h2>{sid}：{'走廊椅子' if sid=='V002' else 'C201弱光教室'}限定文件烟测</h2>
<p class='warning'><b>下面是已处理帧等间隔抽样预览，放慢/重复到约8秒；非8秒连续实时输出，非真实逐帧调度。</b>原始处理帧视频只有{row['preview']['source_processed_video']['duration_s']:.3f}秒，按源名义fps编码造成约{row['preview']['original_fast_preview_acceleration_approx']:.2f}倍快放；原文件保留作证据。</p>
<video controls preload='metadata' poster='video_{sid}/preview_poster.jpg' src='video_{sid}/preview_8s.mp4'></video>
<p>真实源媒体PTS：{span[0]:.6f}～{span[1]:.6f}s；处理{s['processed']}帧，输入旧帧丢弃{s['stats']['dropped_input']}帧。新结果/有效新结果每秒={s['new_results_per_second']:.2f}/{s['fresh_results_per_second']:.2f}，未达10Hz；计算完成时过期{s['stats']['expired']}帧，错误{len(s['errors'])}。过期隐藏叠图；呈现日志可确定至少{row['preview']['display_hidden_definite_min']}帧隐藏，绘制后另有可能过期的边界见metadata，不伪报精确呈现次数。</p>
<div class='scroll'><table><tr><th>阶段</th><th>P50 ms</th><th>P95 ms</th></tr>{timing}</table></div>
<p>首加载{s['load_ms']:.2f}ms；首结果管线{s['first_result_timing']['pipeline_ms']:.2f}ms，未做12次旧基准预热。进程峰工作集{s['resource_sampling']['peak_process_working_set_bytes']/2**20:.2f}MiB。以上是PC、FP32、保存mask/绘制的短烟测，不能由GPU前向或旧19类数据外推CM5/整机。</p>
<p><a href='video_{sid}/perception_results.jsonl'>统一逐帧结果</a> · <a href='video_{sid}/summary.json'>处理/资源摘要</a> · <a href='video_{sid}/preview_metadata.json'>抽样加速与转码说明</a> · <a href='video_{sid}/processed.mp4'>原始处理帧快放证据</a></p>""")
    page = f"""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>E十类文件候选与13类待审草稿</title>
<style>body{{font:16px/1.7 system-ui;max-width:1400px;margin:28px auto;padding:0 20px;color:#172033;background:#f8fafc}}h1{{line-height:1.35}}.warning{{padding:18px;background:#fff1f2;border-left:6px solid #dc2626}}video{{display:block;max-width:100%;max-height:780px;background:#111}}img{{max-width:100%;max-height:900px}}table{{border-collapse:collapse;background:white;width:100%}}td,th{{border:1px solid #cbd5e1;padding:8px;text-align:left}}.scroll{{overflow:auto}}a{{color:#0369a1}}.legend{{display:inline-block;margin:4px 12px 4px 0}}.legend i{{display:inline-block;width:18px;height:18px;vertical-align:middle;margin-right:5px}}</style>
<h1>显式e10-dev文件候选＋四张13类集中复核</h1><p class='warning'><b>图片/文件视频工程入口已跑通，但质量未验收，PC烟测新有效结果约5.27/6.24次每秒，尚未达到10Hz。</b>当前E仍为pilot-v0.2十类，5只称静态实体、8只称植被物体；没有椅子/纸箱/树木细类验收，没有深度、距离、净宽或通行判断。CM5未接入、评估窗口未开始。</p>
<p><a href='../semantic13_annotation_pilot_v1/review.html'><b>四张13类草稿集中审核页</b></a> · <a href='candidate_summary.json'>本轮简短JSON</a> · <a href='候选交付说明.md'>短说明与复现</a> · <a href='../../docs/CM5候选评估准备清单.md'>CM5准备说明</a> · <a href='cm5_readiness.json'>当前缺项</a></p>
<h2>先看C05单图：E实际加载与十类映射</h2><p>strict加载364项state，E源SHA固定；与已保存E的C05参考mask逐像素差异0。计算status=valid仅指技术输出有效，quality_accepted始终false。旧默认不变，只有显式--profile e10-dev启用，非yolo/非Torch/非FP32/非960组合拒绝。</p><img src='image_C05/overlay.jpg'><p>{legend}</p><p><a href='image_C05/perception_result.json'>单图协议</a> · <a href='protocol_counterexamples.json'>参数/尺寸/PTS/时钟反例</a> · <a href='source_segments.json'>原片SHA/时长/seek登记</a></p>
{''.join(body)}<h2>接下来人工只需集中审什么</h2><p>主控已准备C05/C06/C17的椅子可见部件和X14两树干派生草稿，四张全部pending、training_allowed=false；技术回并/几何检查不等于新语义已批准。请集中核对新子类含义、剩余5/8是否确实排除子类、ignore/孔洞及960细结构；纸箱正例仍为0。未编辑或覆盖旧标注/批准，没有新训练。</p>
<h2>时间与输出边界</h2><p>协议perception_result.v1与标签pilot-v0.2分开。源时间来自decoder报告的文件媒体PTS，不是相机曝光；异常为null，index/fps只能作为估计单列。接收/完成为本run单调纳秒时钟。原图坐标单通道mask随处理结果保存；深度/距离/通行均available=false,value=null,reason=not_measured。接口、队列、过期隐藏和资源流程复用现有视频程序，没有开启相机、麦克风、用户服务或板端。</p><p>下一次训练需新语义复核和独立授权；明亮教室、新场地、有效深度/同步、E目标运行包及联合代表负载仍缺。CM5状态只作准备，不拿PC或旧19类结果补齐。</p></html>"""
    if summary["semantic13_review"]["human_review"] == "approved":
        page = page.replace("四张13类集中复核", "四张13类新语义已通过").replace("13类待审草稿", "13类已审新语义")
        page = page.replace("四张13类草稿集中审核页", "四张13类已通过审核页")
        page = page.replace("接下来人工只需集中审什么", "四张新语义已通过，后续还缺什么")
        page = page.replace("四张全部pending、training_allowed=false；技术回并/几何检查不等于新语义已批准。请集中核对新子类含义、剩余5/8是否确实排除子类、ignore/孔洞及960细结构；纸箱正例仍为0。", "用户已明确批准四张新语义；完整训练准入仍false，纸箱正例仍0；后续需补纸箱/新场地，标注通过不代表当前E十类命名或质量通过。")
    (OUT / "index.html").write_text(page, encoding="utf-8")
    md = "# e10-dev小候选交付\n\n工程文件入口跑通；质量未通过，PC新有效结果未达10Hz，不默认部署。\n\n| 段 | 实际媒体PTS秒 | 处理帧 | 新结果/有效新结果每秒 | pipeline P50/P95 ms | 输入丢帧 | 计算过期 |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n"+"\n".join(md_rows)
    md += "\n\n默认无窗口/设备采集。e10-dev仅CUDA Torch FP32、长边960，E十类364项strict加载，与旧Cityscapes类名/颜色分开。C05与保存E参考mask差0像素。所有98条输出通过当前更严格的坐标/时间校验；补充反例没有重跑模型或视频。\n\n"
    md += "已处理帧按源名义fps编码会快放；总页的8秒H264是对现有处理帧等间隔抽样再放慢/重复，不是真实逐帧调度。原始processed.mp4、真实PTS及预览metadata全部保留。模型/恢复/保存分列，新结果每秒包含本次实际处理负担，不据GPU前向宣布目标达标。\n\n"
    md += "复现使用README中的显式profile命令与全新输出目录；两段本轮已各跑一次，不需重复。统一schema见configs/perception_candidate_v1/result_schema.json。首版以秒字段试通后，按Astra10.5对齐为monotonic_ns并落当前C05与烟测；实际执行源码见execution_sources.json，之后仅加强拒绝参数/坐标/时间校验，修订另记，不回填旧执行版本。\n\n"
    md += "13类集中页：../semantic13_annotation_pilot_v1/review.html，四张pending、无纸箱正例，不继承旧批准；本执行未改试标目录。CM5仅准备说明与cm5_readiness.json，未SSH、未启动设备、未开始两日窗口。没有训练、新格式导出或默认模型变更。\n"
    if summary["semantic13_review"]["human_review"] == "approved":
        md = md.replace("四张pending、无纸箱正例，不继承旧批准", "四张新语义已获明确用户批准，完整训练准入仍false、纸箱正例仍0")
    (OUT / "候选交付说明.md").write_text(md, encoding="utf-8")
    print(json.dumps({"candidate_entry": str(OUT / "index.html"), "13class_review_linked": True,
        "videos": [{"id": r["id"], "processed": r["summary"]["processed"], "preview_duration": r["preview"]["preview_duration_s"]} for r in rows],
        "postprocess_model_forwards": 0, "CM5_window_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
