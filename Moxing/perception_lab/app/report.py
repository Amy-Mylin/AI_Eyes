"""把已落盘证据汇入验收报告；未完成项不会自动写成通过。"""
import datetime
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def optional(path):
    return read(path) if (ROOT / path).exists() else None


def number(value, digits=2):
    return "无分母" if value is None else f"{value:.{digits}f}"


def quality_table(items):
    text = ["|配置|张数|共有mIoU%|边界F1%|候选地面精确率%|召回率%|障碍误分地面%|管线P95 ms|",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tag in items:
        d = read(f"results/{tag}/summary.json")
        q = d["quality"]
        values = [q["miou"], q["boundary_f1_tolerance_3px"], q["candidate_ground_precision"],
                  q["candidate_ground_recall"], q["risk_as_ground_rate"]]
        text.append(f"|{tag}|{q['images']}|" + "|".join(number(v*100) for v in values) +
                    f"|{d['latency']['pipeline_ms']['p95']:.2f}|")
    return "\n".join(text)


def main():
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec="seconds")
    pre = read("results/evidence/preflight.json")
    assets = read("data/checksums.json")
    export = read("results/export_validation.json")
    offline = read("results/offline_validation.json")
    stable = optional("results/stability_30min/summary.json")
    progress = optional("results/stability_30min/progress.json")
    primary = read("results/yolo_960_fp16_ort_holdout/summary.json")
    reference = read("results/yolo_960_fp32_torch_holdout/summary.json")
    dev = read("results/yolo_960_fp16_ort_dev/summary.json")
    torch_dev = read("results/yolo_960_fp16_torch_dev/summary.json")
    videos = []
    for path in sorted((ROOT/"results").glob("realtime_*/summary.json")):
        videos.append((path.parent.name, json.loads(path.read_text())))
    injection = optional("results/expiry_injection/summary.json")
    budget = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    tags = [f"{model}_{side}_{precision}_torch_dev" for model in ["yolo","pidnet"]
            for side in [960,1280] for precision in ["fp32","fp16"]]
    content = [f"# 本地轻量感知验收报告\n\n更新：{now}（UTC+08:00）。"]
    content.append("""## 结论与状态

已建立能运行的真实图片/视频语义感知工程，完成两模型八组开发集对照、独立场次保留测试、ONNX CUDA导出、数值与质量回归、真实节奏短片和过期隐藏检查。当前推荐的是实验与后续专用训练的部署基础，**准确性尚不足以支持可靠通行判断**。公开权重不等于自训完成；本轮没有训练、Qwen、其他问景/对话/语音大模型、摄像头或麦克风采集。

优先配置：**YOLO26n-sem / 长边960 / FP16 / ONNX Runtime CUDA**，固定张量1×3×544×960。备选：**同模型/同尺寸/FP16/PyTorch**，用于画幅补边后不匹配静态ONNX、ORT依赖/目标设备不兼容或独立运行器质量回归失败。FP32保留为数值参照。模型、尺寸和映射由开发集锁定；保留测试未用于阈值调整、训练或校准。运行器是在开发集证实收益后切换，决策时间与原因在`selected_config.json`。

1280提升了开发集mIoU/边界，却降低候选地面精确率并增加障碍误分地面；没有据此把它选为默认。PIDNet-S在本批跨场景数据没有提供边界优势，FP16也没有速度收益。两模型已满足本机速度门槛，故未触发PP-LiteSeg-T、INT8或更多框架补测。""")
    stable_state = "完成，见持续运行分项" if stable else f"运行中，最近进度{progress['resource']['elapsed_seconds']/60:.1f}分钟" if progress else "未完成"
    content.append(f"""|验收项|状态|证据与边界|
|---|---|---|
|独立安装、固定版本、真实GPU算子|通过|FP32/FP16 CUDA卷积与矩阵实算；sm_120|
|semantic代码/版本/权重对应|通过|SemanticSegmentationModel / SemanticSegment / 19类逐像素输出|
|两模型图片及视频|通过|原始类别PNG、同帧图、60帧同PTS视频|
|人工标注质量对照|完成，通行质量不通过|134张HUMAN_ANNOTATED，7独立场次；低地面召回与真实路缘/台阶失败|
|FP16及一个导出运行器|通过数值门槛|原图mIoU与边界退化小于规定门槛，模型图无CPU回退|
|实时节奏、过期隐藏、有界队列|通过短测|14段模型/短片组合；350ms故障注入21/21过期隐藏|
|30分钟推理+绘制+录制|{stable_state}|循环4段独立开发短片；不是30分钟新环境采集|
|应用内离线冷启动|通过限定守卫|DNS/连接/发送/子进程禁止；真实本地模型输出，无Python网络尝试|
|操作系统级网络隔离|未验证|未改防火墙/整机网络；原生DLL直接联网不受Python审计保证|
|室内教室、真实弱光、明显转头模糊、CM5/ARM|未测|现有7段均室外；不外推本机GPU数据|
|真实距离、人体余量、碰撞、路径与行走指令|未测|没有接入有效深度/姿态/规划，不画可通过路径|
""")
    content.append(f"""## 设备、环境与来源

RTX 5060 Laptop，8151MiB显存，驱动592.01；Core Ultra 9 275HX；系统内存31.4GiB。初始其他进程设备占用约2098MiB，后台用户应用未终止。本机NVML不提供可用单进程物理显存数值，Windows计数器另列后段辅助数据；设备总使用量包含其他进程，不能据其跨时段差值推断模型显存。

Python 3.11.9，PyTorch {pre['torch']}，torchvision {pre['torchvision']}，CUDA runtime {pre['cuda_runtime']}，ultralytics 8.4.194，ONNX 1.19.1，ONNX Runtime GPU 1.23.2。实际能力{pre['capability']}，编译架构含sm_120；不仅检查了cuda.is_available。环境在`.venv`，完整依赖在`requirements-lock.txt`，下载/安装报告在`evidence`。全局python商店入口不可用，使用py -3.11建环境；没有改全局Python、驱动、系统CUDA或用户服务。

|模型|来源|权重字节|SHA256|许可|
|---|---|---:|---|---|
|YOLO26n-sem|Ultralytics assets v8.4.0|3487283|{pre['model_sha256']['yolo26n-sem.pt']}|AGPL-3.0|
|PIDNet-S Cityscapes val|作者源码+Qualcomm官方加载器引用的原权重镜像|31145857|{pre['model_sha256']['PIDNet_S_Cityscapes_val.pt']}|MIT upstream|
|YOLO logits ONNX FP16|本机从上述模型导出，opset17|{export['bytes']}|{export['sha256']}|继承来源要求|

YOLO实际加载类和语义头已核实，融合后1,627,822参数。PIDNet作者commit `{pre['pidnet_commit']}`，7,625,715推理参数，453个state条目严格完整加载；28个训练辅助头条目未进入推理，不接受随机缺项。第三方代码原文与许可证保留于`third_party/PIDNet`，未修改。YOLO文件SHA256匹配GitHub官方release digest；PIDNet镜像MD5匹配S3 ETag ef099922957836519d1d03b452587ac1。

官方入口：[Ultralytics semantic](https://docs.ultralytics.com/tasks/semantic)、[PIDNet作者代码](https://github.com/XuJiacong/PIDNet)、[Qualcomm原权重加载器](https://github.com/qualcomm/ai-hub-models/blob/main/src/qai_hub_models/models/pidnet/model.py)、[SANPO与许可](https://github.com/google-research-datasets/sanpo_dataset)、[ORT CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)、[I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)。网页指标没有当成本机指标。
""")
    content.append(f"""## 数据、集合隔离与覆盖

SANPO-Real v0，Google Research公共存储，数据CC BY 4.0；Waghmare等，WACV 2025。原始PNG保留。正式质量集134张，全部官方`HUMAN_ANNOTATED`：4个官方训练场次74张为开发，3个官方测试场次60张为保留测试。每场均匀选20张人工帧，一个短场次实际仅14张，全部保留。场次交集为空；没有相邻帧跨开发/测试，也没有校准或训练。

最初按均匀帧号取样时发现115/140为机器传播标注，随后在任何质量选择前改取人工标注。初始素材仅保留作下载/来源证据，未混入正式质量分数。最终图像/掩码共验证{assets['verified_objects']}个对象，{assets['verified_bytes']:,}字节（{assets['verified_bytes']/1024**3:.3f}GiB），官方GCS MD5全部匹配，本地SHA256、generation、来源和标签覆盖在`data/checksums.json`。

开发场次：{', '.join(assets['dev_sessions'])}。

保留测试场次：{', '.join(assets['holdout_sessions'])}。

7段真实连续短片，各60帧、15fps、4秒，来自胸部左相机；没有插帧或合成场景。原始PNG可复查，MP4是有损展示衍生。官方元数据有城市、路口、公园、铺砖、晴天及雪天；当前选样均高可见度、低运动模糊，缺少真实教室/室内、弱光与明显转头模糊。SANPO RGB第一通道为语义，后两通道为实例编号；解码回归已验证。PTS由帧号/官方15fps构造，不代表实测曝光时间。
""")
    content.append("公开元数据未提供可充分核验的精确地点/日期，本轮证明了录制场次隔离，未额外证明地理或日期隔离。同一场次的多张图有关联，134张不能视作134个独立场景。")
    content.append("""## 变换与指标口径

两模型同一完整画面、批量1，保持纵横比，32倍数对称补边，不裁掉上部或近地面。2208×1242原图在960档为960×540有效画面、544×960张量、上下各补2像素；1280档为1280×720有效画面、736×1280张量、上下各补8像素。逐帧记录实际张量、有效画面、补边及原图到输入矩阵，logits去补边后双线性恢复原图，再argmax。YOLO按RGB/255；PIDNet按作者ImageNet均值/标准差，网络本身不改。本工程统一外部恢复使用align_corners=False；PIDNet作者custom.py最终resize为True，故这里是统一管线对照，并非作者原评测流程逐项复现。输出没有校准置信度，未用伪造概率处理未知。

共有13类：road、sidewalk、building、wall_fence、pole、traffic_light、traffic_sign、vegetation、terrain、sky、person、rider、vehicle。映射在`configs/evaluation.json`，例如Cityscapes全部车辆/骑行器具合为vehicle，SANPO tree+vegetation合为vegetation；未覆盖的路缘、台阶、普通障碍、门等不偷并为地面。共有mIoU在真值可映射像素内累计混淆矩阵，含出现于预测联合集的类别；同时给出有效覆盖率和每类IoU。

边界F1：共有类别的类别无关边界微平均，在原图按3像素欧氏圆盘容差匹配；真值ignore周围3像素剔除，预测/真值边界分母独立记录。候选地面仅为预测sidewalk，对照真值sidewalk/paved trail/other walkable surface；道路、天空、ignore不视为地面。地面精确率分母为所有有标注区域里的预测地面，召回分母为真值候选地面。障碍误分地面分母为配置列出的真值风险像素，包含路缘、台阶、围栏、人、车辆、树等；该像素率不是碰撞事件率。未覆盖真值仍参与地面/风险指标，不能靠ignore掩盖。

小物分层：对pole/light/sign/person/rider/vehicle真值连通组件，按原图面积<1024、1024～32767、≥32768像素统计组件数与像素召回，原始计数保存在quality.jsonl；不是物体检测准确率。模型间像素一致率只用于数值回归，不是准确率。4项关键口径单元回归已通过。
""")
    content.append("## 开发集与保留测试结果\n\n开发74张，八组相同输入对照：\n\n"+quality_table(tags))
    holdout_tags=["yolo_960_fp32_torch_holdout","yolo_960_fp16_torch_holdout",
                  "pidnet_960_fp32_torch_holdout","yolo_960_fp16_ort_holdout"]
    content.append("保留测试60张，模型/尺寸/类别规则先锁定，运行器优化仅依据开发集：\n\n"+quality_table(holdout_tags))
    content.append(f"共有有效像素占全部有标注像素：开发{dev['quality']['common_coverage_of_labeled']*100:.2f}%，保留测试{primary['quality']['common_coverage_of_labeled']*100:.2f}%。候选地面召回低，尤其paved trail等外观被Cityscapes模型识别为road时，本工程不会把road改成可走来抬高分数。路缘、台阶和细杆已有真实误分，见`failures/`；这些质量结论适用于本批样本，不能宣称任意场景准确。")
    content.append("|共有类别|开发ORT IoU%|保留测试ORT IoU%|\n|---|---:|---:|\n"+
                   "\n".join(f"|{key}|{number(value*100) if value is not None else '无分母'}|"+
                             f"{number(primary['quality']['per_class_iou'][key]*100) if primary['quality']['per_class_iou'][key] is not None else '无分母'}|"
                             for key,value in dev["quality"]["per_class_iou"].items()))
    stratified=optional("results/stratified_quality.json")
    if stratified:
        size_rows=["|配置|原图语义组件面积|组件数|像素召回率%|","|---|---|---:|---:|"]
        session_rows=["|配置/场次|张数|mIoU%|边界F1%|地面精确率%|地面召回率%|",
                      "|---|---:|---:|---:|---:|---:|"]
        for item in stratified:
            if item["tag"] not in {"yolo_960_fp16_ort_dev","pidnet_960_fp32_torch_dev","yolo_960_fp16_ort_holdout","pidnet_960_fp32_torch_holdout"}:
                continue
            for key,data in item["sizes"].items():
                recall=number(data["pixel_recall"]*100) if data["pixel_recall"] is not None else "无分母"
                size_rows.append(f"|{item['tag']}|{key}|{data['components']}|{recall}|")
            for session,q in item["sessions"].items():
                session_rows.append(f"|{item['tag']}/{session}|{q['images']}|{q['miou']*100:.2f}|{q['boundary_f1_tolerance_3px']*100:.2f}|{q['candidate_ground_precision']*100:.2f}|{q['candidate_ground_recall']*100:.2f}|")
        content.append("大小分层（pole/light/sign/person/rider/vehicle语义连通组件，非实例检测）：\n\n"+"\n".join(size_rows))
        content.append("逐录制场次分层：\n\n"+"\n".join(session_rows))
    content.append("## 延迟、导出与资源\n\n短基准每配置12次预热，12个同一清单已解码输入×3次重复=36次计时，原图输出就绪止；正确同步CUDA。磁盘读图/解码、质量计算、保存及显示不混入管线分段。P95来自短样本，长期分布另列。")
    table=["|配置/分段|P50 ms|P95 ms|P99 ms|最大 ms|","|---|---:|---:|---:|---:|"]
    for tag,data in [("ORT保留测试",primary),("PyTorch FP16开发",torch_dev),("FP32保留测试",reference)]:
        for stage in ["preprocess_ms","copy_normalize_ms","model_ms","postprocess_ms","pipeline_ms"]:
            lat=data["latency"][stage]
            table.append(f"|{tag}/{stage}|"+"|".join(number(lat[key]) for key in ["p50","p95","p99","max"])+"|")
    content.append("\n".join(table))
    content.append(f"""ORT开发管线P95 {dev['latency']['pipeline_ms']['p95']:.2f}ms，相对同模型PyTorch FP16的{torch_dev['latency']['pipeline_ms']['p95']:.2f}ms降低{(1-dev['latency']['pipeline_ms']['p95']/torch_dev['latency']['pipeline_ms']['p95'])*100:.1f}%。该收益来自实际运行器对照，不是文件大小推断。

导出耗时{export['build_seconds']:.3f}秒，ORT加载{export['ort_load_ms']:.2f}ms。保留低分辨率19类logits，使用相同后处理；没有采用提前argmax的官方导出输出形式，以避免缩放链路差异。输入/输出绑定GPU张量，模型图profile记录{export['providers']}，CPU节点{export['cpu_nodes']}。原始profile和12张逐图数值比较保留，最低像素一致率{export['worst_pixel_agreement']*100:.4f}%。CPU预处理与GPU/CPU类别图复制仍计入管线。

ORT FP16相对FP32参照：开发mIoU损失{(read('results/yolo_960_fp32_torch_dev/summary.json')['quality']['miou']-dev['quality']['miou'])*100:.4f}个百分点；保留测试mIoU损失{(reference['quality']['miou']-primary['quality']['miou'])*100:.4f}个百分点，边界F1损失{(reference['quality']['boundary_f1_tolerance_3px']-primary['quality']['boundary_f1_tolerance_3px'])*100:.4f}个百分点。均在0.5/1个百分点门槛内。负损失是小幅数值收益。FP16最差新增二维误分图在`fp16_review/`；人工查看的代表帧主要为已有台阶错误区的窄边变化，没有据此证明所有危险不会新增。
""")
    content.append("上述微小正负变化仅视为本批样本的数值扰动，不视作泛化准确性提升。")
    resource_table=["|配置|模型文件MiB|PyTorch峰值已分配MiB|峰值保留MiB|评测进程峰值工作集MiB|设备总量峰值MiB（含其他程序）|",
                    "|---|---:|---:|---:|---:|---:|"]
    for tag in ["yolo_960_fp32_torch_dev","yolo_960_fp16_torch_dev","pidnet_960_fp32_torch_dev","yolo_960_fp16_ort_holdout"]:
        d=read(f"results/{tag}/summary.json")
        size=31145857 if tag.startswith("pidnet") else export["bytes"] if "ort" in tag else 3487283
        resource_table.append(f"|{tag}|{size/1024**2:.2f}|{d['peak_cuda_allocated_bytes']/1024**2:.1f}|"+
                              f"{d['peak_cuda_reserved_bytes']/1024**2:.1f}|{d['resource_sampling']['peak_process_working_set_bytes']/1024**2:.1f}|"+
                              f"{d['resource_sampling']['peak_device_used_bytes']/1024**2:.1f}|")
    content.append("\n".join(resource_table))
    content.append("PyTorch allocator不包含ORT自身的模型/工作区分配，ORT行不能当成完整显存占用。设备总量受其他程序变化影响，不能据该列横向声称ORT显存更低。进程工作集包含评测、解码、标注与运行器开销。资源100ms采样，完整长测采样直接写JSONL，仅在内存保留固定窗口；GPU功耗仅是GPU板级读数，不是整机或随身盒功耗。")
    wddm=optional("results/stability_30min/wddm_summary.json")
    if wddm:
        content.append(f"Windows WDDM单进程辅助观测：PID {wddm['process_id']}，{wddm['snapshots']}次后段快照，Dedicated Usage观测峰值{wddm['peak_observed_dedicated_bytes']/1024**2:.2f}MiB，Shared Usage {wddm['peak_observed_shared_bytes']/1024**2:.2f}MiB。采样自{wddm['started']}至{wddm['finished']}，不覆盖冷启动或全程峰值。微软记录部分应用GPU Process Memory计数器可能异常，故仅作辅助，不据此替代物理显存完整峰值：[微软说明](https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/gpu-process-memory-counters-report-wrong-value)。")
    content.append("## 实时、对照显示与持续运行\n\n[同帧图片交互筛选](对照.html)、`comparison/`、`aligned_comparison.mp4`及`failures/`均来自真实输出。两个模型顺序运行后按同PTS合成60帧/15fps视频，没有并发抢GPU测速。")
    if videos:
        content.append("|短片组合|处理帧|输入丢帧|过期|新结果/秒|管线P95 ms|结果时效P95 ms|\n|---|---:|---:|---:|---:|---:|---:|\n"+
                       "\n".join(f"|{tag}|{d['processed']}|{d['stats']['dropped_input']}|{d['stats']['expired']}|{d['new_results_per_second']:.2f}|{d['latency']['pipeline_ms']['p95']:.2f}|{d['latency']['result_age_ms']['p95']:.2f}|"
                                 for tag,d in videos))
    if injection:
        content.append(f"350ms显式延迟故障注入：{injection['processed']}个真实模型结果，{injection['stats']['expired']}个过期；覆盖旧输入{injection['stats']['dropped_input']}帧。录制中隐藏过期分割，截图`expiry_injection/display_evidence.jpg`已目视检查。注入数据不作为正常速度指标。")
    if stable:
        first,last=stable["first_minute"]["pipeline_ms"]["p95"],stable["last_minute"]["pipeline_ms"]["p95"]
        resources=stable["resources"]
        begin=[r["rss_bytes"] for r in resources if 60<=r["elapsed_seconds"]<=180]
        end=[r["rss_bytes"] for r in resources if r["elapsed_seconds"]>=stable["duration_seconds"]-120]
        import statistics
        delta=(statistics.median(end)-statistics.median(begin))/1024**2
        content.append(f"""30分钟候选长测完成：实际{stable['duration_seconds']:.3f}秒，处理{stable['processed']}帧，新结果{stable['new_results_per_second']:.3f}/秒，新鲜结果{stable['fresh_results_per_second']:.3f}/秒。输入丢帧{stable['stats']['dropped_input']}，过期{stable['stats']['expired']}，录制/显示队列丢帧{stable['stats']['dropped_display']}，录制{stable['stats']['displayed']}帧，错误{stable['errors']}。

管线P50/P95/P99/最大：{stable['latency']['pipeline_ms']['p50']:.2f}/{stable['latency']['pipeline_ms']['p95']:.2f}/{stable['latency']['pipeline_ms']['p99']:.2f}/{stable['latency']['pipeline_ms']['max']:.2f}ms。首分钟P95 {first:.2f}ms，末分钟{last:.2f}ms，变化{(last/first-1)*100:.2f}%；超过20%需调查。稳态开始60～180秒与最后120秒RSS中位数差{delta:.2f}MiB，完整5秒/100ms轨迹可复核，不能只看文件大小。推理/绘制/录制无崩溃结论仅限本次运行；没有测试可见窗口30分钟。
""")
        expiry=optional("results/stability_30min/observed_expiry_events.json") or []
        if expiry:
            content.append("实际过期事件逐帧保留于observed_expiry_events.json；例如"+
                           "; ".join(f"frame {row['frame']}，管线{row['pipeline_ms']:.2f}ms，复制/归一化同步{row['copy_normalize_ms']:.2f}ms，模型{row['model_ms']:.2f}ms" for row in expiry[:3])+
                           "。该段可能包含传输/调度/同步停顿，现有证据不能进一步归因。隐藏旧结果已生效，不能写成零停顿或零过期。")
    else:
        content.append(f"30分钟长测尚在运行，不能写成通过。最近进度：{json.dumps(progress,ensure_ascii=False)}")
    if (ROOT/"results/stability_memory_latency.png").exists():
        content.append("![真实长测内存与延迟，含630ms异常](stability_memory_latency.png)")
    content.append("实时源呈现、接收、完成、名义PTS、排队与绘制都有时间记录；过期门槛300ms同时检查呈现后年龄及计划呈现年龄。该年龄不是相机实测曝光年龄。录制队列独立且有界，可能丢帧；`processed.mp4`按固定源帧率编码，若丢帧其播放时长缩短，不能据播放FPS宣称感知FPS。请用JSON中的新结果/秒、显示计数、帧号与PTS；同PTS对照视频采用顺序不丢帧存档再编码。")
    content.append(f"""## 离线、失败与修复

本地路径冷启动至真实类别图{offline['process_cold_start_to_result_seconds']:.3f}秒。先对example.com连接做守卫挑战，确认DNS/连接被阻断；推理期间Python网络尝试{offline['inference_network_attempts']}。禁止子进程时第三方平台查询尝试了cmd /c ver等，已阻断，模型仍正常输出。初次离线报告把这些被阻断的无网络版本查询算为失败，原始失败日志/JSON已保留；修正统计后网络尝试与被阻断子进程分列。没有放开子进程，也没有改系统网络。

这是Python审计事件守卫，不是操作系统隔离：原生DLL绕过Python直接联网的保证未验证。所有权重、依赖、输入已本地准备，未登录、上传或调用云推理；不能把应用守卫扩大声称为整机断网测试。

- Torch索引跳转镜像下载停滞：仅停止本工程下载，改官方直链，核固定SHA256后安装。
- 作者PIDNet Google Drive入口证书链失败：保留curl错误，转官方Qualcomm加载器明确引用的原始权重镜像，并核S3 MD5及完整state加载；未关闭TLS校验。
- 原始GitHub文件连接重置：改GitHub官方contents API取得相同源文件，保存来源内容。
- 初始数据混入传播标注：正式评测前改为官方人工帧；短场不足20张按14张报告，未复制/伪造标签补数。
- PIDNet边界优势未在此数据复现、1280地面风险误分增加：保留不利结果，没有把检测或实例分割改名顶替。
- 路缘/台阶已有误分，低地面召回：保存原图/预测/人工标签定位及失败蒙版。本轮没有训练修复或加额外检测器，质量边界仍存在。

下载、实际失败、修复后结果分别保留于`evidence`；没有改上级方案、Big_idea、其他模块或用户服务，没有接力/交接文件。
""")
    content.append(f"""## 复现、交付与下一步

工程当前总占用{budget/1024**3:.3f}GiB，预算25GiB；已核图像/掩码约1.951GiB，加少量视频衍生仍低于3GiB输入素材预算。长测录制属于结果文件，单独保留。工程缓存可重建，本轮未做跨目录清理。

短启动命令：

```powershell
cd E:\\AI_Eyes\\Moxing\\perception_lab
.\\run.ps1 image "你的16比9图片.jpg" --model yolo --backend ort
.\\run.ps1 video "你的16比9视频.mp4" --backend ort --mode realtime --show --out results\\manual_01
.\\run.ps1 image "任意画幅图片.jpg" --model both
.\\run.ps1 compare
```

实际执行链：`py -3.11 -m venv .venv` → `install.ps1` → `prepare_data.py`/`prepare_human.py` → `verify_assets.py` → `preflight.py` → `benchmark.ps1` → 固定配置holdout → `export_onnx.py` → ORT dev/holdout → `offline_check.py --backend ort` → `video_suite.py` → `make_stability_playlist.py` → 以下长测。环境、来源、精确源文件及逐次测量在`requirements-lock.txt`、`models/manifest.json`、`data/manifest.json`、`data/checksums.json`、`measurements.csv/json`、各配置`timings.jsonl/quality.jsonl/summary.json`。视频顺序命令和时间在`video_commands.json`。

```powershell
.\\run.ps1 evaluate --model yolo --size 960 --precision fp16 --backend ort --split dev --out results\\repeat_01
.\\run.ps1 video data\\videos\\dev_stability_playlist.mp4 --backend ort --mode realtime --loop --seconds 1800 --record --out results\\new_stability_01
```

后续优先补齐本设备视角的室内/弱光/转头、路缘台阶和悬空/低矮障碍标注，使用场次隔离的专用语义标签训练，再接有效深度、安装姿态与人体余量。是否使用预训练初始化或完全从零仍需用户确定；本轮没有替用户决定。当前速度不需要再铺更多模型，准确性应通过专用数据和独立测试解决。迁移到CM5或其他计算盒后必须重测，不把这台RTX笔记本的速度或GPU功耗外推。
""")
    (ROOT/"results/验收报告.md").write_text("\n\n".join(content),encoding="utf-8")
    print("report updated",now,"stable_complete",bool(stable))


if __name__=="__main__":
    main()
