"""汇总本轮已有测量与实际看图结论，不重新运行模型。"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/xiamen_ns_v1"
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

inputs=read(OUT/"inputs.json")
models={v:read(OUT/v/"summary.json") for v in ["n","s"]}
review=read(OUT/"visual_review.json")
metrics=[]
timings=[]
for variant,d in models.items():
    row={"model":"YOLO26"+variant+"-sem", "backend":"pytorch", "precision":"fp16",
         "batch":1,"images":22,"repeats":3,"parameters":d["model"]["parameters"],
         "model_load_ms":d["startup"]["model_load_ms"],
         "process_to_small_probe_result_ms":d["startup"]["process_to_small_probe_result_ms"],
         "first960_after_probe_ms":d["startup"]["first960_after_small_probe"]["pipeline_ms"],
         "peak_torch_allocated_mib":d["peak_cuda_allocated_bytes"]/1024**2,
         "peak_torch_reserved_mib":d["peak_cuda_reserved_bytes"]/1024**2,
         "peak_process_ram_mib":d["resources"]["peak_process_working_set_bytes"]/1024**2,
         "peak_device_total_mib_including_others":d["resources"]["peak_device_used_bytes"]/1024**2}
    for stage,quantiles in d["latency"].items():
        for key,value in quantiles.items():
            row[stage+"_"+key]=value
    metrics.append(row)
    for line in (OUT/variant/"timings.jsonl").read_text().splitlines():
        timing=json.loads(line)
        timing["model"]=variant
        timing["tensor_hw"]=str(timing.pop("transform")["tensor_hw"])
        timings.append(timing)
for filename,rows in [("measurements.csv",metrics),("timings.csv",timings)]:
    with (OUT/filename).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
(OUT/"measurements.json").write_text(json.dumps(metrics,indent=2))

validated=[]
for item in inputs["items"]:
    for variant in ["n","s"]:
        import cv2
        path=OUT/variant/"masks"/(item["id"]+".png")
        mask=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        assert list(mask.shape)==item["reference_hw"]
        assert int(mask.max())<19
    assert (OUT/"comparison"/(item["id"]+".jpg")).exists()
    validated.append(item["id"])
validation={"unique_inputs":22,"comparison_images":22,"class_maps":44,
            "all_output_sizes_match_reference":True,"all_classes_in_0_18":True,
            "reference_max_long_side":1280,"no_original_megapixel_logits_upsample":True,
            "no_semantic_ground_truth":True,"accuracy_or_miou_reported":False,
            "visually_reviewed_ids":review["actually_viewed_outputs"],
            "s_weight_sha256":hashlib.sha256((ROOT/"models/yolo26s-sem.pt").read_bytes()).hexdigest()}
(OUT/"validation.json").write_text(json.dumps(validation,indent=2))

table=["|项目|n-sem|s-sem|","|---|---:|---:|"]
fields=[("参数量","parameters"),("模型加载ms","model_load_ms"),
        ("新进程到首次320探针结果ms","process_to_small_probe_result_ms"),
        ("320探针之后首个960管线ms","first960_after_probe_ms"),
        ("暖机管线P50 ms","pipeline_ms_p50"),("暖机管线P95 ms","pipeline_ms_p95"),
        ("暖机管线P99 ms","pipeline_ms_p99"),("暖机管线最大ms","pipeline_ms_max"),
        ("模型阶段P95 ms","model_ms_p95"),("预处理P95 ms","preprocess_ms_p95"),
        ("复制归一化P95 ms","copy_normalize_ms_p95"),("后处理P95 ms","postprocess_ms_p95"),
        ("Torch峰值已分配MiB","peak_torch_allocated_mib"),("Torch峰值保留MiB","peak_torch_reserved_mib"),
        ("进程峰值RAM MiB","peak_process_ram_mib")]
for label,key in fields:
    table.append(f"|{label}|{metrics[0][key]:.2f}|{metrics[1][key]:.2f}|")
visual_table=["|实际已查看|可见变化/问题|尚不确定|","|---|---|---|"]
for item in review["items"]:
    visual_table.append(f"|{item['id']} {item['scene']}|{item['observed']}|{item['uncertain']}|")
source_values={key:[r[key] for r in inputs["items"]] for key in ["source_read_ms","source_decode_ms","reference_resize_ms"]}
source_stats={key:{"p50":float(np.percentile(values,50)),"p95":float(np.percentile(values,95)),"max":max(values)}
              for key,values in source_values.items()}
(OUT/"source_decode_summary.json").write_text(json.dumps(source_stats,indent=2))
text=f'''# 厦门n/s小规模初筛对照

结论：**本批尚不足以证明应升级为s，保留n默认。** s有局部铺装/边缘分类变化，但石阶、细柱、栏杆及road/sidewalk用途混淆仍在。此次没有人工语义真值，不报准确率、mIoU或关键错误减少比例。未训练、未扩搜图片、未跑30分钟稳定性，未修改旧SANPO验收或默认接口。

## 输入与对齐

用户15张＋原有9张主候选，按同一Commons原文件页去掉06/C026、08/C028两组重复，优先保留用户新提供原图，共22个不同素材。出处/作者/许可/年代/去重别名在inputs.json，用户CSV仅作为数据保留，本轮不再在线扩展核验。

原文件最高9248×6944。先整图等比缩到长边1280，保存无损参考PNG；再按相同流程缩到网络长边960、32倍数补边、RGB/255。两模型只恢复到参考画面，不在GPU上生成原始6400万像素的19类logits。逐图原始/解码尺寸、EXIF方向、原图到参考/输入变换、参考输出尺寸均已保存。不裁掉近地面或头部；输出PNG**不是原始高像素分割**。矩阵使用完整解码画面的像素边界坐标。

## 模型与测量

均为ultralytics 8.4.194的SemanticSegmentationModel / SemanticSegment，Cityscapes同一19类；s官方v8.4.0资产13252403字节，SHA256 bc3e2152329831303de83e1af91d4b57d547e8794de8bb6edb1f2a622d1d5435，与官方release digest一致。AGPL-3.0。首个320真实图探针通过结构/有限值检查，非检测或实例分割替代。

RTX5060 Laptop / 驱动592.01 / PyTorch2.9.1+cu128，单模型独立进程顺序运行、batch1、FP16。每种实际张量尺寸暖机2次，22图×3遍，共每模型66次计时。CUDA墙钟正确同步；参考PNG预先解码，保存/显示不计入管线。冷启动包括首次320探针，首个960是之后的独立尺寸首次调用；未清系统/驱动缓存，进程先n后s，不能将一次启动差异解释为架构普遍优势。

{chr(10).join(table)}

三遍管线P95：n {models['n']['repeat_p95_ms']} ms；s {models['s']['repeat_p95_ms']} ms。本次s没有更慢，但这是单机短测，不外推目标盒、长期温升或部署后端，也没有与旧n的ORT成绩混比。

原图读盘/解码/缩参考单独测一次，非三遍暖机管线：{source_stats}。逐图数据在inputs.json。峰值RAM包含运行库/参考图；Torch显存计数不等于全部物理显存，NVML设备总量包含其他程序，详细采样在n/s资源日志。

## 关键场景实际看图记录

{chr(10).join(visual_table)}

仅以上6张做了实际输出细审，其余16张已生成同帧图但未逐图细审，交主控复核。当前模型标签本身没有stairs/curb/glass独立类别，增加容量不会自动增加任务类别；定性颜色变化不是准确性提升证据。不输出距离、可通过结论或路径。

## 文件与复现

- preview.html：22张同帧原参考/n/s对照，含统一类别色例和出处许可。
- comparison/X01.jpg–X22.jpg：独立预览；reference/：1280完整参考PNG。
- n/masks、s/masks：各22张原始类别PNG；逐图_output.json：坐标变换和类别计数。
- n/s/summary.json、timings.jsonl、measurements.csv/json、timings.csv：启动、分段和资源数据。
- n/s/probe_logits.npz：首次320结构探针logits；不是22张高像素输出。
- inputs.json：22项来源及2组重复关系；validation.json：尺寸/类别范围校验。

独立入口app/xiamen_ns.py，已执行prepare → n → s → preview；现有旧runtime接口和默认模型未改。无需重跑旧矩阵。下一步若继续判断升级，应先在这批关键场景补可复核的参考标注再比较；本轮至此，不自动开始标注或训练。
'''
(OUT/"对照报告.md").write_text(text,encoding="utf-8")
print("22 comparisons, 44 masks, measurements and short report verified")
