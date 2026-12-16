"""汇总真实结果和数值退化，保留逐配置来源；不自动宣称模型最优。"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rows, summaries = [], {}
for path in sorted((ROOT/"results").glob("*_*_*_*/summary.json")):
    summary = json.loads(path.read_text())
    if "quality" not in summary:
        continue
    cfg,q,lat = summary["config"],summary["quality"],summary["latency"]
    tag = path.parent.name
    summaries[tag] = summary
    rows.append({"tag":tag,"model":cfg["model"],"side":cfg["size"],"precision":cfg["precision"],
                 "backend":cfg["backend"],"split":cfg["split"],"images":q["images"],
                 "miou_percent":q["miou"]*100,"boundary_f1_percent":q["boundary_f1_tolerance_3px"]*100,
                 "ground_precision_percent":q["candidate_ground_precision"]*100,
                 "ground_recall_percent":q["candidate_ground_recall"]*100,
                 "risk_as_ground_percent":q["risk_as_ground_rate"]*100,
                 "common_coverage_percent":q["common_coverage_of_labeled"]*100,
                 "pipeline_p50_ms":lat["pipeline_ms"]["p50"],"pipeline_p95_ms":lat["pipeline_ms"]["p95"],
                 "pipeline_p99_ms":lat["pipeline_ms"]["p99"],"pipeline_max_ms":lat["pipeline_ms"]["max"],
                 "model_p95_ms":lat["model_ms"]["p95"],"cold_inference_ms":summary["cold_first_inference"]["pipeline_ms"],
                 "model_load_ms":summary["load_ms"],"peak_torch_allocated_mib":summary["peak_cuda_allocated_bytes"]/1024**2,
                 "peak_torch_reserved_mib":summary["peak_cuda_reserved_bytes"]/1024**2,
                 "peak_process_mib":summary["resource_sampling"]["peak_process_working_set_bytes"]/1024**2,
                 "peak_total_device_mib":summary["resource_sampling"]["peak_device_used_bytes"]/1024**2,
                 "repeat_p95_ms":json.dumps(summary["repeat_pipeline_p95_ms"])})
with (ROOT/"results/measurements.csv").open("w",newline="",encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(ROOT/"results/measurements.json").write_text(json.dumps(rows,indent=2))
regression = []
for name in ["yolo","pidnet"]:
    for side in [960,1280]:
        base,optimized = f"{name}_{side}_fp32_torch_dev",f"{name}_{side}_fp16_torch_dev"
        if base not in summaries or optimized not in summaries:
            continue
        a,b = summaries[base],summaries[optimized]
        qa,qb = a["quality"],b["quality"]
        differences = [{"id":x["id"],"miou_change_pp":(y["miou"]-x["miou"])*100,
                        "boundary_change_pp":(y["boundary_f1_tolerance_3px"]-x["boundary_f1_tolerance_3px"])*100,
                        "extra_risk_ground_pixels":y["totals"]["risk_as_ground"]-x["totals"]["risk_as_ground"]}
                       for x,y in zip(a["images"],b["images"])]
        loss=(qa["miou"]-qb["miou"])*100
        boundary_loss=(qa["boundary_f1_tolerance_3px"]-qb["boundary_f1_tolerance_3px"])*100
        regression.append({"model":name,"side":side,"miou_loss_pp":loss,
                           "boundary_loss_pp":boundary_loss,
                           "numeric_quality_gate":loss<=.5 and boundary_loss<=1,
                           "image_changes":differences,
                           "largest_extra_risk_pixels":sorted(differences,key=lambda r:r["extra_risk_ground_pixels"],reverse=True)[:5]})
(ROOT/"results/fp16_regression.json").write_text(json.dumps(regression,indent=2))
print(json.dumps(rows,indent=2))
