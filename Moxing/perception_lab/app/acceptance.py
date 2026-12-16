"""机器可读分项结论：执行完成与通行质量通过严格区分。"""
import datetime
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def read(path):
    return json.loads((ROOT/path).read_text(encoding="utf-8-sig"))

stable=read("results/stability_30min/summary.json")
quality=read("results/yolo_960_fp16_ort_holdout/summary.json")["quality"]
offline=read("results/offline_validation.json")
inventory=read("results/inventory.json")
raw=read("results/baseline/raw_logits.json")
first=stable["first_minute"]["pipeline_ms"]["p95"]
last=stable["last_minute"]["pipeline_ms"]["p95"]
result={"updated":datetime.datetime.now().astimezone().isoformat(),
        "execution_complete":True,"overall":"部分通过：部署与性能完成，准确性不足以支持通行",
        "primary":read("results/selected_config.json")["primary"],
        "fallback":read("results/selected_config.json")["fallback"],
        "measured_configurations":len(read("results/measurements.json")),
        "formal_human_annotated_images":len(read("data/manifest.json")),
        "all_formal_labels_human":all(r["annotation_type"]=="HUMAN_ANNOTATED" for r in read("data/manifest.json")),
        "raw_logits_finite":all(r["all_finite"] for r in raw),
        "speed_10_fresh_results_per_second_pass":stable["fresh_results_per_second"]>=10,
        "pipeline_p95_200ms_pass":stable["latency"]["pipeline_ms"]["p95"]<=200,
        "pipeline_p95_100ms_preferred_pass":stable["latency"]["pipeline_ms"]["p95"]<=100,
        "nominal_source_coverage_seconds":stable["stats"]["presented"]/stable["source_fps"],
        "active_wall_seconds":stable["duration_seconds"],
        "fresh_results_per_second":stable["fresh_results_per_second"],
        "runtime_crashes":stable["errors"],"expired_results_hidden":stable["stats"]["expired"],
        "latency_p95_last_vs_first_change_percent":100*(last/first-1),
        "latency_p95_drift_20percent_pass":last/first<=1.2,
        "navigation_quality_approved":False,"geometry_depth_navigation_validated":False,
        "quality":quality,"offline_application_guard_pass":offline["challenge_blocked"] and not offline["inference_network_attempts"],
        "offline_os_native_dll_isolation_validated":False,
        "full_process_physical_gpu_peak_validated":False,
        "project_budget_pass":inventory["project_bytes"]<=inventory["project_budget_bytes"],
        "input_budget_pass":inventory["input_data_bytes"]<=inventory["input_budget_bytes"],
        "limitations":["现有质量集仅7个室外录制场次，地理/日期隔离未额外证明",
                       "低地面召回及路缘台阶误分仍存在",
                       "记录到1次复制/同步段长尾，根因未进一步确证",
                       "Windows单进程GPU计数器仅后段辅助，非全程物理显存峰值",
                       "Python网络守卫不等同原生DLL操作系统隔离",
                       "没有CM5/ARM、真实室内弱光、有效深度与人体通行测试"]}
(ROOT/"results/acceptance.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({k:v for k,v in result.items() if k!="quality"},ensure_ascii=False,indent=2))
