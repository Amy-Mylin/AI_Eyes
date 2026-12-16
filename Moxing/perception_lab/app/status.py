"""只读长测日志形成当前窗口统计，不运行模型、不干预测试进程。"""
import json
from collections import deque
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/"results/stability_30min"
progress=json.loads((folder/"progress.json").read_text())
with (folder/"frames.jsonl").open(encoding="utf-8") as f:
    tail=[json.loads(line) for line in deque(f,maxlen=1000) if line.rstrip().endswith("}")]
last=tail[-1]["elapsed_seconds"]
recent=[row for row in tail if row["elapsed_seconds"]>=last-60]
with (folder/"resource_samples.jsonl").open(encoding="utf-8") as f:
    resources=[json.loads(line) for line in deque(f,maxlen=620) if line.rstrip().endswith("}")]
result={"elapsed_seconds":last,"elapsed_minutes":last/60,"progress":progress,
        "last_minute_samples":len(recent),
        "last_minute_pipeline_p95_ms":float(np.percentile([r["pipeline_ms"] for r in recent],95)),
        "last_minute_age_p95_ms":float(np.percentile([r["result_age_ms"] for r in recent],95)),
        "last_minute_rss_min_mib":min(r["rss_bytes"] for r in resources)/1024**2,
        "last_minute_rss_max_mib":max(r["rss_bytes"] for r in resources)/1024**2,
        "last_gpu_temperature_c":resources[-1]["gpu_temperature_c"],
        "last_gpu_power_w":resources[-1]["gpu_power_w"]}
(ROOT/"results/stability_status.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
