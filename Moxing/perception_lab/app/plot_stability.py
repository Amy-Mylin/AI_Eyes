"""使用真实长测日志画资源与延迟，保留瞬时异常，不截掉长尾。"""
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

font=FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
data=json.loads((ROOT/"results/stability_30min/summary.json").read_text())
rows=[json.loads(line) for line in (ROOT/"results/stability_30min/frames.jsonl").read_text().splitlines()]
resources=data["resources"]
fig,axes=plt.subplots(2,1,figsize=(12,7),layout="constrained")
axes[0].plot([r["elapsed_seconds"]/60 for r in resources],
             [r["rss_bytes"]/1024**2 for r in resources],color="#2563eb",linewidth=1)
axes[0].set_ylabel("进程RSS / MiB",fontproperties=font)
axes[0].set_title("约30分钟真实推理与录制：工作集在固定窗口内波动",fontproperties=font)
times,p50,p95=[],[],[]
for start in range(0,1800,30):
    segment=[r["pipeline_ms"] for r in rows if start<=r["elapsed_seconds"]<start+30]
    if segment:
        times.append((start+15)/60)
        p50.append(np.percentile(segment,50))
        p95.append(np.percentile(segment,95))
axes[1].plot(times,p50,label="P50 / 30s",color="#16a34a")
axes[1].plot(times,p95,label="P95 / 30s",color="#2563eb")
bad=[r for r in rows if r["expired"]]
axes[1].scatter([r["elapsed_seconds"]/60 for r in bad],[r["pipeline_ms"] for r in bad],
                marker="x",s=60,color="#dc2626",label="expired result hidden")
axes[1].axhline(200,color="#a16207",linestyle="--",label="P95 engineering target 200ms")
axes[1].set_yscale("log")
axes[1].set_ylim(5,1000)
axes[1].set_ylabel("管线耗时 / ms（对数）",fontproperties=font)
axes[1].set_xlabel("输入呈现后的运行时间 / 分钟",fontproperties=font)
axes[1].set_title("完整长尾保留：1次约630ms停顿，过期分割已隐藏",fontproperties=font)
axes[1].legend(loc="upper right",fontsize=9)
for ax in axes:
    ax.grid(alpha=.2)
    ax.set_xlim(0,30)
fig.savefig(ROOT/"results/stability_memory_latency.png",dpi=160)
plt.close(fig)
print(ROOT/"results/stability_memory_latency.png")
