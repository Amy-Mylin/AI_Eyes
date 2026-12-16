"""汇总已测语义连通组件大小与场次分层，不额外推理或调整模型。"""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
items=[]
for path in sorted((ROOT/"results").glob("*_*_*_*/quality.jsonl")):
    totals={key:[0,0,0] for key in ["small_lt1024","medium_1024_32767","large_ge32768"]}
    for line in path.read_text().splitlines():
        row=json.loads(line)
        for key,counts in row["object_component_recall_counts"].items():
            totals[key]=[a+b for a,b in zip(totals[key],counts)]
    sizes={key:{"components":counts[0],"truth_pixels":counts[1],"correct_pixels":counts[2],
                "pixel_recall":counts[2]/counts[1] if counts[1] else None} for key,counts in totals.items()}
    summary=json.loads((path.parent/"summary.json").read_text())
    items.append({"tag":path.parent.name,"sizes":sizes,"sessions":summary["sessions"]})
(ROOT/"results/stratified_quality.json").write_text(json.dumps(items,indent=2))
print("stratified",len(items),"measured configurations")
