"""将已实际看图的初筛理由固化，保留排除与条件参考，不预分训练测试。"""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
curation=json.loads((ROOT/"curation.json").read_text(encoding="utf-8"))
selected=[key for key,row in curation.items() if row["status"]!="excluded"]
primary=[key for key,row in curation.items() if row["status"]=="primary"]
(ROOT/"selection.json").write_text(json.dumps(primary,indent=2))
(ROOT/"package_selection.json").write_text(json.dumps(selected,indent=2))
catalog=json.loads((ROOT/"metadata/catalog.json").read_text(encoding="utf-8"))
print("selected",len(selected),"original bytes",sum(r["info"]["size"] for r in catalog if r["catalog_id"] in selected))
for row in catalog:
    if row["catalog_id"] in selected:
        print(row["catalog_id"],row["description"][:100],row["coordinates"],row["info"]["size"])
