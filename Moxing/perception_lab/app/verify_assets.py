"""逐文件验证官方GCS MD5与本地SHA256，保留场次隔离及标签覆盖证据。"""
import base64
import hashlib
import json
from collections import Counter

import numpy as np
from PIL import Image

from acquire import ROOT

jobs = json.loads((ROOT/"data/download_plan.json").read_text())
checks = []
for relative,info in jobs.items():
    path = ROOT/relative
    blob = path.read_bytes()
    md5 = base64.b64encode(hashlib.md5(blob).digest()).decode()
    if len(blob) != int(info["size"]) or md5 != info["md5Hash"]:
        raise RuntimeError(f"数据校验失败: {relative}")
    checks.append({"path":relative,"bytes":len(blob),"source":info["name"],
                   "generation":info["generation"],"md5_base64":md5,
                   "sha256":hashlib.sha256(blob).hexdigest()})
manifest = json.loads((ROOT/"data/manifest.json").read_text())
dev = {r["session"] for r in manifest if r["split"]=="dev"}
holdout = {r["session"] for r in manifest if r["split"]=="holdout"}
assert not dev & holdout
labels = Counter()
for row in manifest:
    mask = np.asarray(Image.open(ROOT/row["mask"]).convert("RGB"))[:,:,0]
    values,counts = np.unique(mask,return_counts=True)
    labels.update({int(v):int(c) for v,c in zip(values,counts)})
for session in dev|holdout:
    desc = json.loads((ROOT/f"data/sanpo/{session}/description.json").read_text())
    index = desc["session_camera_location"].index("camera_chest")
    assert desc["session_camera_details"][index]["fps"] == 15
result = {"files":checks,"verified_objects":len(checks),"verified_bytes":sum(c["bytes"] for c in checks),
          "labeled_images":len(manifest),"dev_sessions":sorted(dev),"holdout_sessions":sorted(holdout),
          "session_intersection":[],"label_pixel_counts":dict(labels),"all_chest_source_fps":15}
(ROOT/"data/checksums.json").write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!="files"},indent=2))
