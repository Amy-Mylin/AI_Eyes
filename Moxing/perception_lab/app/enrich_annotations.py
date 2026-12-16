"""记录官方标注是人工帧还是传播帧，避免把传播标注称为人工真值。"""
import json
from collections import Counter

from acquire import ROOT, fetch

manifest = json.loads((ROOT/"data/manifest.json").read_text())
counts = Counter()
for session in sorted({r["session"] for r in manifest}):
    relative = f"data/sanpo/{session}/frame_segmentation_annotation_type.json"
    path = fetch("https://storage.googleapis.com/gresearch/sanpo_dataset/v0/sanpo-real/"+
                 session+"/camera_chest/left/frame_segmentation_annotation_type.json",relative,1)
    types = {int(k):v for k,v in json.loads(path.read_text()).items()}
    for entry in manifest:
        if entry["session"]==session:
            entry["annotation_type"] = types.get(entry["frame"],"unknown")
            counts[entry["split"]+":"+entry["annotation_type"]] += 1
(ROOT/"data/manifest.json").write_text(json.dumps(manifest,indent=2))
(ROOT/"data/annotation_counts.json").write_text(json.dumps(dict(counts),indent=2))
print(dict(counts))
