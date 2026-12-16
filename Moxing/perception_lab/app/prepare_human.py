"""在既定场次中均匀选人工标注帧；正式质量集不混入机器传播标签。"""
import concurrent.futures
import json
from pathlib import Path

from acquire import ROOT, fetch

selected = json.loads((ROOT/"data/selected_sessions.json").read_text())
plan = json.loads((ROOT/"data/download_plan.json").read_text())
original = ROOT/"data/manifest.json"
(ROOT/"data/mixed_manifest_not_evaluated.json").write_text(original.read_text())
rows, jobs = [], {}
for split,sessions in selected.items():
    for session in sessions:
        types = json.loads((ROOT/f"data/sanpo/{session}/frame_segmentation_annotation_type.json").read_text())
        human = sorted(int(k) for k,v in types.items() if v=="HUMAN_ANNOTATED")
        count = min(20,len(human))
        if count<2:
            raise RuntimeError(f"人工标注不足2: {session} {len(human)}")
        chosen = [human[round(i*(len(human)-1)/(count-1))] for i in range(count)]
        prefix = "results/evidence/gcs_sanpo_dataset_v0_sanpo-real_"+session+"_camera_chest_left_"
        rgb_list = json.loads((ROOT/(prefix+"video_frames_.json")).read_text())["items"]
        mask_list = json.loads((ROOT/(prefix+"segmentation_masks_.json")).read_text())["items"]
        rgb = {Path(x["name"]).name:x for x in rgb_list if x["name"].endswith(".png")}
        masks = {Path(x["name"]).name:x for x in mask_list if x["name"].endswith(".png")}
        for frame in chosen:
            filename = f"{frame:06}.png"
            image = f"data/sanpo/{session}/rgb/{filename}"
            mask = f"data/sanpo/{session}/mask/{filename}"
            jobs[image],jobs[mask] = rgb[filename],masks[filename]
            rows.append({"id":f"{session}_{frame:06}","session":session,"split":split,
                         "image":image,"mask":mask,"frame":frame,"source_fps":15,
                         "camera":"chest_left","annotation_type":"HUMAN_ANNOTATED"})
plan.update(jobs)
total = sum(int(x["size"]) for x in plan.values())
assert total<2.7*1024**3, total
(ROOT/"data/download_plan.json").write_text(json.dumps(plan,indent=2))


def get(item):
    relative,info = item
    path = ROOT/relative
    if not path.exists() or path.stat().st_size != int(info["size"]):
        fetch("https://storage.googleapis.com/gresearch/"+info["name"],relative,20)


with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
    list(ex.map(get,jobs.items()))
original.write_text(json.dumps(rows,indent=2))
(ROOT/"data/annotation_counts.json").write_text(json.dumps({
    split+":HUMAN_ANNOTATED":sum(r["split"]==split for r in rows)
    for split in selected},indent=2))
print(f"formal dataset {len(rows)} HUMAN_ANNOTATED; all material {total/1024**3:.3f} GiB",flush=True)
