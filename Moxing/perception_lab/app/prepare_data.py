"""从SANPO官方存储挑选少量标注场次；开发/保留测试按完整场次隔离。"""
import concurrent.futures
import json
from pathlib import Path
from urllib.parse import urlencode

from acquire import ROOT, fetch, listing

BASE = "sanpo_dataset/v0/sanpo-real/"


def probe(session):
    prefix = BASE + session + "/camera_chest/left/segmentation_masks/"
    # 先只查一个对象，避免扫描整个6TB数据集。
    url = "https://storage.googleapis.com/storage/v1/b/gresearch/o?" + urlencode({
        "prefix": prefix, "maxResults": 1})
    path = fetch(url, f"results/evidence/probes/{session}.json", 1)
    items = json.loads(path.read_text()).get("items", [])
    return session, [x["name"] for x in items]


def discover():
    selected = {}
    for split, needed in [("train", 4), ("test", 3)]:
        ids = sorted((ROOT / f"data/official_{split}_sessions.txt").read_text().splitlines())
        found = []
        for offset in range(0, min(120, len(ids)), 8):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                for session, items in ex.map(probe, ids[offset:offset + 8]):
                    if any(n.endswith(".png") for n in items):
                        found.append(session)
            if len(found) >= needed:
                break
        selected["dev" if split == "train" else "holdout"] = found[:needed]
    (ROOT / "data/selected_sessions.json").write_text(json.dumps(selected, indent=2))
    print(selected, flush=True)


def download():
    selected = json.loads((ROOT / "data/selected_sessions.json").read_text())
    rows, jobs = [], {}
    for split, sessions in selected.items():
        for session in sessions:
            prefix = BASE + session + "/camera_chest/left/"
            fetch("https://storage.googleapis.com/gresearch/" + BASE + session + "/description.json",
                  f"data/sanpo/{session}/description.json", 1)
            masks = listing(prefix + "segmentation_masks/").get("items", [])
            frames = listing(prefix + "video_frames/").get("items", [])
            masks = [x for x in masks if x["name"].endswith(".png")]
            by_name = {Path(x["name"]).name: x for x in frames if x["name"].endswith(".png")}
            # 均匀取20张标注，另取60张连续帧用于15fps真实节奏短片。
            chosen = [masks[round(i * (len(masks) - 1) / 19)] for i in range(20)]
            for item in chosen:
                filename = Path(item["name"]).name
                image = by_name[filename]
                image_path = f"data/sanpo/{session}/rgb/{filename}"
                mask_path = f"data/sanpo/{session}/mask/{filename}"
                jobs[image_path] = image
                jobs[mask_path] = item
                rows.append({"id": session + "_" + Path(filename).stem,
                             "session": session, "split": split, "image": image_path,
                             "mask": mask_path, "frame": int(Path(filename).stem),
                             "source_fps": 15, "camera": "chest_left"})
            for image in list(by_name.values())[:60]:
                jobs[f"data/sanpo/{session}/rgb/{Path(image['name']).name}"] = image
    total = sum(int(x["size"]) for x in jobs.values())
    if total > 2.7 * 1024**3:
        raise RuntimeError(f"素材预算不足，预计{total / 1024**3:.3f} GiB")
    (ROOT / "data/download_plan.json").write_text(json.dumps(jobs, indent=2))
    print(f"planned {len(jobs)} objects {total / 1024**3:.3f} GiB", flush=True)

    def get(job):
        relative, info = job
        local = ROOT / relative
        if local.exists() and local.stat().st_size == int(info["size"]):
            return
        fetch("https://storage.googleapis.com/gresearch/" + info["name"], relative, 20)

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        list(ex.map(get, jobs.items()))
    (ROOT / "data/manifest.json").write_text(json.dumps(rows, indent=2))
    print(f"complete {len(rows)} labeled frames", flush=True)


if __name__ == "__main__":
    import sys
    download() if "--download" in sys.argv else discover()
