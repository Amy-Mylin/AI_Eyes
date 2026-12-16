"""把真实连续SANPO帧按原始标称帧率封装；不插帧、不合成场景。"""
import json
from pathlib import Path

import cv2

from runtime import ROOT, imread

selected = json.loads((ROOT/"data/selected_sessions.json").read_text())
manifest = []
target = ROOT/"data/videos"
target.mkdir(exist_ok=True)
for split,sessions in selected.items():
    for session in sessions:
        description = json.loads((ROOT/f"data/sanpo/{session}/description.json").read_text())
        location = description["session_camera_location"].index("camera_chest")
        fps = description["session_camera_details"][location]["fps"]
        paths = [ROOT/f"data/sanpo/{session}/rgb/{i:06}.png" for i in range(60)]
        image = imread(paths[0])
        filename = target/f"{split}_{session}.mp4"
        writer = cv2.VideoWriter(str(filename),cv2.VideoWriter_fourcc(*"mp4v"),fps,
                                 (image.shape[1],image.shape[0]))
        if not writer.isOpened():
            raise RuntimeError("视频编码器未打开")
        for path in paths:
            writer.write(imread(path))
        writer.release()
        manifest.append({"path":str(filename.relative_to(ROOT)),"session":session,"split":split,
                         "frames":60,"fps":fps,"duration_seconds":60/fps,
                         "codec":"mp4v lossy derivative; original PNGs retained",
                         "nominal_pts":"frame_index/source_fps; not measured exposure time",
                         "metadata":description["session_video_metadata"]})
        print(filename.name,fps,flush=True)
(ROOT/"data/videos.json").write_text(json.dumps(manifest,indent=2))
