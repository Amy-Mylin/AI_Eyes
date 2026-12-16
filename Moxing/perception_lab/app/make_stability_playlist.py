"""拼接4个独立开发短片用于资源长测；硬切换不冒充一次连续走行。"""
import json

import cv2

from runtime import ROOT, imread

selected=json.loads((ROOT/"data/selected_sessions.json").read_text())["dev"]
target=ROOT/"data/videos/dev_stability_playlist.mp4"
writer=cv2.VideoWriter(str(target),cv2.VideoWriter_fourcc(*"mp4v"),15,(2208,1242))
assert writer.isOpened()
for session in selected:
    for frame in range(60):
        writer.write(imread(ROOT/f"data/sanpo/{session}/rgb/{frame:06}.png"))
writer.release()
metadata={"path":str(target.relative_to(ROOT)),"sessions":selected,"fps":15,"frames":240,
          "duration_seconds":16,"hard_cuts_seconds":[4,8,12],
          "scope":"4 independent real outdoor clips; repeated only for pipeline stability, not one continuous walk"}
(ROOT/"data/stability_playlist.json").write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata,indent=2))
