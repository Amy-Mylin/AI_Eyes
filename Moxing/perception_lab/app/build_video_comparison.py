"""对齐离线逐帧推理结果后再编码，两个模型不会并发争用GPU测速。"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from runtime import imread, overlay
from video import annotate

p=argparse.ArgumentParser()
p.add_argument("source",type=Path)
p.add_argument("left",type=Path)
p.add_argument("right",type=Path)
p.add_argument("output",type=Path)
args=p.parse_args()
cap=cv2.VideoCapture(str(args.source))
fps=cap.get(cv2.CAP_PROP_FPS)
left=json.loads((args.left/"summary.json").read_text())["config"]
right=json.loads((args.right/"summary.json").read_text())["config"]
writer=None
index=0
while True:
    ok,image=cap.read()
    if not ok:
        break
    panels=[annotate(image,["原图",f"源视频PTS {index/fps:.3f}s"])]
    for directory,cfg in [(args.left,left),(args.right,right)]:
        path=directory/"masks"/f"{index:06}.png"
        mask=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"缺少真实类别图: {path}")
        panels.append(annotate(overlay(image,mask),[f"{cfg['model']} {cfg['precision']} | 长边{cfg['size']}",
                                                   "距离、通行、规划：未验证"]))
    montage=np.concatenate(panels,axis=1)
    if writer is None:
        writer=cv2.VideoWriter(str(args.output),cv2.VideoWriter_fourcc(*"mp4v"),fps,
                               (montage.shape[1],montage.shape[0]))
        if not writer.isOpened():
            raise RuntimeError("无法打开对照视频编码器")
    writer.write(montage)
    index+=1
cap.release()
writer.release()
print(json.dumps({"frames":index,"fps":fps,"same_pts":True,"path":str(args.output)}))
