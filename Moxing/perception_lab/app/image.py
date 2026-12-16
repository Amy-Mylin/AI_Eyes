"""本地图片入口，支持两个真实语义模型顺序推理与统一颜色对照。"""
import argparse
import json
import time
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from runtime import ROOT, Segmentor, imread, imwrite, overlay
from video import annotate

p = argparse.ArgumentParser()
p.add_argument("source",type=Path)
p.add_argument("--model",choices=["yolo","pidnet","both"],default="both")
p.add_argument("--size",type=int,default=960)
p.add_argument("--precision",choices=["fp16","fp32"],default="fp16")
p.add_argument("--backend",choices=["torch","ort"],default="torch")
p.add_argument("--out",type=Path)
p.add_argument("--show",action="store_true")
p.add_argument("--profile",choices=["e10-dev"])
args = p.parse_args()

if args.profile == "e10-dev":
    # 显式profile选择E；旧入口仍默认both，显式传入的其他模型则拒绝。
    if not any(value == "--model" or value.startswith("--model=") for value in sys.argv[1:]):
        args.model = "yolo"
    from e10_candidate_runtime_v1 import image_profile
    image_profile(args)
    sys.exit(0)
target = args.out or ROOT/"results"/time.strftime("image_%Y%m%d_%H%M%S")
target.mkdir(parents=True,exist_ok=False)
image = imread(args.source)
panels = [annotate(image,["原图","距离、通行、规划：未验证"])]
records = []
for name in ["yolo","pidnet"] if args.model=="both" else [args.model]:
    model = Segmentor(name,args.size,args.precision,args.backend)
    mask,timing,transform = model.infer(image)
    imwrite(target/f"{name}_classes.png",mask)
    result = overlay(image,mask)
    imwrite(target/f"{name}_overlay.jpg",result)
    panels.append(annotate(result,[model.label,
                                  f"{args.backend} {args.precision} | 输入{transform['tensor_hw']}",
                                  f"冷次处理 {timing['pipeline_ms']:.1f}ms | 置信度未显示"]))
    records.append({"model":name,"info":model.info,"load_ms":model.load_ms,
                    "timing":timing,"transform":transform,"source":str(args.source.resolve())})
    del model
    torch.cuda.empty_cache()
comparison = np.concatenate(panels,axis=1)
imwrite(target/"comparison.jpg",comparison)
(target/"measurement.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
print(target/"comparison.jpg")
if args.show:
    cv2.imshow("Perception comparison",comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
