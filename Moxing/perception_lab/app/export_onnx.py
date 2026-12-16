"""仅导出已筛选配置的logits，保留相同原图后处理；不提前固化argmax。"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import onnx
import torch

from runtime import ROOT, Segmentor, imread

p = argparse.ArgumentParser()
p.add_argument("--model",default="yolo",choices=["yolo","pidnet"])
p.add_argument("--size",type=int,default=960)
p.add_argument("--precision",default="fp16",choices=["fp16","fp32"])
args = p.parse_args()
model = Segmentor(args.model,args.size,args.precision)
entries = [e for e in json.loads((ROOT/"data/manifest.json").read_text()) if e["split"]=="dev"]
image = imread(ROOT/entries[0]["image"])
array,transform = model.prepare(image)
tensor = torch.from_numpy(array).to("cuda",dtype=model.dtype)/255
if args.model == "pidnet":
    tensor = (tensor-tensor.new_tensor([.485,.456,.406])[None,:,None,None]) / tensor.new_tensor([.229,.224,.225])[None,:,None,None]
path = ROOT/f"models/{args.model}_{args.size}_{args.precision}.onnx"
started = time.perf_counter()
with torch.inference_mode():
    torch.onnx.export(model.model,tensor,path,opset_version=17,dynamo=False,
                      input_names=["images"],output_names=["logits"],do_constant_folding=True)
build_seconds = time.perf_counter()-started
onnx.checker.check_model(onnx.load(path))
os.environ["LAB_ORT_PROFILE"] = "1"
runner = Segmentor(args.model,args.size,args.precision,"ort")
rows = []
for entry in entries[::max(1,len(entries)//12)][:12]:
    image = imread(ROOT/entry["image"])
    reference,_,_ = model.infer(image)
    exported,timing,_ = runner.infer(image)
    # 这里是优化一致率，不能充当有真值准确率。
    rows.append({"id":entry["id"],"pixel_agreement":float((reference==exported).mean()),
                 "different_pixels":int((reference!=exported).sum()),"timing":timing})
profile_path = runner.finish_profile()
events = json.loads(open(profile_path,encoding="utf-8").read())
providers = {}
cpu_nodes = set()
for event in events:
    provider = event.get("args",{}).get("provider")
    if provider:
        providers[provider] = providers.get(provider,0)+1
        if provider == "CPUExecutionProvider":
            cpu_nodes.add(event.get("name"))
summary = {"model":args.model,"size":args.size,"precision":args.precision,
           "export":"torch.onnx logits, official model forward, export head flag remains false",
           "opset":17,"tensor_transform":transform,"build_seconds":build_seconds,
           "ort_load_ms":runner.load_ms,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
           "bytes":path.stat().st_size,"providers":providers,"cpu_nodes":sorted(cpu_nodes),
           "profile":profile_path,"samples":rows,
           "worst_pixel_agreement":min(r["pixel_agreement"] for r in rows)}
(ROOT/"results/export_validation.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
