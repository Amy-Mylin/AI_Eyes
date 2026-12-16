"""实际执行CUDA卷积、矩阵乘与模型运算，保存兼容性证据。"""
import hashlib
import json
import platform
import subprocess
import sys
import time

import torch
import torchvision
from runtime import ROOT, Segmentor, imread, imwrite, overlay

info = {"python":sys.version,"platform":platform.platform(),"torch":torch.__version__,
        "torchvision":torchvision.__version__,"cuda_runtime":torch.version.cuda,
        "device":torch.cuda.get_device_name(),"capability":torch.cuda.get_device_capability(),
        "compiled_architectures":torch.cuda.get_arch_list(),
        "nvidia_smi":subprocess.check_output(["nvidia-smi"],text=True)}
for dtype in [torch.float32,torch.float16]:
    x = torch.randn(1,3,64,64,device="cuda",dtype=dtype)
    conv = torch.nn.Conv2d(3,16,3).to("cuda",dtype=dtype).eval()
    with torch.no_grad():
        y = conv(x)
        matrix = torch.randn(128,128,device="cuda",dtype=dtype)
        result = matrix @ matrix.T
    torch.cuda.synchronize()
    assert torch.isfinite(y).all() and torch.isfinite(result).all()
    info[str(dtype)] = {"conv_shape":list(y.shape),"matmul_shape":list(result.shape),
                        "finite":True,"device":str(y.device)}
entries = json.loads((ROOT/"data/manifest.json").read_text())
image = imread(ROOT/entries[0]["image"])
for name in ["yolo","pidnet"]:
    model = Segmentor(name,960,"fp32")
    mask,timing,transform = model.infer(image)
    imwrite(ROOT/f"results/baseline/{name}_mask.png",mask)
    imwrite(ROOT/f"results/baseline/{name}_overlay.jpg",overlay(image,mask))
    info[name] = {**model.info,"load_ms":model.load_ms,"timing":timing,
                  "transform":transform,"mask_shape":list(mask.shape),
                  "classes_present":sorted(int(x) for x in set(mask.reshape(-1).tolist()))}
    del model
    torch.cuda.empty_cache()
info["model_sha256"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (ROOT/"models").glob("*.pt")}
info["pidnet_commit"] = subprocess.check_output(["git","-C",str(ROOT/"third_party/PIDNet"),"rev-parse","HEAD"],text=True).strip()
(ROOT/"results/evidence/preflight.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
print(json.dumps(info,indent=2))
