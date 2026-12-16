"""留存代表帧原始低分辨率logits，核实有限数值；不把softmax当校准置信度。"""
import json

import numpy as np
import torch

from runtime import ROOT, Segmentor, imread

entry=json.loads((ROOT/"data/manifest.json").read_text())[0]
image=imread(ROOT/entry["image"])
records=[]
for name,precision in [("yolo","fp32"),("yolo","fp16"),("pidnet","fp32")]:
    model=Segmentor(name,960,precision)
    array,transform=model.prepare(image)
    tensor=torch.from_numpy(array).to("cuda",dtype=model.dtype)/255
    if name=="pidnet":
        mean=tensor.new_tensor([.485,.456,.406])[None,:,None,None]
        std=tensor.new_tensor([.229,.224,.225])[None,:,None,None]
        tensor=(tensor-mean)/std
    with torch.inference_mode():
        output=model.model(tensor)
        if isinstance(output,(tuple,list)):
            output=output[0]
        logits=output.cpu().numpy()
    assert np.isfinite(logits).all()
    path=ROOT/f"results/baseline/{name}_{precision}_logits.npz"
    np.savez_compressed(path,logits=logits)
    records.append({"model":name,"precision":precision,"image":entry["image"],
                    "shape":list(logits.shape),"dtype":str(logits.dtype),"all_finite":True,
                    "minimum":float(logits.min()),"maximum":float(logits.max()),
                    "transform":transform,"file":str(path.relative_to(ROOT))})
    del model
    torch.cuda.empty_cache()
(ROOT/"results/baseline/raw_logits.json").write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
