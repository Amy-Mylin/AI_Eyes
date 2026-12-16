"""将固定版本 XFeat 的卷积输出导出到离线 OpenCV，逐输出和原实现核对。"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from learned_features import normalized_input


def export(vendor,photo,output):
    weights=vendor/'xfeat.pt'
    if hashlib.sha256(weights.read_bytes()).hexdigest()!='0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b':
        raise ValueError('权重与已核验的官方文件不一致')
    spec=importlib.util.spec_from_file_location('xfeat_source_model',vendor/'model.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    class Exportable(module.XFeatModel):
        def _unfold2d(self,x,ws=2):
            return F.pixel_unshuffle(x,ws)
    official=module.XFeatModel().eval();official.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
    converter=Exportable().eval();converter.load_state_dict(official.state_dict())
    converter.norm=torch.nn.Identity()
    photo=cv2.imread(str(photo))
    grey=cv2.resize(photo.astype(np.float32).mean(2)/255.,(640,352),interpolation=cv2.INTER_LINEAR)
    blob=np.ascontiguousarray(grey[None,None]);tensor=torch.from_numpy(blob)
    normalized=normalized_input(photo);prepared=torch.from_numpy(normalized)
    with torch.inference_mode():
        truth=[x.numpy() for x in official(tensor)]
        for a,b in zip(truth,converter(prepared)):np.testing.assert_allclose(a,b.numpy(),rtol=1e-4,atol=1e-4)
        torch.onnx.export(converter,prepared,str(output),dynamo=False,opset_version=13,
                          input_names=['image'],output_names=['descriptors','logits','reliability'])
    net=cv2.dnn.readNetFromONNX(str(output));net.setInput(normalized)
    predicted=net.forward(['descriptors','logits','reliability'])
    errors=[float(np.max(abs(a-b))) for a,b in zip(truth,predicted)]
    for a,b in zip(truth,predicted):np.testing.assert_allclose(a,b,rtol=1e-3,atol=4e-4)
    info={'source':'https://github.com/verlab/accelerated_features','commit':'e92685f57f8318b18725c5c8c0bd28c7fe188d9a',
          'license':'Apache-2.0','weight_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
          'onnx_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'width':640,'height':352,
          'cv_vs_torch_max_abs_errors':errors,'outputs':['descriptors','logits','reliability']}
    output.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(info)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('vendor','photo','output'):p.add_argument(arg,type=Path)
    a=p.parse_args();export(a.vendor,a.photo,a.output)
