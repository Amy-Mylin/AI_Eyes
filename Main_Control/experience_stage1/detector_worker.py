"""在现有感知环境中复用已验YOLOE，输入只来自阶段一本轮保存的RGB。"""
import hashlib
import json
import os
from pathlib import Path
import sys


def emit(value):
    print('@stage1@'+json.dumps(value,ensure_ascii=False),flush=True)


def main():
    root=Path('/home/mylin/Desktop/Eyes/experience_stage1')
    os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_CONFIG_DIR=str(root/'.cache'))
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLOE
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    from ultralytics.nn.tasks import YOLOEModel
    def reject_text(*args,**kwargs):
        raise RuntimeError('阶段一不加载额外文本编码器')
    YOLOEModel.get_text_pe=reject_text
    weight=Path('/home/mylin/Desktop/Eyes/perception_v1/models/yoloe_object_frontend_v1/yoloe-26n-seg-pf.pt')
    digest=hashlib.sha256(weight.read_bytes()).hexdigest()
    if digest!='ae805a9ac11c85214588b32da8248d68a516e1d071465e1e86a03cbfadb66ba7':
        raise ValueError('权重与现有感知合同不一致')
    torch.set_num_threads(2)
    model=YOLOE(str(weight))
    predictor=SegmentationPredictor(overrides=dict(imgsz=960,quantize=32,device='0',batch=1,
        conf=.25,iou=.7,max_det=50,retina_masks=True,classes=[821,741],rect=True,nms=True,
        agnostic_nms=True,augment=False,compile=False,save=False,verbose=False,task='segment',mode='predict'))
    predictor.setup_model(model=model.model,verbose=False)
    predictor.done_warmup=True
    list(predictor(source=np.zeros((480,640,3),np.uint8),stream=False))
    warmup=root/'data/wearable_chair_full.jpg'
    if warmup.is_file():
        for _ in range(2):
            list(predictor(source=cv2.imread(str(warmup)),stream=False))
    emit(dict(kind='ready',weight_sha256=digest,warmup='saved development frame, not a quality sample'))
    for line in sys.stdin:
        request=json.loads(line)
        file=Path(request['image']).resolve()
        if not file.is_relative_to(root):raise ValueError('图像超出阶段一目录')
        image=cv2.imread(str(file))
        objects=[]
        for result in predictor(source=image,stream=False):
            for box in result.boxes:
                objects.append(dict(label=model.names[int(box.cls.item())],score=float(box.conf.item()),
                                    xyxy=box.xyxy[0].tolist()))
        emit(dict(kind='result',request=request,objects=objects))


if __name__=='__main__':main()
