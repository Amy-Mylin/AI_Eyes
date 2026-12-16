"""复用现有YOLOE权重检查同批RGB，仅保存候选，不强行给深度障碍命名。"""
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile
import time

import cv2
import numpy as np


def main():
    here=Path(__file__).resolve().parent
    root=here.parents[1]
    cache=here/'.cache'
    cache.mkdir(exist_ok=True)
    os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_CONFIG_DIR=str(cache))
    import torch
    from ultralytics import YOLOE
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    from ultralytics.nn.tasks import YOLOEModel
    def reject_text(*args,**kwargs):
        raise RuntimeError('禁止自动下载文本编码器')
    YOLOEModel.get_text_pe=reject_text
    lab=root/'Moxing/perception_lab'
    contract=json.loads((lab/'results/object_feed_video_v1/contract.json').read_text(encoding='utf8'))
    weight=lab/contract['weight']
    if hashlib.sha256(weight.read_bytes()).hexdigest()!=contract['weight_sha256']:
        raise ValueError('权重与现有合同不符')
    torch.set_num_threads(4)
    model=YOLOE(str(weight))
    predictor=SegmentationPredictor(overrides=dict(imgsz=960,quantize=32,device='0',batch=1,
        conf=.25,iou=.7,max_det=50,retina_masks=True,classes=[821,741],rect=True,
        nms=True,agnostic_nms=True,augment=False,compile=False,save=False,
        verbose=False,task='segment',mode='predict'))
    predictor.setup_model(model=model.model,verbose=False)
    predictor.done_warmup=True
    rows=[]
    archive=root/'Main_Control/spatial_check/results/recovery_ground_20261114/review/frozen225_rgb.zip'
    with ZipFile(archive) as data:
        inputs=[(f'boxes-{i}',data.read(f'{i:06}.jpg')) for i in (3155,3157,3200)]
    source=root/'Main_Control/integration/results/wearable_first_20261115/classroom_live_20261115T064209Z_62d5/003439.jpg'
    inputs.append(('wearable-chair-3439',source.read_bytes()))
    for key,pixels in inputs:
        image=cv2.imdecode(np.frombuffer(pixels,np.uint8),1)
        started=time.perf_counter()
        results=list(predictor(source=image,stream=False))
        objects=[]
        for result in results:
            for box in result.boxes:
                cls=int(box.cls.item())
                objects.append(dict(label=model.names[cls],score=float(box.conf.item()),
                                    xyxy=box.xyxy[0].tolist()))
        rows.append(dict(input=key,rgb_sha256=hashlib.sha256(pixels).hexdigest(),
                         processing_ms=(time.perf_counter()-started)*1000,objects=objects))
    out=here/'detector_probe.json'
    out.write_text(json.dumps(dict(mode='historical_rgb_PC_GPU',weight_sha256=contract['weight_sha256'],
        association_verified=False,rows=rows),ensure_ascii=False,indent=2),encoding='utf8')
    print(out)


if __name__=='__main__':
    main()
