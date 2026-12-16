"""电脑从原生照片提取有像素坐标的特征，留给跨视角的彩深定位复核。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np


def extract(source,out,limit,workers):
    meta=json.loads((source/'views.json').read_text(encoding='utf8'))
    out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1);start=time.monotonic()
    config={'map_version':meta['map_version'],'feature_limit':limit,'type':'native_RootSIFT_uchar',
            'contrast':.014,'sigma':1.3,'rgb_images':len(meta['rows'])}
    signature=out/'setup.json'
    if signature.is_file() and json.loads(signature.read_text())!=config:raise ValueError('已有特征来自不同输入或设置')
    signature.write_text(json.dumps(config))
    state=threading.local()
    def one(row):
        path=out/(str(row['frame'])+'.npz')
        if path.is_file():return
        if not hasattr(state,'sift'):
            state.sift=cv2.SIFT_create(nfeatures=limit,contrastThreshold=.014,edgeThreshold=12,sigma=1.3)
            state.contrast=cv2.createCLAHE(2.,(8,6))
        image=cv2.imread(str(source/'images'/row['image']),cv2.IMREAD_GRAYSCALE)
        if image is None:raise OSError(row['image'])
        grey=state.contrast.apply(image);points,desc=state.sift.detectAndCompute(grey,None)
        xy=np.asarray([p.pt for p in points],dtype=np.float32).reshape(-1,2)
        if desc is None:desc=np.empty((0,128),np.float32)
        desc=np.sqrt(desc/np.maximum(1e-8,desc.sum(1,keepdims=True)))
        # 归一化根直方图压成字节；匹配时重新单位化。深度坐标仍保留浮点精度。
        desc=np.rint(np.clip(desc*512,0,255)).astype(np.uint8)
        thumb=cv2.resize(grey,(32,24),interpolation=cv2.INTER_AREA)
        tmp=path.with_suffix('.tmp.npz');np.savez(tmp,xy=xy,desc=desc,thumb=thumb);tmp.replace(path)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n,_ in enumerate(pool.map(one,meta['rows']),1):
            if n%150==0:print(n,flush=True)
    print('views',len(meta['rows']),'seconds',time.monotonic()-start,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--max-features',type=int,default=2200);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();extract(a.source,a.out,a.max_features,a.workers)
