"""在同一原始深度帧上交替运行两种投影，核对每一像素及计算时间。"""
import argparse
from dataclasses import replace
from pathlib import Path
import time

import cv2
import numpy as np
from scan_session import atomic_json,scaled_intrinsics
from box_recorded_frames import recorded_frames
from box_depth_projection import color_depth_map,backend_counts
from cached_projection import project


def compare(folder,width,stride):
    timings=[[],[]];mismatch=0;maximum=0.;examples=[];pixels=0
    cv2.setNumThreads(2)
    for i,(f,_) in enumerate(recorded_frames(folder,full=True)):
        if i%stride:continue
        k=scaled_intrinsics(f.calibration['color'],width)
        reduced=replace(f,rgb=cv2.resize(f.rgb,(k['width'],k['height']),interpolation=cv2.INTER_AREA),
                        calibration=dict(f.calibration,color=k))
        results=[None,None]
        for slot in ((0,1) if len(timings[0])%2==0 else (1,0)):
            start=time.monotonic_ns()
            results[slot]=(color_depth_map if slot==0 else project)(reduced)
            timings[slot].append((time.monotonic_ns()-start)*1e-6)
        a,b=results;diff=a!=b;bad=int(diff.sum());pixels+=a.size
        if bad:
            mismatch+=bad;maximum=max(maximum,float(np.max(abs(a-b))))
            if len(examples)<10:examples.append({'frame':int(f.frame_id),'pixels':bad})
    return dict(session=folder.name,width=width,stride=stride,frames=len(timings[0]),pixels=pixels,
        unequal_pixels=mismatch,max_abs_error_m=maximum,example_failures=examples,
        old_p50_p95_ms=np.percentile(timings[0],[50,95]).tolist(),new_p50_p95_ms=np.percentile(timings[1],[50,95]).tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('folders',type=Path,nargs='+')
    a=p.parse_args();results=[]
    for f in a.folders:
        for width,stride in ((480,1),(640,19)):
            r=compare(f,width,stride);results.append(r);print(r,flush=True)
            atomic_json(a.output,dict(comparisons=results,baseline_backends=dict(backend_counts())))
