"""开发左红外相对首张的稀疏角点位移。只作画面稳定性旁证，不能认证真实位姿。"""
from pathlib import Path
import cv2,numpy as np,json
v=Path('Main_Control/spatial_check/results/depth_quality_20261113T033350390165Z/verified')
read=lambda p:json.loads(p.read_bytes())
def read_ir(x):return cv2.imdecode(np.frombuffer((v/x).read_bytes(),np.uint8),0)
frames=[f for p in read(v/'result.json')['phases'] for f in p['frames'] if f['depthMetadata']['actual_exposure']==130]
ref=read_ir(frames[0]['infrared'][0]['file'])
p=cv2.goodFeaturesToTrack(ref,300,.005,8)
rows=[]
for f in frames:
    ir=read_ir(f['infrared'][0]['file'])
    q,ok,_=cv2.calcOpticalFlowPyrLK(ref,ir,p,None)
    back,ok2,_=cv2.calcOpticalFlowPyrLK(ir,ref,q,None)
    used=(ok.ravel()==1)&(ok2.ravel()==1)&(np.linalg.norm((p-back).reshape(-1,2),axis=1)<.5)
    delta=np.linalg.norm((q-p).reshape(-1,2)[used],axis=1)
    rows.append(dict(depth_sdk=f['sdkFrame'],ir=f['infrared'][0]['sdkFrame'],offset_ms=f['infrared'][0]['sdkTimestampMs']-f['sdkDepthMs'],
        retained=len(delta),median=float(np.median(delta)),p90=float(np.percentile(delta,90)),
        caster_intensity=float(np.median(ir[407:416,169:178])),floor_intensity=float(np.median(ir[390:466,280:350])),
        E3e_intensity=float(np.median(np.hstack((ir[420:,120:220],ir[420:,380:470]))))))
print(json.dumps(dict(corners=len(p),worst_median=max(i['median'] for i in rows),worst_p90=max(i['p90'] for i in rows),rows=rows),indent=1))
