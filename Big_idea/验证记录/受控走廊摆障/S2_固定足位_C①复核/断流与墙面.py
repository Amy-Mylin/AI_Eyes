"""只在虚拟 SDK 和封存模拟档执行。墙面由已知合成坐标指定，仅核对原始量能否复算。"""
from 固定足位复查 import *
def walls():
    with zipfile.ZipFile(fixed/'synthetic.zip') as z:
        cal=json.loads(z.read('capture/calibration.json'))
        reg=json.loads(z.read('registration.json'))
        import csv
        index=list(csv.DictReader(z.read('capture/depth.csv').decode().splitlines()))
        k=cal['depth']
        v,u=np.indices((480,640))
        rays=np.stack([(u-k['center'][0])/k['focal'][0],(v-k['center'][1])/k['focal'][1],np.ones_like(u)],axis=2)
        result=[]
        for entry,pose in zip(index,reg['poses'],strict=True):
            data=z.read('capture/depth/'+entry['file'])
            assert hashlib.sha256(data).hexdigest()==entry['sha256']==pose['sha256']
            m=np.asarray(pose['depth_to_corridor'])
            raw=np.frombuffer(data,dtype='<u2').reshape(480,640)
            p=(rays*(raw*cal['depth_scale_m'])[...,None])@m[:3,:3].T+m[:3,3]
            x,y,forward=np.moveaxis(p,-1,0)
            visible=(raw>0)&(raw!=65535)&(y>1.2)&(y<2.1)
            values={}
            for tag,d in [('left',x+1.5),('right',x-1.5),('end',forward-6.8)]:
                # 真值平面附近回波计数，仅限此针孔样本，避免将地面或交线混入墙距。
                mask=visible&(abs(d)<.001)&((abs(x)<1.25) if tag=='end' else (forward<6.68))
                values[tag]=int(mask.sum())
            result.append(dict(seq=entry['seq'],frame=entry['frame'],counts=values))
        return result
with tempfile.TemporaryDirectory(dir=here) as work:
    r=one(Path(work)/'stall4',Virtual('stall'),4)
    assert not r['completed'] and not r['output_ok'] and r['resources_closed']
    import time
    time.sleep(2)
print(json.dumps(dict(stall=r,synthetic_only=walls()),ensure_ascii=False,indent=2))

