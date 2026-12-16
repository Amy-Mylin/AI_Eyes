"""在独立动捕朝向上检验短时积分的方向及时间对应。不会参与定位求解。"""
import argparse
from bisect import bisect_left,bisect_right
import json
from pathlib import Path
import numpy as np
from gyro_prior import integrate,rotation_error_deg
from mocap_benchmark import groundtruth


def compare(folder):
    meta=json.loads((folder/'file-origin.json').read_text());samples=[json.loads(s) for s in (folder/'gyro.jsonl').read_text().splitlines()]
    t=np.asarray([s[0] for s in samples]);R=np.asarray(meta['imu_to_camera_rotation'])
    chosen=[];origin=meta['pairs'][0]['rgb_ms'];slot=-1
    for row in meta['pairs']:
        k=int((row['rgb_ms']-origin)*12./1000)
        if k!=slot:chosen.append(row);slot=k
    truth=groundtruth(folder,{r['id']:r['rgb_ms']/1000. for r in chosen});values=[]
    for a,b in zip(chosen,chosen[1:]):
        if a['id'] not in truth or b['id'] not in truth:continue
        begin,end=a['rgb_ms'],b['rgb_ms']
        local=samples[max(0,bisect_left(t,begin)-2):min(len(t),bisect_right(t,end)+2)]
        d,_=integrate(local,begin,end,'timestamp_domain.hardware_clock',R,verified_device_clock=True)
        if d is None:continue
        delta=truth[a['id']][:3,:3].T@truth[b['id']][:3,:3]
        values.append([rotation_error_deg(delta),rotation_error_deg(d.T@delta),rotation_error_deg(d@delta)])
    arr=np.asarray(values);moving=arr[arr[:,0]>=1.]
    return dict(source=meta['archive_sample'],imu=len(samples),camera_frames=len(chosen),bracketed_groundtruth_intervals=len(arr),
        intervals_at_least_one_degree=len(moving),rotation_groundtruth_p50_p95=np.percentile(moving[:,0],[50,95]).tolist(),
        gyro_error_deg_p50_p95=np.percentile(moving[:,1],[50,95]).tolist(),
        sign_reversed_error_deg_p50_p95=np.percentile(moving[:,2],[50,95]).tolist(),clock_offset_fitted=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();r=compare(a.folder);a.out.write_text(json.dumps(r,indent=2));print(r)
