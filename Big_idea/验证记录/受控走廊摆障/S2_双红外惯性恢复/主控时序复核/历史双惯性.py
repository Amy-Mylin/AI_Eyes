"""在项目根目录只读复算 12 月 14 日双惯性时序，输出不含原始向量。
分窗依据为首条加速度的主机收件时间，不能推断从启动到首条数据的耗时。
"""
from pathlib import Path
from collections import Counter
import csv,io,tarfile,hashlib,json
p=Path('盒端文件备份/阶段二现场/development/20261214/20261214_A_236d5d7f.tar')
src={}
out={'anchor':'first accelerometer host_ns, not SDK start','seconds_per_bin':10,'scope':'archived_20261214_A_stream_timing_only','time_stats':{}}
with tarfile.open(p,'r:') as z:
    for kind in ('gyro','accel'):
        blob=z.extractfile('raw/'+kind+'.csv').read()
        rows=csv.DictReader(io.StringIO(blob.decode('utf-8-sig')))
        src[kind]=[(int(r['host_ns']),int(r['sensor_ns']),int(r['frame']),r['domain']) for r in rows]
        out['time_stats'][kind]={'csv_sha256':hashlib.sha256(blob).hexdigest(),'records':len(src[kind]),'domains':dict(Counter(v[-1] for v in src[kind]))}
assert len(src['accel'])==35636 and len(src['gyro'])==28175
start=src['accel'][0][0]
# 只比较完整的十秒区间，另算整档相邻行，以免漏掉窗口交界。
for name, rr in src.items():
    assert rr[-1][0]>=start+140*10**9
    out['time_stats'][name].update(
        whole_max_sensor_ms=round(max(b[1]-a[1] for a,b in zip(rr,rr[1:]))/1e6,5),
        whole_max_host_ms=round(max(b[0]-a[0] for a,b in zip(rr,rr[1:]))/1e6,5),
        whole_bad_frame_step=sum(b[2]!=a[2]+1 for a,b in zip(rr,rr[1:])))
out['bins']=[]
for n in range(14):
    t=start+n*10**10
    batch={'start_s':n*10}
    for kind,rows in src.items():
        q=[i for i in rows if t<=i[0]<t+10**10]
        assert len(q)>1
        gap=lambda k: [(b[k]-a[k])/1e6 for a,b in zip(q,q[1:])]
        g,h=gap(1),gap(0)
        v={'count':len(q),'rate_hz':round((len(q)-1)*1e9/(q[-1][1]-q[0][1]),3),'sensor_max_ms':round(max(g),5),'host_max_ms':round(max(h),5),
            'host_gt20':sum(x>20 for x in h),'sensor_gt20':sum(x>20 for x in g),'host_order_errors':sum(x<0 for x in h),'sensor_order_errors':sum(x<=0 for x in g),
            'bad_frame_step':sum((b[2]-a[2])!=1 for a,b in zip(q,q[1:]))}
        batch[kind]=v
    out['bins'].append(batch)
for kind in ('gyro','accel'):
    b=[q[kind] for q in out['bins']]
    out['time_stats'][kind].update(**{k:[min(r[k] for r in b),max(r[k] for r in b)] for k in ('rate_hz','sensor_max_ms','host_max_ms')},host_gap_fail_bins=sum(r['host_gt20']>0 for r in b),sensor_gap_fail_bins=sum(r['sensor_gt20']>0 for r in b))
out['both_within_20ms_bins']=sum(all(q[k]['host_gt20']==q[k]['sensor_gt20']==0 for k in ('gyro','accel')) for q in out['bins'])
print(json.dumps(out,ensure_ascii=False,indent=2))
