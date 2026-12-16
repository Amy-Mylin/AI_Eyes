"""从工程根目录执行。只读已有开发记录与代码，不连接设备。"""
from pathlib import Path
import json,hashlib,sys
root = Path.cwd()
mc = root / 'A_Eyes_Online/Main_Control'
lab = mc.parent / '联网链路测试'
jr = root / 'Big_idea/验证记录/整机联调'
cross = lab / '短路线导航/跨趟复认'
u,z = mc / 'wearable_session',mc / 'short_route'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())

# 只用已存左右红外，先建包、再用另一进程从头复认。
import tempfile, subprocess, collections, time
src=lab/'短路线导航/首次记路'
portable=src/'portable'
archives=root/'联网链路测试/数据/20261128_111411_029fbccc_运动复验'
a,b=(archives/k for k in ('A_c5570f5f','B_7be29ec9'))
def verify():
    with tempfile.TemporaryDirectory(prefix='route-review-') as wk:
        tmp=Path(wk)
        out=tmp/'B2_events.jsonl'
        args=['--package',tmp/'route_package.npz','--catalog',tmp/'route_catalog.json']
        tasks=[['first_record.py','--capture-a',a/'raw','--form',src/'record_form_A.json'],
               ['first_query.py','--capture-b',b/'raw','--request',src/'query_request_B2.json','--output',out]]
        timings=[]
        for task in tasks:
            cmd=[sys.executable,'-X','utf8','-B',portable/task[0],*task[1:],*args]
            before=time.monotonic()
            r=subprocess.run(cmd,cwd=tmp,capture_output=True)
            assert r.returncode==0,r.stderr.decode('utf8','replace')[-500:]
            timings.append(round(time.monotonic()-before,3))
        hashes={}
        for name in ('route_package.npz','route_package.json','route_catalog.json','B2_events.jsonl'):
            hashes[name]=sha(tmp/name)
            assert hashes[name]==sha(src/name),name
        rows=[json.loads(l) for l in out.read_bytes().splitlines()]
        states=collections.Counter(r['status'] for r in rows)
        assert all(not (r['movement_permission'] or r['arrival_confirmed'] or r['live_actionable']) for r in rows)
        assert len(rows)==115 and all(i['sensor_ns']<j['sensor_ns'] for i,j in zip(rows,rows[1:]))
        first={}
        for r in rows:
            if r['status']=='confirmed':
                first.setdefault(r['route_step_index'],[r['current_checkpoint'],r['frame_id']])
        return dict(hash_matches=hashes,archive_frames=read(b/'receipt.json')['counts'],
                    query_used_imu=False,controls='injected_text',first_visit=first,states=states,
                    elapsed_pc_s=timings,actual_arrival_confirmed=False,movement_permission=False)
if __name__=="__main__":
    print(json.dumps(verify(),ensure_ascii=False,indent=2))
