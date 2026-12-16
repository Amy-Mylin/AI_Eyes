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

import subprocess, tempfile, zipfile
# 新进程先跑入口本身，再查模拟异常。两组均不进入设备或音频驱动。
b1=root/'Big_idea/验证记录/受控走廊摆障/原地彩深_B①'
b2=lab/'整机联调/彩深同进程'
def test(ver):
    src1=b1/'stationary_rgbd.zip'
    src2=b2/f'彩深同进程影子候选_{ver}.zip'
    spec=read(b2/f'包指纹_{ver}.json')
    with tempfile.TemporaryDirectory(prefix='silent-entry-') as wd:
        t=Path(wd)
        for path,out,records in ((src1,t/'b1',read(b1/'隔离包核验.json')), (src2,t/'b2',spec)):
            with zipfile.ZipFile(path) as zf:
                for k in zf.namelist():
                    (out/k).resolve().relative_to(out)
                    if k.endswith('.py'):assert k in records['files']
                    if k in records['files']: assert hashlib.sha256(zf.read(k)).hexdigest()==records['files'][k]
                zf.extractall(out)
                assert all(sha(out/k)==v for k,v in records['files'].items())
        def fresh(file,cli,name,isolated=True):
            dest=t/(name+'.json')
            cmd=[sys.executable,*(["-I"] if isolated else []),'-B','-X','utf8',str(t/'b2'/file),*cli,'--output',dest]
            resp=subprocess.run(cmd,cwd=t,capture_output=True,timeout=25)
            assert resp.returncode==0,resp.stderr.decode('utf8','replace')[-375:]
            return read(dest)
        direct=fresh('entry.py',['--mode','preflight','--root',root,'--observe-path',t/'b1/observe.py'],'direct')
        assert direct['upstream_locked'] and not direct['hardware_started']
        spawning=fresh('spawn_check.py',['--b1-dir',t/'b1'],'spawn')
        assert spawning['worker_pickled'] and spawning['worker_exitcode']==0
        assert not spawning['camera_started'] and not spawning['audio_started']
        timing=fresh('verify_timing.py',['--root',root],'countertest',False)
        assert timing['withdraw_push_before']==timing['withdraw_push_after'] and not timing['poll_completion_accepted']
        assert timing['b1_summary_preserved'] and timing['b1_failed_status']=='device_numeric_observation_failed'
        return dict(b1=sha(src1),b2=sha(src2),sha_checked=True,isolated_preflight=direct['status'],
             worker=spawning['status'],simulated_failure_cases=timing,real_hardware=False)
if __name__=='__main__':
    print(json.dumps(test(sys.argv[1] if len(sys.argv)>1 else 'v6'),ensure_ascii=False,indent=2))
