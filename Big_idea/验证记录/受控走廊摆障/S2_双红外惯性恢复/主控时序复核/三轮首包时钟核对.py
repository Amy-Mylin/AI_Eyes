"""按每次开始前、退出后的墙钟读数估计时差界限，不假设有逐帧墙钟或图像。"""
from pathlib import Path
import ast, datetime, json, hashlib
root=Path(__file__).resolve().parents[5]
sensor=root/'Big_idea/验证记录/受控走廊摆障/S2_双红外惯性恢复/连续启停三次'
live=root/'A_Eyes_Online/Main_Control/motion/live.py'
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
# 只加载 StartupClock 类，不启用采集、文件尾随或定位运行器。
cl,=[c for c in ast.parse(live.read_text(encoding='utf8')).body if isinstance(c,ast.ClassDef) and c.name=='StartupClock']
sc={}
exec(compile(ast.Module(body=[cl],type_ignores=[]),str(live),'exec'),sc)
def wall(string):
    instant=datetime.datetime.fromisoformat(string)
    dt=instant-datetime.datetime(1970,1,1,tzinfo=datetime.timezone.utc)
    return (dt.days*86400+dt.seconds)*1_000_000_000+dt.microseconds*1000
def analyze(i):
    run=sensor/f'第{i}趟'
    rec=read(run/'receipt.json')
    m=read(run/'metadata.json')
    # 假设此段主机绝对钟与单调钟的时差稳定，各向外加 1 ms 覆盖毫秒记录精度。
    low=wall(rec['before']['at'])-rec['launched_ns']-1_000_000
    high=wall(rec['after']['at'])-rec['exit_ns']+1_000_000
    assert low<=high
    rows=sorted(m['rows'],key=lambda x:x[1])
    names=['gyro','accel','cam0','cam1']
    ir=min(x[1] for x in rows if x[0]>=2)
    def probe(shift):
        c=sc['StartupClock']()
        accepted=[[] for _ in names];dropped=[[] for _ in names]
        for j,host,fr,stamp,domain in rows:
            assert domain=='Global Time'
            ok=c.accept(names[j],round(stamp*1e6),host,host+shift)
            (accepted if ok else dropped)[j].append((fr,stamp,host))
        assert not c.prefix and not dropped[2] and not dropped[3]
        report={}
        for ix in (0,1):
            a=accepted[ix]
            assert a[0][2]<ir and all(t[2]<ir for t in dropped[ix])
            report[names[ix]]=dict(rejected_frames=[t[0] for t in dropped[ix]],
                    first_accepted_frame=a[0][0],first_accepted_after_start_ms=round((a[0][2]-m['start_ns'])/1e6,4),
                    retained_max_sensor_interval_ms=round(max(b[1]-a[1] for a,b in zip(a,a[1:])),4))
        return report
    x,y=probe(low),probe(high)
    assert x==y
    return dict(round=i,time_mapping_bounds_ns=[low,high],same_decision_at_both_bounds=True,trial=x,
        receipt_sha256=sha(run/'receipt.json'),metadata_sha256=sha(run/'metadata.json'))
print(json.dumps(dict(mode='offline_estimate_only',per_frame_wall_clock_observed=False,
     startup_clock_source=sha(live),runs=[analyze(i) for i in [1,2,3]]),ensure_ascii=False,indent=2))
