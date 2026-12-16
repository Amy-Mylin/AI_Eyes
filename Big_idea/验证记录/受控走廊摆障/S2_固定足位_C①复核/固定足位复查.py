"""只运行封存模拟档与 Virtual 回调。临时文件仅在本复核目录生成。"""
import sys,json,zipfile,tempfile,hashlib
from pathlib import Path
from dataclasses import replace
def guard(event,args):
    if event in ('socket.connect','socket.bind') or (event=='import' and args[0] in ('pyrealsense2','pyaudio','sounddevice')):
        raise RuntimeError('仅本机静音模拟')
sys.addaudithook(guard)
import numpy as np
here=Path(__file__).resolve().parent
fixed=here.parent/'S2_固定足位本机/终验'
sys.path.insert(0,str(Path.cwd()/'A_Eyes_Online/联网链路测试/受控走廊/S2固定足位'))
from fixture import Virtual,CHANNELS,VIDEO,HOST,registration
from fixed_foot.record import record,save,required_bytes,sha
from fixed_foot.review import audit,load,read_json
from coverage_fixed import inspect
def lines(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
class Extended(Virtual):
    def events(self):
        # 仅将原用于两秒试验的事件调度扩至 30 秒，频率、图像、惯性和回调处理不变。
        ticks=[]
        for n,p in self.device.profiles.items():
            for i in range(30*p.fps()):
                stamp=round(i*1e9/p.fps())
                if n in VIDEO:stamp+=20_000_000+dict(depth=0,color=4_000_000,cam0=0,cam1=1_000_000)[n]
                ticks.append((stamp+(36_000_000 if n in VIDEO else 1_000_000),stamp,n,i))
        yield from sorted(ticks)
class Prefix(Virtual):
    def read(self,timeout):
        sample=super().read(timeout)
        if sample and sample.channel=='depth' and sample.frame==10000:
            # 第一帧来自开机硬件钟，第二帧起使用 Global Time。
            return replace(sample,domain='Hardware Clock',sensor_ns=20_000_000)
        return sample
def one(folder,cam,seconds=2,manual=False):
    assert isinstance(cam,Virtual)
    cap=record(cam,folder,seconds,0,boot_id='sim-boot',session='review-'+folder.name,clock=lambda:cam.now,
               stop=lambda:manual and cam.now>HOST+650_000_000)
    q=audit(folder,folder.parent/(folder.name+'-timing'))
    assert not q['permission'] and not q['guidance']
    return dict(completed=cap['completed'],reason=cap['finished_by'],errors=cap['errors'],
        ready=cap['ready_ns'],exit=cap['stop_requested_ns'],counts=cap.get('counts'),gaps=cap.get('gaps'),cleanup=cap['cleanup'],
        resources_closed=all(not k.opened and not k.started for k in cam.device.sensors),
        output_ok=q['usable_for_alignment'],integrity=q['integrity'],issues=q['errors'],
        first_missing=q.get('first_missing'),aligned=q.get('aligned'),motion_pairs=q.get('motion',{}).get('stereo_pairs'),
        duration_by_channel={n:v['span_s'] for n,v in q.get('streams',{}).items()})
def main(tmp):
    result={}
    assert sha(fixed/'synthetic.zip')=='1bfa08a562e189d338d568e01732cda79eaa4ab5aa6685231cefcc238eba56b3'
    with zipfile.ZipFile(fixed/'synthetic.zip') as z:z.extractall(tmp)
    cap,cal,streams,mats=load(tmp/'capture')
    assert cap['evidence']=='synthetic_sdk_callbacks'
    assert all(s['session']==cap['session'] for rows in streams.values() for s in rows)
    q=inspect(tmp/'capture',tmp/'registration.json',tmp/'zones')
    assert q['available'] and not q['permission']
    repeated={name:sha(tmp/'zones'/name)==sha(fixed/'zones'/name) for name in
        ('coverage.json','coverage.jsonl','timing/timeline.jsonl','timing/review.json','timing/stereo.input')}
    with np.load(fixed/'zones/cell_sources.npz') as x,np.load(tmp/'zones/cell_sources.npz') as y:
        repeated.update({k:np.array_equal(x[k],y[k]) for k in x.files})
        assert all(y['history'][i,0].max()<=i+1 for i in range(len(y['history'])))
    assert all(repeated.values())
    missing=inspect(tmp/'capture',tmp/'absent.json',tmp/'noreg')
    assert not missing['available'] and not missing['permission']
    result['archive']=dict(counts=cap['counts'],labels=list(mats),repeat=repeated,unregistered=missing,
        first=q['first_missing'],after19={k:[x['unknown'] for x in v.values()] for k,v in lines(tmp/'zones/coverage.jsonl')[18]['regions'].items()})
    result['planned']=dict(duration=25,raw_per_sec=640*480*15*7,required=required_bytes(25))
    result['long']=one(tmp/'long',Extended(),25)
    result['long']['actual_video_bytes']=sum(p.stat().st_size for n in VIDEO for p in (tmp/'long'/n).iterdir())
    t=lines(tmp/'long-timing/timeline.jsonl')
    result['long']['timestamp_join']=dict(complete=sum(not r['missing'] for r in t),different_device_seq=sum(
        len({a['frame'] for a in r['images'].values()})==4 for r in t),
        unique={n:len({r['images'][n]['seq'] for r in t if n in r['images']}) for n in VIDEO},
        first=t[0],last=t[-1])
    result['faults']={k:one(tmp/k,Virtual(None if k=='manual' else k),manual=k=='manual') for k in
        ('drop','stall','manual','restore','start','overflow','no_global')}
    p=tmp/'prefix'
    entry=one(p,Prefix())
    reg=registration(p)
    # 为每帧提供模拟器生成的姿态和该帧自己的有效期。静态期限采用已选正式计时域末帧加一秒。
    reg['static_until_ns']=reg['poses'][-1]['sensor_ns']+1_000_000_000
    save(tmp/'mixed.json',reg)
    report=inspect(p,tmp/'mixed.json',tmp/'mixed')
    timing=read_json(tmp/'mixed/timing/review.json')
    if timing.get('usable_for_alignment'):
        aligned=lines(tmp/'mixed/timing/timeline.jsonl')
        frames=lines(tmp/'mixed/coverage.jsonl') if report['available'] else []
        entry.update(excluded=timing['streams']['depth']['excluded_prefix'],timing_first=aligned[0]['seq'],
                     coverage_available=report['available'],coverage_count=len(frames),
                     coverage_first=report.get('first_missing'),coverage_error=report.get('error'),
                     unexpected_seq=sorted({q['seq'] for q in frames}-{q['seq'] for q in aligned}))
    result['startup']=entry
    result['hardware_or_audio_imports']=sorted(set(sys.modules)&{'pyrealsense2','pyaudio','sounddevice'})
    return result
if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=here) as t:
        data=main(Path(t))
    print(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
