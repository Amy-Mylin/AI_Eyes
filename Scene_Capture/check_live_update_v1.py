"""同入口控制、失效、恢复、版本绑定及文件模式不触设备的检查。"""
import builtins
import json
import shutil
import threading
import time
from types import SimpleNamespace
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen,Request
from urllib.error import HTTPError
import numpy as np
import cv2
import live_update
from live_update_core import SceneCore, FramePacket

base=Path(__file__).resolve().parent
k={'fx':604.25,'fy':604.67,'ppx':320.85,'ppy':243.42,'width':640,'height':480}
core=SceneCore(k,.001,{'source':'synthetic_logic_only','aligned_to':'color'})
c=np.zeros((480,640,3),np.uint8)
def frame(fid,depth=1000,raw_ts=None,status='LIVE',capture_ts=None):
    return FramePacket(None if depth is None else np.full((480,640),depth,np.uint16),c,
        fid,fid,raw_ts if raw_ts is not None else fid*100,raw_ts if raw_ts is not None else fid*100,
        'System Time','System Time','replay','logic_only',f'logic_{fid}',
        capture_ts if capture_ts is not None else fid*.1,time.time(),time.monotonic(),status)

preview=core.process(frame(1,status='PREVIEW'))
assert preview.status['status']=='PREVIEW' and preview.status['current_points']>0
core.control('begin')
first=core.process(frame(2))
assert first.status['epoch']==2 and first.status['current_points']>0
for fid in (3,4,5,6):
    accepted=core.process(frame(fid,depth=2000))
assert accepted.status['new_clear_events']>0 and accepted.status['confirmed_interval_points']>0
assert accepted.blobs['confirmed_interval']
drop=core.process(frame(7,depth=None))
assert drop.status['status']=='FROZEN' and drop.status['current_points']==0 and drop.status['confirmed_interval_points']==0
assert not drop.blobs['current'] and not drop.blobs['confirmed_interval']
recover=core.process(frame(8,depth=2000))
assert recover.status['status']=='LIVE' and recover.status['current_points']>0
duplicate=core.process(frame(8,depth=1000,capture_ts=.9))
assert duplicate.status['status']=='FROZEN' and duplicate.status['reason']=='non_monotonic_time_or_frame'
raw_back=core.process(frame(9,depth=1000,raw_ts=750,capture_ts=1.0))
assert raw_back.status['status']=='FROZEN' and raw_back.status['reason']=='non_monotonic_raw_timestamp'
pose_fail=core.process(frame(10,depth=1000,status='FROZEN'))
assert pose_fail.status['current_points']==0
core.control('reset')
resumed=core.process(frame(11,depth=1000,status='PREVIEW'))
assert resumed.status['epoch']==3 and resumed.status['current_points']>0
core.control('begin')
fresh=core.process(frame(12,depth=1000))
assert fresh.status['epoch']==4 and fresh.status['confirmed_interval_points']==0
stop=core.stop('source_eof')
assert stop.status['status']=='STOPPED' and stop.status['current_points']==0
assert stop.status['confirmed_interval_points']==0 and not stop.blobs['current']
assert stop.status['original_depth_timestamp_ms']==fresh.status['original_depth_timestamp_ms']
assert stop.status['observation_valid'] is False

hub=live_update.Hub();hub.publish(fresh)
server=ThreadingHTTPServer(('127.0.0.1',0),live_update.make_handler(hub))
thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
try:
    url=f'http://127.0.0.1:{server.server_address[1]}'
    for endpoint in ('/status.json','/rgb.jpg','/live.bin?layer=current',
                     '/live.bin?layer=historical_unknown','/live.bin?layer=confirmed_interval'):
        with urlopen(url+endpoint) as response:
            assert int(response.headers['X-Version'])==fresh.status['version']
            assert int(response.headers['X-Epoch'])==fresh.status['epoch']
            assert response.headers['X-Source-Frame']==str(fresh.status['frame_id'])
finally:
    server.shutdown()

# 重复BEGIN仅在PREVIEW接受一次；LIVE及待处理时均拒绝。
button_core=SceneCore(k,.001,{'source':'mock_device'})
button_preview=button_core.process(frame(1,status='PREVIEW'))
button_hub=live_update.Hub(button_core);button_hub.publish(button_preview)
button_server=ThreadingHTTPServer(('127.0.0.1',0),live_update.make_handler(button_hub))
threading.Thread(target=button_server.serve_forever,daemon=True).start()
button_url=f'http://127.0.0.1:{button_server.server_address[1]}/begin'
def post_status(url):
    try:
        with urlopen(Request(url,data=b'',method='POST')) as response:return response.status
    except HTTPError as exc:return exc.code
try:
    assert post_status(button_url)==204 and post_status(button_url)==409
    assert len(button_hub.controls)==1 and button_core.surface.epoch==1
    for event,mono,wall in button_hub.take_controls():
        with button_hub.lock:
            button_core.control(event,mono);button_hub.begin_pending=False
    assert button_core.surface.epoch==2 and post_status(button_url)==409
finally:
    button_server.shutdown()

# 模拟阻塞取帧：不生成新的原始帧/时间，观察TTL自动发布冻结版本。
ttl_core=SceneCore(k,.001,{'source':'mock_device'})
ttl_source_ms=time.time()*1000-250
ttl_output=ttl_core.process(FramePacket(np.full((480,640),1000,np.uint16),c,1,1,ttl_source_ms,ttl_source_ms,
    'System Time','System Time','device','mock_device',None,None,time.time(),time.monotonic(),
    status_hint='LIVE'))
ttl_hub=live_update.Hub(ttl_core,ttl_s=.01)
ttl_hub.publish(ttl_output)
time.sleep(.3)
ttl_hub.expire_if_stale()
assert ttl_hub.output.status['status']=='FROZEN'
assert ttl_hub.output.status['version']==ttl_output.status['version']+1
assert ttl_hub.output.status['original_depth_timestamp_ms']==ttl_source_ms
assert ttl_hub.output.status['current_points']==0 and ttl_hub.output.status['confirmed_interval_points']==0
old_ms=time.time()*1000-2000
stale=SceneCore(k,.001,{'source':'mock_device'}).process(FramePacket(np.full((480,640),1000,np.uint16),c,1,1,old_ms,old_ms,
    'System Time','System Time','device','mock_device',None,None,time.time(),time.monotonic(),status_hint='LIVE'))
assert stale.status['status']=='FROZEN' and stale.status['reason']=='source_stale_at_ingest'
assert stale.status['current_points']==0 and stale.status['confirmed_interval_points']==0
unknown_clock=SceneCore(k,.001,{'source':'mock_device'}).process(FramePacket(np.full((480,640),1000,np.uint16),c,1,1,time.time()*1000,time.time()*1000,
    'hardware_clock','hardware_clock','device','mock_device',None,None,time.time(),time.monotonic(),status_hint='LIVE'))
assert unknown_clock.status['reason']=='time_mapping_unverified' and unknown_clock.status['current_points']==0

# 发布与超时交错时共用RLock，输出版本不能重复或层掩码错配。
race_core=SceneCore(k,.001,{'source':'mock_device'})
race_hub=live_update.Hub(race_core,ttl_s=.001)
race_rec=live_update.Recorder(race_core,base/'evidence/live_update_v1/mock_race',race_hub)
running=True
def expire_loop():
    while running:
        race_hub.expire_if_stale();time.sleep(.0005)
worker=threading.Thread(target=expire_loop,daemon=True);worker.start()
try:
    for fid in range(1,12):
        source_ms=fid*100
        race_rec.emit(FramePacket(np.full((480,640),1000,np.uint16),c,fid,fid,source_ms,source_ms,
            'System Time','System Time','replay','mock_race',None,fid*.1,time.time(),time.monotonic(),
            status_hint='LIVE'))
        time.sleep(.002)
finally:
    running=False;worker.join(timeout=2)
    race_rec.close('mock_end')
versions=[r['version'] for r in race_rec.rows]
assert versions==sorted(set(versions))
assert len(race_hub.expired_rows)>0
assert race_rec.rows[-1]['status']=='STOPPED' and race_rec.rows[-1]['current_points']==0

# SDK假源初始化成功启动后标定失败，必须stop并记录failed。
class FakePipe:
    stopped=False
    def start(self,config):return self
    def get_stream(self,stream):raise RuntimeError('mock calibration failure')
    def stop(self):self.stopped=True
class FakeConfig:
    def enable_stream(self,*args):pass
    def enable_record_to_file(self,*args):pass
fake_pipe=FakePipe()
fake_rs=SimpleNamespace(stream=SimpleNamespace(color=1,depth=2),
    format=SimpleNamespace(bgr8=1,z16=2),
    context=lambda:SimpleNamespace(query_devices=lambda:[object()]),
    pipeline=lambda:fake_pipe,config=lambda:FakeConfig())
fail_dest=base/'evidence/live_update_v1/mock_init_failure'
try:
    live_update.device_source(SimpleNamespace(start=True,seconds=1),fail_dest,
        backend=fake_rs,dest_override=fail_dest)
    raise AssertionError('预期初始化失败')
except RuntimeError as exc:
    assert 'mock calibration failure' in str(exc)
assert fake_pipe.stopped
assert json.loads((fail_dest/'result.json').read_text(encoding='utf8'))['status']=='failed'

# 模拟设备格式记录由同一replay入口重新读取，含控制生效版本。
sim=base/'evidence/live_update_v1/mock_device_record'
(sim/'samples').mkdir(parents=True,exist_ok=True)
fixture=base/'fixtures/213545_v1'
source_rows={r['version']:r for r in json.loads((fixture/'result.json').read_text(encoding='utf8'))['frames']}
sample_paths=sorted((fixture/'samples').glob('*.npz'))[:4]
sim_core=SceneCore(k,.001,{'source':'mock_device','color_intrinsics':k,'aligned_to':'color'})
sim_rec=live_update.Recorder(sim_core,base/'evidence/live_update_v1/mock_device_record_output')
controls=[]
for index,path in enumerate(sample_paths,1):
    if index==3:
        sim_core.control('begin',monotonic_s=index*.3)
        controls.append({'event':'begin','server_received':time.time(),
                         'applied_before_version':index,'epoch_after_control':sim_core.surface.epoch})
    source=source_rows[int(path.stem[1:])]
    depth=np.load(path)['depth']
    rgb=cv2.imread(str(path.with_suffix('.jpg')))
    packet=FramePacket(depth,rgb,source['frame'],source['frame']-1,
        time.time()*1000,time.time()*1000,'System Time','System Time',
        'device','mock_device',None,None,time.time(),index*.3,
        status_hint='PREVIEW' if index<3 else 'LIVE',raw_depth_u16=depth.copy(),
        aligned_depth_frame_id=source['frame'])
    output=sim_rec.emit(packet)
    key=f'f{index:05d}'
    cv2.imwrite(str(sim/'samples'/(key+'.jpg')),rgb)
    np.savez_compressed(sim/'samples'/(key+'.npz'),depth=depth,
        raw_depth_u16=depth,aligned_depth_u16=depth)
sim_rec.close('mock_device_end')
(sim/'result.json').write_text(json.dumps({'schema':'scene-live-device.v1',
    'status':'completed','frames':sim_rec.rows,'controls':controls,
    'intrinsics':k,'depth_scale':.001,'source_info':sim_core.source_info},ensure_ascii=False,indent=2),encoding='utf8')
readback=live_update.replay_source(sim,base/'evidence/live_update_v1/mock_device_readback')
assert [r['status'] for r in readback.rows]==['PREVIEW','PREVIEW','LIVE','LIVE','STOPPED']
assert [r['epoch'] for r in readback.rows[:4]]==[1,1,2,2]

# 缺原墙钟/monotonic时只允许已知原深度时钟作时基；未知域必须冻结。
timebase=base/'evidence/live_update_v1/mock_missing_timebase'
(timebase/'samples').mkdir(parents=True,exist_ok=True)
shutil.copy2(fixture/'source_info.json',timebase/'source_info.json')
source_meta=json.loads((fixture/'result.json').read_text(encoding='utf8'))
time_rows=[]
for source_path in sample_paths[:2]:
    version=int(source_path.stem[1:])
    row=dict(source_rows[version]);row.pop('capture_epoch',None);row['status']='LIVE'
    time_rows.append(row)
    for pth in (source_path,source_path.with_suffix('.jpg')):
        shutil.copy2(pth,timebase/'samples'/pth.name)
source_meta['frames']=time_rows;source_meta['display']=[]
(timebase/'result.json').write_text(json.dumps(source_meta,ensure_ascii=False),encoding='utf8')
meta_rows=[{'version':r['version'],'color_frame_id':r['frame']-1,
            'depth_domain':'System Time','rgb_domain':'System Time'} for r in time_rows]
with (timebase/'frame_metadata.jsonl').open('w',encoding='utf8') as f:
    for r in meta_rows:f.write(json.dumps(r)+'\n')
known=live_update.replay_source(timebase,base/'evidence/live_update_v1/timebase_known')
assert all(r['status']=='LIVE' and r['current_points']>0 for r in known.rows[:-1])
with (timebase/'frame_metadata.jsonl').open('w',encoding='utf8') as f:
    for r in meta_rows:f.write(json.dumps({**r,'depth_domain':'unknown'})+'\n')
unknown=live_update.replay_source(timebase,base/'evidence/live_update_v1/timebase_unknown')
assert all(r['status']=='FROZEN' and r['current_points']==0 and r['new_clear_events']==0
           and r['reason']=='missing_source_timebase' for r in unknown.rows[:-1])

original_import=builtins.__import__
def forbid_sdk(name,*args,**kwargs):
    if name=='pyrealsense2':
        raise AssertionError('replay/help/device无--start不得导入设备SDK')
    return original_import(name,*args,**kwargs)
builtins.__import__=forbid_sdk
try:
    live_update.main(['--source','device'])
    live_update.main(['--source','replay','--capture',str(base/'fixtures/213545_v1'),
                      '--out',str(base/'evidence/live_update_v1/mock_no_device'),'--max-samples','2'])
finally:
    builtins.__import__=original_import
report={'schema':'scene-live-connection-check.v1','logic':'pass','version_binding':'pass',
    'sdk_import_without_start':'blocked','stop_version':stop.status['version'],
    'new_clear_events':accepted.status['new_clear_events'],'mock_device_cleanup':'pass',
    'source_timeout':'FROZEN','source_time_stale':'FROZEN','unknown_clock':'FROZEN',
    'new_device_record_readback':'pass','timebase_missing_unknown':'FROZEN',
    'begin_duplicate_http':'409','core_hub_concurrent_versions':'unique_increasing',
    'evidence_scope':'synthetic logic and real file fixture; no device started'}
(base/'evidence/live_update_v1/connection_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(report,ensure_ascii=False))
