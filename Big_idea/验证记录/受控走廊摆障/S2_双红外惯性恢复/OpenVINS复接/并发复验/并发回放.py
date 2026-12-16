"""B2 上并发执行原默认 VIO 与原路线缓存。派生索引和完整中间结果只在 RAM 私有目录。"""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time

ROOT=Path('/home/mylin/Desktop/Eyes/corridor')
DEFAULT=ROOT/'ir_imu_three_20261215/openvins_replay_default_pinned.py'
OLD=ROOT/'ir_imu_three_20261215/openvins_B2_default_verified/回放摘要.json'
B3=ROOT/'b3_route_20261215'
OUT=ROOT/'ir_imu_three_20261215/openvins_B2_parallel'
PINS={'replay_memory_cached.py':'94f0c8e15ec0a3a97fd36a155f2c77704aa02d33e7f83471a494c4cf12df7f1c',
      'memory_live_cached.py':'6974985e80d72f0dd48e297870d0d9030b721b7b8021419f85f9fc40de8a03f3',
      'match_cache.py':'335bff07ea1533224a530d660b3fb2642d1a2d3238624bed062560c9f21d431a',
      'route_package.npz':'f8be4ff3c0e59fbeea6e7343209473ca8fc5bf6dd354a372ce8c18e7d1c6f9f9',
      'route_package.json':'5f52263d387b77fcaec90c630fd80382dd88519586e992d3f5330c719ac9c8ac',
      'route_catalog.json':'e2a2f6136ed00f64565bf426c6c0fad4f5de81646181985cc472f647e1a304a7',
      'query_request_B2.json':'8727ad95c6ecbc32fbc8c68d47f13d74861a9214aac603192158407970ccd6ca'}
ROUTE_FIELDS=('source_capture','frame_id','sensor_ns','clock','status','reason','route_step_index',
      'landmark','event','observed_approach','preview_opportunity','request_start_reconfirmation',
      'received_monotonic_ns','processed_monotonic_ns','published_monotonic_ns',
      'from_submit_to_publish_ms','revoke_previous')


def require(ok,why):
    if not ok:raise RuntimeError(why)


def load(path):
    return json.loads(path.read_bytes())


def save(path,obj):
    with path.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=2)


def log(path,rows):
    with path.open('x',encoding='utf8') as f:
        for row in rows:print(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':')),file=f)


def read_rows(path):
    return [json.loads(s)for s in path.read_bytes().splitlines()]


def digest(path):
    with path.open('rb')as f:return __import__('hashlib').file_digest(f,'sha256').hexdigest()


def default_module():
    require(digest(DEFAULT)=='a74723738477f57f68fdf1d810c98b56cff2be3b6636730d69ae175fc6110125','default_runner')
    spec=importlib.util.spec_from_file_location('default_b2',DEFAULT)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def gate(root,name):
    before=time.monotonic_ns()
    perf=time.perf_counter_ns()
    after=time.monotonic_ns()
    require(before<=perf<=after,'shared_kernel_clock')
    state=root/(name+'.ready')
    temp=state.with_suffix('.tmp')
    save(temp,dict(pid=os.getpid(),ready_ns=after,clock_bracket_ns=after-before))
    temp.rename(state)
    limit=after+15_000_000_000
    while not (root/'epoch.json').is_file():
        require(time.monotonic_ns()<limit,'sibling_not_ready')
        time.sleep(.006)
    origin=load(root/'epoch.json')['monotonic_origin_ns']
    require(time.monotonic_ns()<origin,'missed_shared_start')
    return origin


def transform(original,changes,name):
    for a,b in changes:
        require(original.count(a)==1,'unrecognized_'+name)
        original=original.replace(a,b,1)
    return compile(original,'isolated_'+name,'exec')


def vio_child(root):
    cfg=default_module()
    path=cfg.RUNTIME/'replay_arrivals.py'
    require(digest(path)==cfg.PINS[path.name],'vio_feeder_version')
    sys.path.insert(0,str(cfg.RUNTIME))
    supply=[]
    def begin():
        return gate(root,'vio')
    def record(name,row,due):
        if name.startswith('cam'):
            supply.append(dict(camera=name,sensor_ns=int(row['sensor_ns']),frame=int(row['frame']),
                original_host_ns=int(row['host_ns']),due_ns=due,feed_ns=time.monotonic_ns()))
    source=transform(path.read_text(),[
        ('shift=time.monotonic_ns()+300_000_000-events[0][0]',
         'shift=common_begin()-events[0][0]'),
        ("writers[name].writerow({**row,'host_ns':due})",
         "writers[name].writerow({**row,'host_ns':due})\n                    trace_supply(name,row,due)")],
         'vio_arrivals')
    env=dict(__name__='isolated_vio',__file__=str(path),common_begin=begin,trace_supply=record)
    exec(source,env)
    env['replay'](cfg.RAW,root/'vio_derived',cfg.ENGINE,cfg.BINARY)
    log(root/'vio_supply.jsonl',supply)


def route_child(root):
    cfg=default_module()
    path=B3/'replay_memory_cached.py'
    for n,h in PINS.items():require(digest(B3/n)==h,'route_dependency')
    indices=load(root/'indices.json')
    raw0=indices['first_original_host_ns']
    pair_host={int(ns):max(a[0],b[0]) for ns,a,b in indices['pairs']}
    pair_feed=[]
    def begin():
        return gate(root,'route')
    def due(origin,sensor):
        return origin+pair_host[sensor]-raw0
    def record(pair,scheduled,accepted):
        pair_feed.append(dict(sensor_ns=pair.left_sensor_ns,frame=pair.left_frame_number,
            original_pair_host_ns=pair_host[pair.left_sensor_ns],due_ns=scheduled,
            feed_ns=time.monotonic_ns(),submitted=bool(accepted)))
    sys.path.insert(0,str(B3))
    source=transform(path.read_text(),[
        ('start_host = time.perf_counter_ns()','start_host = common_begin()'),
        ('scheduled = start_host + sensor_ns - first_sensor','scheduled = common_due(start_host,sensor_ns)'),
        ('worker.submit(pair)','trace_supply(pair,scheduled,worker.submit(pair))')],
        'route_arrivals')
    env=dict(__name__='isolated_route',__file__=str(path),common_begin=begin,common_due=due,trace_supply=record)
    exec(source,env)
    for name in ('memory_live_cached','match_cache'):
        require(Path(sys.modules[name].__file__).resolve()==B3/(name+'.py'),'mapped_route_module')
    env['run'](cfg.RAW,B3/'route_package.npz',B3/'route_catalog.json',
               B3/'query_request_B2.json',root/'route_raw.jsonl')
    log(root/'route_supply.jsonl',pair_feed)


def process_group_members(group):
    seen=[]
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if os.getpgid(int(p.name))==group:seen.append(int(p.name))
        except OSError:pass
    return seen


def execute_pair(root):
    processes=[]
    statuses={}
    resources=[]
    watchdog_start=time.monotonic()
    try:
        for name in ('vio','route'):
            out=(root/(name+'.log')).open('wb')
            resources.append(out)
            proc=subprocess.Popen([sys.executable,'-I','-B',__file__,name,str(root)],cwd=root,stdout=out,
               stderr=out,stdin=subprocess.DEVNULL,start_new_session=True)
            processes.append((name,proc))
        for name,_ in processes:
            while not (root/(name+'.ready')).is_file():
                require(time.monotonic()-watchdog_start<15 and
                        all(p.poll() is None for _,p in processes),'worker_did_not_ready')
                time.sleep(.01)
        origin=time.monotonic_ns()+1_800_000_000
        tmp=root/'epoch.tmp'
        save(tmp,dict(monotonic_origin_ns=origin))
        tmp.rename(root/'epoch.json')
        while any(p.poll() is None for _,p in processes):
            require(time.monotonic()-watchdog_start<136,'parallel_timeout')
            time.sleep(.05)
        for name,p in processes:
            statuses[name]=dict(pid=p.pid,rc=p.returncode)
        require(all(v['rc']==0 for v in statuses.values()),'worker_failure')
        return dict(origin_ns=origin,workers=statuses,
            ready={n:load(root/(n+'.ready')) for n in statuses},
            finished_ns=time.monotonic_ns())
    finally:
        for name,p in processes:
            if process_group_members(p.pid):
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:p.wait(timeout=4)
                except subprocess.TimeoutExpired:pass
                if process_group_members(p.pid):
                    try:os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                p.wait(timeout=4)
            statuses.setdefault(name,dict(pid=p.pid,rc=p.returncode))
            statuses[name]['remaining']=process_group_members(p.pid)
        for f in resources:f.close()
        save(root/'workers.json',statuses)
        require(not any(v['remaining']for v in statuses.values()),'worker_leak')


def finish(root,cfg,indices,proof,data):
    vp=read_rows(root/'vio_supply.jsonl')
    rp=read_rows(root/'route_supply.jsonl')
    require(len(vp)==1716 and len(rp)==858,'not_same_input')
    lookup={(r['camera'],r['sensor_ns']):r for r in vp}
    start=data['origin_ns']
    first=data['first_original_host_ns']
    for r in vp:
        require(r['due_ns']==start+r['original_host_ns']-first and r['feed_ns']>=r['due_ns'],
                'vio_arrival_clock')
    for r in rp:
        a,b=[lookup[(n,r['sensor_ns'])]for n in ('cam0','cam1')]
        require(a['frame']==b['frame']==r['frame'] and r['due_ns']==max(a['due_ns'],b['due_ns'])
            and r['feed_ns']>=r['due_ns'],'route_not_same_stereo_pair')
        r['vio_left_feed_ns']=a['feed_ns']
        r['vio_right_feed_ns']=b['feed_ns']
        r['vio_both_feed_ns']=max(a['feed_ns'],b['feed_ns'])
        r['original_left_host_ns']=a['original_host_ns']
        r['original_right_host_ns']=b['original_host_ns']
    log(OUT/'双路实际供帧.jsonl',rp)
    route=read_rows(root/'route_raw.jsonl')
    rr=[]
    submitted={r['sensor_ns']:r for r in rp if r['submitted']}
    for r in route:
        x={k:r[k] for k in ROUTE_FIELDS if k in r}
        require(not any(r.get(k) for k in ('movement_permission','live_actionable','arrival_confirmed')),
                'route_permission')
        t0=r.get('received_monotonic_ns')
        if t0 is None and r.get('from_submit_to_publish_ms') is not None:
            # 拒绝回包缺少原始 received；保留空值，禁止用四舍五入的耗时重建精确截止。
            x['approx_ingress_not_used']=True
        x['route_deadline_ns']=t0+900_000_000 if t0 is not None else None
        x['route_due_ns']=submitted[r['sensor_ns']]['due_ns'] if r.get('frame_id') is not None else None
        rr.append(x)
    log(OUT/'路线发布.jsonl',rr)
    routed=load(root/'route_raw.summary.json')
    data['route']={k:routed[k] for k in ('raw_pairs_fed','sample_submitted','sample_skipped','queue_dropped',
        'processed_results','status_counts','latency_ms','timeout_revoke','input_sha256','route_id','route_revision')}
    require(data['route']['raw_pairs_fed']==len(rp) and sum(r['submitted'] for r in rp)==routed['sample_submitted'],
            'route_input_counter')
    require(cfg.generated(root/'vio_derived/live/config')==data['default_preflight'],'vio_config_changed')
    data['vio']=cfg.export(root/'vio_derived',OUT,indices,
                           dict(input=proof,default_preflight=data['default_preflight']))
    data['vio_supply_count']=len(vp)
    data['route_supply_count']=len(rp)


def run():
    require(not OUT.exists() and OUT.resolve()==OUT,'already_used')
    os.umask(0o077)
    OUT.mkdir(mode=0o700)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    status=dict(scope='B2_Orin_concurrent_archived_only',hardware_started=False)
    rc=1
    try:
        cfg=default_module()
        indices,proof=cfg.preflight()
        from_replay=load(OLD)
        archived=from_replay['input']
        require(all(proof[k]==archived[k] for k in proof if k!='runtime_links') and
                [line.split(' (0x',1)[0] for line in proof['runtime_links']]==
                [line.split(' (0x',1)[0] for line in archived['runtime_links']],
                'different_vio_input_or_dependencies')
        status['default_preflight']=from_replay['default_preflight']
        status['first_original_host_ns']=proof['first_input_host_ns']
        status['input']=proof
        for n,h in PINS.items():require(digest(B3/n)==h,'original_route_pin')
        status['b3_pins']=PINS
        with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='eyes_concurrency_') as temp:
            root=Path(temp).resolve()
            save(root/'indices.json',dict(first_original_host_ns=status['first_original_host_ns'],
                pairs=[(ns,l,indices['cam1'][ns]) for ns,l in indices['cam0'].items()]))
            try:
                status.update(execute_pair(root))
                finish(root,cfg,indices,proof,status)
                rc=0
            finally:
                status['exit_validation']=load(root/'workers.json') if (root/'workers.json').is_file() else None
                if rc:
                    status['small_error_logs']={name:(root/(name+'.log')).read_text(errors='replace')[-1200:]
                        for name in ('vio','route') if (root/(name+'.log')).is_file()}
        status['temp_removed']=not root.exists()
    except Exception as exc:
        status['error']=type(exc).__name__+': '+str(exc)[:450]
    save(OUT/'并发摘要.json',status)
    print(json.dumps({k:v for k,v in status.items() if k not in ('input','default_preflight','b3_pins','vio')},
        allow_nan=False))
    return rc


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('role',choices=('run','vio','route'))
    p.add_argument('scratch',type=Path,nargs='?')
    a=p.parse_args()
    if a.role=='run':sys.exit(run())
    require(a.scratch is not None and a.scratch.resolve()==a.scratch and a.scratch.parent==Path('/dev/shm')
        and a.scratch.name.startswith('eyes_concurrency_'),'scratch_only')
    (vio_child if a.role=='vio' else route_child)(a.scratch)
