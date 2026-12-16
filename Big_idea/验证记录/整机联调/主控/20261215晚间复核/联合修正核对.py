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

# 原脚本把输入指纹与早版记录固定比较。联合复跑时只替换这一处历史版本比较，
# 用当前执行时选中的检查器、输入、两个独立的修正版记录交叉核对。
import runpy,asyncio,sys
c1=jr/'C①/上盒前核查'
d=runpy.run_path(str(c1/'定点复核.py'))
old=read(c1/'定点结果.json')
f=d['run'].__globals__
def in_memory_runtime():
 j=d['joint'].run_joint()
 assert j['source_sha256']['route_check']['sha256']==sha(z/'checked.py')
 assert not j['movement_permission'] and not j['live_actionable']
 assert all(v['task_reason']=='body_direction_unverified' and not v['actionable'] for v in j['real_capture'])
 assert all(not v['live_actionable'] and not v['movement_permission'] for v in j['synthetic'])
 return dict(checker=sha(z/'checked.py'),receiver=sha(u/'stationary_stop_adapter.py'),real=j['real_capture'],queue=len(j['queue']),synthetic=[(v['stage'],v.get('actionable'),v.get('task_reason')) for v in j['synthetic']])
f['runtime']=in_memory_runtime
r=asyncio.run(d['run']())

r=json.loads(json.dumps(r))
assert not r['failed_variants'] and not r['wrong_session_action']
assert r['variants']==read(cross/'v3/verification.json')['c1_receipt_cases']
assert r['races']==read(jr/'B②/原地联调候选/C①定点复跑.json')['races']
print(json.dumps(dict(original_failures=old['failed_variants'],
    original_wrong_session_count=len(old['wrong_session_action']),
    new_failures=r['failed_variants'],new_wrong_session_count=len(r['wrong_session_action']),
    test_file_sha256=sha(c1/'定点复核.py'),original_tests=len(r['original']),
    held_lock_tests=len(r['locks']),checks={k:[v['logical'],v['why']] for k,v in r['variants'].items()},
    acknowledgement_order=r['ordering'],interrupt_tests=r['races'],active_swap=r['active_swap'],
    runtime=r['runtime'],movement_permission=False,live_actionable=False),ensure_ascii=False,indent=2))
