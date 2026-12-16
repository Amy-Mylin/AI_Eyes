"""上游位姿严格归属、单字段篡改拒绝和局部展示失效检查。"""
import copy
import json
import shutil
from pathlib import Path
from pose_register_v1 import verify_pose_input, verify_source_files

base=Path(__file__).resolve().parent
capture=base/'captures/20261109_165408'
pose=base.parent/'Main_Control/integration/results/moving_replay_with_route.json'
out=base/'evidence/live_update_v1/pose165408'
d,m,provenance=verify_pose_input(capture,pose)
assert len(d['frames'])==112
assert sum(r['pose_tracking']=='tracking' for r in d['frames'])==95
assert sum(r['pose_tracking']=='lost' for r in d['frames'])==14
assert sum(r['pose_tracking']=='initializing' for r in d['frames'])==3
rows=[json.loads(line) for line in (out/'frames.jsonl').read_text(encoding='utf8').splitlines()]
assert len(rows)==113 and rows[-1]['state']=='STOPPED' and rows[-1]['registered_points_current']==0
assert rows[-1]['epoch']==4 and rows[-1]['source_session']==d['source_session']
assert rows[-1]['source_time_domain']=='timestamp_domain.system_time'
assert all(r['registered_points_current']==0 for r in rows[:-1] if r['state']=='FROZEN')
assert all(not r['dynamic_clearing_supported'] and not r['live_actionable'] for r in rows[:-1])
assert any(r['state']=='REGISTERED' and r['registered_points_current']>0 for r in rows)
assert all(r['output_points_frame'].startswith('local_anchor_epoch_') for r in rows[:-1] if r['state']=='REGISTERED')
assert all('upstream_sensor_validity' in r and 'upstream_pose_quality' in r and
           'pose_evidence_valid_after_frame' in r for r in rows[:-1])

scratch=base/'evidence/live_update_v1/pose_negative_input.json'
cases={
 'sample_id':lambda x:x['frames'][1].update(sample_id='f99999'),
 'depth_frame_number':lambda x:x['frames'][1].update(depth_frame_number=999),
 'capture_timestamp_ms':lambda x:x['frames'][1].update(capture_timestamp_ms=1),
 'capture_time_domain':lambda x:x['frames'][1].update(capture_time_domain='other'),
 'calibration_version':lambda x:x['frames'][1].update(calibration_version='wrong'),
 'pose_reference_epoch':lambda x:x['frames'][1].update(pose_reference_epoch=99),
 'source_sha256':lambda x:x['source_sha256'].update(capture_manifest='0'*64),
 'source_session':lambda x:x.update(source_session='wrong'),
 'pose_valid_until':lambda x:x['frames'][1]['pose_result'].update(valid_until_ms=0),
 'pose_clock':lambda x:x['frames'][1]['pose_result'].update(depth_clock='other'),
 'pose_epoch_previous':lambda x:x['frames'][61]['pose_result'].update(previous_epoch=99),
 'pose_revoke_previous':lambda x:x['frames'][66]['pose_result'].update(revoke_previous=False),
 'reflection_matrix':lambda x:x['frames'][1]['pose_result']['T_anchor_camera'][0].__setitem__(0,-1.0),
 'eof_epoch':lambda x:x['events'][0].update(reference_epoch=3),
}
rejected=[]
for name,change in cases.items():
    candidate=copy.deepcopy(d);change(candidate)
    scratch.write_text(json.dumps(candidate,ensure_ascii=False),encoding='utf8')
    try:verify_pose_input(capture,scratch)
    except ValueError:rejected.append(name)
    else:raise AssertionError('未拒绝：'+name)
scratch.unlink()

# 在模块内临时复制原图后改一个字节，证明逐源帧SHA检查会拒绝；原记录只读。
tmp=base/'evidence/live_update_v1/source_tamper/20261109_165408'
tmp.mkdir(parents=True,exist_ok=True)
shutil.copy2(capture/'capture.json',tmp/'capture.json')
(tmp/'rgb').mkdir(exist_ok=True);(tmp/'depth').mkdir(exist_ok=True)
for entry in m['samples']:
    for kind in ('rgb','depth'):
        shutil.copy2(capture/kind/(entry['id']+'.png'),tmp/kind/(entry['id']+'.png'))
image=tmp/'rgb/f00000.png'
raw=image.read_bytes();image.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
try:
    verify_source_files(tmp)
except ValueError:
    rejected.append('source_rgb_file_modified')
else:
    raise AssertionError('来源帧改动未拒绝')
target=tmp.parent.resolve();workspace=base.resolve()
if not target.is_relative_to(workspace):
    raise RuntimeError('临时校验目录越出Scene_Capture，拒绝清理')
shutil.rmtree(target)
report={'schema':'scene-pose-check.v1','tracking':95,'lost':14,'initializing':3,'eof_revoked':True,
        'negative_cases_rejected':rejected,'source_hash_manifest':provenance['source_hash_manifest_sha256'],
        'scope':'real source file replay and tamper rejection; no device, GPU, navigation, or ground truth'}
(base/'evidence/live_update_v1/pose_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(report,ensure_ascii=False))
