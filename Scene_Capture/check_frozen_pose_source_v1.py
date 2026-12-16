"""冻结生产包与显式镜像的来源负例；只写Scene_Capture临时文件。"""
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile
from pose_register_v1 import (verify_pose_input,verify_frozen_members,verify_source_files,
    FROZEN_PRODUCER_SHA256,BUNDLE_SOURCE_MEMBERS,sha)

base=Path(__file__).resolve().parent
capture=base/'captures/20261109_165408'
pose=base.parent/'Main_Control/integration/results/moving_replay_with_route.json'
bundle=base.parent/'Main_Control/integration/bundles/control_stack_replay_20261109.zip'
scratch=base/'evidence/live_update_v1/frozen_source_temp'
scratch.mkdir(parents=True,exist_ok=True)
rejected=[]

def must_reject(label,call):
    try:call()
    except (ValueError,KeyError,FileNotFoundError):rejected.append(label)
    else:raise AssertionError('未拒绝：'+label)

d,m,provenance=verify_pose_input(capture,pose,producer_bundle=bundle)
assert provenance['verification_mode']=='frozen_producer_bundle'
assert provenance['producer_bundle']['bundle_sha256']==FROZEN_PRODUCER_SHA256
assert len(provenance['producer_bundle']['members'])==8

# 用冻结包只读成员哈希建立八项全匹配的严格分支测试基线；不执行包内代码。
with ZipFile(bundle) as z:
    frozen_digests={name:hashlib.sha256(z.read(member)).hexdigest()
                    for name,member in BUNDLE_SOURCE_MEMBERS.items()}
assert frozen_digests==d['source_sha256']
baseline=verify_pose_input(capture,pose,
    current_source_hash_resolver=lambda name,path:frozen_digests[name])[2]
assert baseline['verification_mode']=='current_worktree_hash_resolver_injected_test_only'

# 只在模块临时副本模拟guidance这一项变化；其他七项仍用冻结成员哈希。
control=base.parent/'Main_Control/guidance_control/control.py'
changed=scratch/'changed_control.py'
changed.write_bytes(control.read_bytes()+b'\n# simulated unrelated change\n')
overrides={'guidance_control':changed}
def one_changed_resolver(name,path):
    return sha(path) if name=='guidance_control' else frozen_digests[name]
try:
    verify_pose_input(capture,pose,current_source_overrides=overrides,
        current_source_hash_resolver=one_changed_resolver)
except ValueError as exc:
    guidance_error=str(exc)
    if guidance_error!='位姿输入来源哈希不匹配：guidance_control':
        raise AssertionError('未精确定位guidance单项变化：'+guidance_error)
    rejected.append('simulated_guidance_only_changed')
else:
    raise AssertionError('guidance单项变化未拒绝')
frozen_after_change=verify_pose_input(capture,pose,producer_bundle=bundle,
    current_source_overrides=overrides)[2]
assert frozen_after_change['verification_mode']=='frozen_producer_bundle'

tampered=scratch/'tampered_bundle.zip'
raw=bundle.read_bytes();tampered.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
must_reject('bundle_bytes_changed',lambda:verify_pose_input(capture,pose,producer_bundle=tampered))

with ZipFile(bundle) as z:
    manifest=json.loads(z.read('bundle_manifest.json'))
    class BadMember:
        def namelist(self):return z.namelist()
        def read(self,name):
            data=z.read(name)
            return data+b'\n# changed frozen member' if name=='app/Main_Control/guidance_control/control.py' else data
    must_reject('frozen_member_vs_pose_hash',lambda:verify_frozen_members(
        BadMember(),manifest,d['source_sha256'],capture,'20261109_165408'))

mirror=scratch/'arbitrary_mirror_name'
mirror.mkdir(exist_ok=True)
shutil.copy2(capture/'capture.json',mirror/'capture.json')
for kind in ('rgb','depth'):
    (mirror/kind).mkdir(exist_ok=True)
    for source in (capture/kind).glob('*.png'):
        shutil.copy2(source,mirror/kind/source.name)
must_reject('mirror_missing_explicit_origin',lambda:verify_pose_input(mirror,pose,producer_bundle=bundle))
must_reject('mirror_wrong_origin',lambda:verify_pose_input(mirror,pose,producer_bundle=bundle,
    source_capture_origin='E:/wrong/source'))
mapped=verify_pose_input(mirror,pose,producer_bundle=bundle,source_capture_origin=d['source_capture'])[2]
assert mapped['original_source_capture_path']==d['source_capture']
assert Path(mapped['actual_capture_path'])==mirror.resolve()
assert mapped['source_session']==d['source_session']
image=mirror/'rgb/f00000.png';original=image.read_bytes();image.write_bytes(original[:-1]+bytes([original[-1]^1]))
must_reject('mirror_rgb_changed',lambda:verify_pose_input(mirror,pose,producer_bundle=bundle,
    source_capture_origin=d['source_capture']))
image.write_bytes(original)
manifest_file=mirror/'capture.json';original_manifest=manifest_file.read_text(encoding='utf8')
candidate=json.loads(original_manifest);candidate['depth_scale_m']+=.0001
manifest_file.write_text(json.dumps(candidate,ensure_ascii=False),encoding='utf8')
must_reject('mirror_capture_manifest_changed',lambda:verify_pose_input(mirror,pose,producer_bundle=bundle,
    source_capture_origin=d['source_capture']))
manifest_file.write_text(original_manifest,encoding='utf8')

source_manifest=json.loads((base/'evidence/pose_source_hashes_v1.json').read_text(encoding='utf8'))
source_manifest['files']=source_manifest['files'][:-1]
short=scratch/'short_source_hashes.json';short.write_text(json.dumps(source_manifest,ensure_ascii=False),encoding='utf8')
must_reject('local_frame_hash_list_incomplete',lambda:verify_pose_input(capture,pose,
    source_hash_manifest=short,producer_bundle=bundle))

target=scratch.resolve()
if not target.is_relative_to(base.resolve()):raise RuntimeError('临时目录超出模块，拒绝清理')
shutil.rmtree(target)
report={'schema':'scene-frozen-producer-check.v1','mode':'frozen_producer_bundle',
    'bundle_sha256':FROZEN_PRODUCER_SHA256,'bundle_members_checked':8,
    'mirror_original_path':mapped['original_source_capture_path'],
    'mirror_actual_path_tested':mapped['actual_capture_path'],
    'mirror_capture_id':'20261109_165408','mirror_session':mapped['source_session'],
    'negative_cases_rejected':rejected,'current_code_simulation_only':True,
    'strict_baseline_all_eight_frozen_member_hashes_match':True,
    'strict_baseline_mode':baseline['verification_mode'],
    'simulated_only_changed_member':'guidance_control',
    'simulated_guidance_error':guidance_error,
    'frozen_mode_after_guidance_simulation':frozen_after_change['verification_mode'],
    'hash_resolver_scope':'test injection only; production default still reads current worktree files',
    'upstream_files_modified':False,'algorithm_recomputed':False,
    'verification_implementation_sha256':{
        'pose_register_v1.py':sha(base/'pose_register_v1.py'),
        'live_update.py':sha(base/'live_update.py')}}
out=base/'evidence/live_update_v1/frozen_source_check.json'
out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(report,ensure_ascii=False))
