"""从213545原始记录复制连续真实抽样；原帧号/时间/控制事件保持不变。"""
import json
import shutil
from pathlib import Path
from live_update import hash_file

base=Path(__file__).resolve().parent
source=base/'captures/20261109_213545_dynamic'
dest=base/'fixtures/213545_v1'
dest.mkdir(parents=True,exist_ok=True)
(dest/'samples').mkdir(exist_ok=True)
original=json.loads((source/'result.json').read_text(encoding='utf8'))
files=sorted((source/'samples').glob('*.npz'))
files=[p for p in files if 1538 <= int(p.stem[1:]) <= 1688]
if len(files)<20:
    raise ValueError('真实连续抽样缺失')
selected_versions={int(p.stem[1:]) for p in files}
rows=[r for r in original['frames'] if r['version'] in selected_versions]
start,end=rows[0]['capture_epoch'],rows[-1]['capture_epoch']
events=[e for e in original['display'] if e.get('event') in ('user_started_movement_steps','user_reset_reference')
        and start <= e['server_received'] <= end]
if not any(e['event']=='user_started_movement_steps' for e in events):
    raise ValueError('裁剪段缺 BEGIN 事件')
trim={k:original[k] for k in ('scope','intrinsics','depth_scale','status')}
trim.update(frames=rows,display=events,fixture_scope='213545原始连续抽样；其他时段及完整DB3未复制')
(dest/'result.json').write_text(json.dumps(trim,ensure_ascii=False,indent=2),encoding='utf8')
full_manifest=json.loads((base/'evidence/surface_v1/manifest.json').read_text(encoding='utf8'))
source_info={'capture_id':'20261109_213545_dynamic','fixture_id':'213545_v1',
    'original_capture_result_sha256':hash_file(source/'result.json'),
    'original_raw_db3_sha256':next(x['sha256'] for x in full_manifest['source_files'] if x['path'].endswith('source.db3')),
    'raw_camera_info':full_manifest['db3_camera_info'],'tf_ref_0':full_manifest['db3_tf_ref_0'],
    'tf_direction':'topic ref_0 only; not asserted as verified depth-to-color',
    'color_intrinsics':trim['intrinsics'],'depth_scale_m':trim['depth_scale'],'aligned_to':'color',
    'raw_timestamp_domain':'matched original DB3 metadata'}
(dest/'source_info.json').write_text(json.dumps(source_info,ensure_ascii=False,indent=2),encoding='utf8')
frame_rows={r['version']:r for r in (json.loads(line) for line in
    (base/'evidence/surface_v1/frames.jsonl').read_text(encoding='utf8').splitlines())}
with (dest/'frame_metadata.jsonl').open('w',encoding='utf8') as f:
    for row in rows:
        old=frame_rows[row['version']]
        f.write(json.dumps({'version':row['version'],'color_frame_id':old['color_frame_id'],
            'depth_domain':old['original_timestamp_domain']['depth'],
            'rgb_domain':old['original_timestamp_domain']['rgb']},ensure_ascii=False)+'\n')
manifest_files=[]
for p in files:
    for original_path in (p,p.with_suffix('.jpg')):
        copied=dest/'samples'/original_path.name
        shutil.copy2(original_path,copied)
        digest=hash_file(original_path)
        if hash_file(copied)!=digest:
            raise ValueError('复制哈希不一致：'+original_path.name)
        manifest_files.append({'path':'samples/'+copied.name,'sha256':digest,
                               'original_path':str(original_path.relative_to(base)).replace('\\','/')})
for name in ('result.json','source_info.json','frame_metadata.jsonl'):
    manifest_files.append({'path':name,'sha256':hash_file(dest/name)})
manifest={'schema':'scene-live-fixture.v1','original_capture':'20261109_213545_dynamic',
          'sample_count':len(files),'version_min':min(selected_versions),'version_max':max(selected_versions),
          'control_events':[e['event'] for e in events],'files':manifest_files}
(dest/'fixture_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
(dest/'README.md').write_text('213545真实连续抽样小夹具，保留原始帧号、时间与BEGIN事件；用于同一live_update.py文件入口。未复制完整DB3，不能代表现场运行。\n',encoding='utf8')
print(json.dumps({'dest':str(dest),'samples':len(files),'events':manifest['control_events']},ensure_ascii=False))
