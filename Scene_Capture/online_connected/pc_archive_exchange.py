"""盒端只读实拍原片，向电脑提供带校验的数据包，电脑结果仅进入独立复查目录。"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

from scan_session import MODULE
from route_notebook import SESSION,atomic_file,build_route,saved_route,notes
from export_metric_views import export
import numpy as np


ARCHIVE=MODULE/'results/online_connected'
EXCHANGE=MODULE/'results/pc_review_inputs'
REVIEW=MODULE/'results/wearable_routes_preview'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def original(name=None):
    folders=[ARCHIVE/name] if name and SESSION.fullmatch(name) else sorted(ARCHIVE.iterdir(),reverse=True) if not name else []
    for folder in folders:
        if not SESSION.fullmatch(folder.name) or not (folder/'room_rgbd.db3').is_file() or not (folder/'summary.json').is_file():continue
        summary=json.loads((folder/'summary.json').read_text())
        if summary.get('mode')=='live' and summary.get('phase')=='finished' and summary.get('graph'):return folder
    raise ValueError('找不到已结束且有原始彩深的扫描')


def find_result(name):
    source=original(name);route=build_route(source)
    for folder in sorted(REVIEW.glob('*_pc_refined_*'),key=lambda f:f.stat().st_mtime_ns,reverse=True):
        summary=folder/'summary.json';info=folder/'route_review/gaussian/model.json'
        if not summary.is_file() or not info.is_file():continue
        meta=json.loads(summary.read_text())
        if meta.get('original_capture')!=source.name or meta.get('original_map_version')!=route['map_version']:continue
        model=json.loads(info.read_text())
        ply=folder/'route_review/gaussian/scene.ply'
        if not ply.is_file() or ply.stat().st_size!=model['bytes']:continue
        note_file=folder/'route_review/annotations.json'
        revision=json.loads(note_file.read_text())['revision'] if note_file.is_file() else 0
        return dict(found=True,original=source.name,id=folder.name,map_version=model['original_map_version'],gaussian_sha=model['sha256'],
               notes_revision=revision,
               record=str(folder),gaussian='http://127.0.0.1:34748/gaussian.html?id='+folder.name,
               route='http://127.0.0.1:34748/routes.html?id='+folder.name)
    return dict(found=False,original=source.name)


def read_record_notes(name):
    if not SESSION.fullmatch(name):raise ValueError('扫描编号无效')
    folder=REVIEW/name;route=saved_route(folder,read_only=True)
    return notes(folder,route)


def saved_bundle(name):
    if not SESSION.fullmatch(name) or '_pc_refined_' not in name:raise ValueError('精修记录编号无效')
    folder=REVIEW/name;model=json.loads((folder/'route_review/gaussian/model.json').read_text())
    note=folder/'route_review/annotations.json'
    version=model['sha256']+'-'+(sha(note)[:12] if note.exists() else 'empty')
    store=EXCHANGE/'saved-models';store.mkdir(exist_ok=True,parents=True)
    with (store/(name+'.lock')).open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        target=store/(name+'-'+version[:12]+'-'+version.split('-')[-1])
        if not target.is_dir():
            with tempfile.TemporaryDirectory(dir=store) as temp:
                stage=Path(temp)/'record';stage.mkdir();file=stage/'result.tar'
                with tarfile.open(file,'w') as tar:tar.add(folder,arcname=name)
                atomic_file(stage/'manifest.json',dict(id=name,sha256=sha(file),bytes=file.stat().st_size,
                    path=str(target/'result.tar')));stage.rename(target)
    return json.loads((target/'manifest.json').read_text())


def bundle(name):
    folder=original(name);version=build_route(folder)['map_version'];EXCHANGE.mkdir(parents=True,exist_ok=True)
    raw=(folder/'room_rgbd.db3').stat();token=hashlib.sha256(f'{version}/{raw.st_size}/{raw.st_mtime_ns}/{sha(folder/"calibration.json")}'.encode()).hexdigest()[:16]
    dest=EXCHANGE/(folder.name+'-'+token)
    with (EXCHANGE/(folder.name+'.lock')).open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=EXCHANGE) as tmp:
                work=Path(tmp);pending=work/'bundle';pending.mkdir()
                data=work/'data';export(folder,folder,data)
                packed=pending/'views.tar'
                with tarfile.open(packed,'w') as archive:archive.add(data,arcname='data')
                info=dict(source=folder.name,map_version=version,key=token,remote_archive=str(dest/'views.tar'),
                          original_directory=str(folder),sha256=sha(packed),bytes=packed.stat().st_size)
                atomic_file(pending/'manifest.json',info);pending.rename(dest)
    return json.loads((dest/'manifest.json').read_text())


def update_parent(original_copy,source,witnesses):
    if not witnesses or not original_copy.is_dir():return None
    route=saved_route(original_copy)
    if witnesses['map_version']!=route['map_version'] or witnesses['session']!=source.name:raise ValueError('补回机位的父地图版本不一致')
    from box_recorded_frames import recording_index
    index,_=recording_index(source);nodes={r['frame'] for r in route['points']}
    positioned={r['frame'] for r in map(json.loads,(source/'tracking.jsonl').read_text().splitlines()) if r['tracking']}
    path=original_copy/'route_review/recovery.json'
    old=json.loads(path.read_text()) if path.is_file() else dict(run=str(original_copy),source=str(source),map_version=route['map_version'],accepted=[],target_frame_ids=[])
    if old['map_version']!=route['map_version']:raise ValueError('复查页上已有其他版本的机位')
    accepted={r['frame']:r for r in old['accepted']};disputes=set(old.get('common_disagreement',[]));before=len(accepted)
    for r in witnesses['accepted']:
        n=r['frame'];anchors=set(r['anchors']);matrix=np.asarray(r['pose']).reshape(4,4)
        if n in positioned:continue
        if (n not in index or abs(r['stamp_s']-index[n][0]/1000)>1e-5 or len(anchors)<2 or not anchors<=nodes or
            not np.isfinite(matrix).all() or not np.allclose(matrix[3],[0,0,0,1]) or r['anchor_difference_m']>.11 or r['anchor_difference_deg']>5):
            raise ValueError('补回机位的来源、标定或双锚点证据不符')
        if n in accepted:
            existing=np.asarray(accepted[n]['pose']).reshape(4,4)
            d=np.linalg.norm(existing[:3,3]-matrix[:3,3])
            ang=np.degrees(np.arccos(np.clip((np.trace(existing[:3,:3].T@matrix[:3,:3])-1)*.5,-1.,1.)))
            if d>.11 or ang>5:disputes.add(n)
        else:accepted[n]=r
    target=set(witnesses['target_ids'])
    if 'target_frame_ids' in old:
        target.update(old['target_frame_ids']);old.update(target_frame_ids=sorted(target),target_frames=len(target))
    else:old['target_frames']=None
    old.update(accepted=list(accepted.values()),common_disagreement=sorted(disputes),confirmed_count=len(accepted)-len(disputes))
    atomic_file(path,old)
    return dict(added=len(accepted)-before,confirmed=old['confirmed_count'],pending=len(disputes))


def publish(name,digest):
    if not SESSION.fullmatch(name) or '_pc_refined_' not in name or not re.fullmatch('[0-9a-f]{64}',digest):
        raise ValueError('精修编号或校验值无效')
    package=EXCHANGE/(digest+'.tar');REVIEW.mkdir(parents=True,exist_ok=True)
    if sha(package)!=digest:raise ValueError('上传文件校验不符')
    destination=REVIEW/name
    with (EXCHANGE/(name+'.publish.lock')).open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(dir=REVIEW) as tmp:
            with tarfile.open(package) as t:
                if any(m.name.split('/')[0]!=name or not (m.isfile() or m.isdir()) for m in t):
                    raise ValueError('结果包包含扫描目录以外的内容')
                t.extractall(tmp,filter='data')
            stage=Path(tmp)/name;summary=json.loads((stage/'summary.json').read_text())
            parent=original(summary['original_capture'])
            if summary.get('mode')!='pc_refined' or summary.get('source_capture')!=str(parent) or summary.get('original_map_version')!=build_route(parent)['map_version']:
                raise ValueError('精修数据与原记录身份不相符')
            route=saved_route(stage);gaussian=stage/'route_review/gaussian'
            info=json.loads((gaussian/'model.json').read_text())
            if info['source']!=name or info['original_map_version']!=route['map_version'] or sha(gaussian/'scene.ply')!=info['sha256']:
                raise ValueError('高斯与精修记录不符')
            if (stage/'textured.glb').read_bytes()[:4]!=b'glTF':raise ValueError('贴图模型不完整')
            witness_file=stage/'route_review/anchors-in-parent.json'
            supplied=json.loads(witness_file.read_text()) if witness_file.is_file() else None
            proposal_file=stage/'route_review/object-candidates.json'
            proposals=json.loads(proposal_file.read_text()) if proposal_file.is_file() else None
            if proposals and (proposals.get('session')!=name or proposals.get('map_version')!=route['map_version']):
                raise ValueError('物品建议与精修记录的版本不符')
            reused=destination.is_dir()
            if reused:
                if saved_route(destination)['map_version']!=route['map_version']:raise ValueError('该编号已有不同几何')
                if supplied:atomic_file(destination/'route_review/anchors-in-parent.json',supplied)
                if proposals:atomic_file(destination/'route_review/object-candidates.json',proposals)
            else:stage.rename(destination)
        original_copy=REVIEW/parent.name
        alternate=original_copy/'route_review/gaussian'
        if original_copy.is_dir() and not alternate.exists():
            with tempfile.TemporaryDirectory(dir=original_copy/'route_review') as tmp:
                place=Path(tmp)/'gaussian';place.mkdir()
                src=destination/'route_review/gaussian'
                for f in src.iterdir():
                    if f.name!='model.json':
                        try:os.link(f,place/f.name)
                        except OSError:shutil.copy2(f,place/f.name)
                alternate_info=json.loads((src/'model.json').read_text())
                alternate_info.update(source=parent.name,original_map_version=saved_route(original_copy)['map_version'])
                atomic_file(place/'model.json',alternate_info);place.rename(alternate)
        parent_result=update_parent(original_copy,parent,supplied)
        if parent_result:
            try:
                from gap_movie import build
                build(original_copy)
            except (ImportError,OSError,ValueError,RuntimeError,TimeoutError) as e:
                atomic_file(original_copy/'route_review/gap-movie-error.json',{'reason':str(e)})
    return dict(id=name,original=parent.name,record=str(destination),reused=reused,
                original_review=parent_result,object_candidates=len(proposals['candidates']) if proposals else 0,
                route='http://127.0.0.1:34748/routes.html?id='+name,gaussian='http://127.0.0.1:34748/gaussian.html?id='+name)


if __name__=='__main__':
    parser=argparse.ArgumentParser();cmd=parser.add_subparsers(dest='action',required=True)
    b=cmd.add_parser('export');b.add_argument('--session')
    f=cmd.add_parser('find');f.add_argument('--session')
    get=cmd.add_parser('get-result');get.add_argument('record')
    ns=cmd.add_parser('notes');ns.add_argument('record')
    q=cmd.add_parser('publish');q.add_argument('record');q.add_argument('sha256')
    a=parser.parse_args()
    if a.action=='find':result=find_result(a.session)
    elif a.action=='notes':result=read_record_notes(a.record)
    elif a.action=='get-result':result=saved_bundle(a.record)
    elif a.action=='export':result=bundle(a.session)
    else:result=publish(a.record,a.sha256)
    print(json.dumps(result,ensure_ascii=False),flush=True)
