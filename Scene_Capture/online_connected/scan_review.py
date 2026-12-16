"""采后复查按地图版本发布，原始位姿、照片和人工标注分别保存。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from route_notebook import atomic_file,build_route


def checked_version(folder,result):
    route=build_route(folder)
    sources={folder.resolve()}
    summary=json.loads((folder/'summary.json').read_text())
    if summary.get('review_copy') and Path(summary['source_capture']).name==folder.name:
        sources.add(Path(summary['source_capture']).resolve())
    if result.get('map_version')!=route['map_version'] or Path(result['run']).resolve() not in sources:
        raise ValueError('采后结果所属地图与这份记录不符')
    return route['map_version']


def same_content(a,b):
    if a.stat().st_size!=b.stat().st_size:return False
    def digest(p):
        h=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        return h.digest()
    return digest(a)==digest(b)


def retain(source,target):
    source=Path(source);target=Path(target)
    if target.exists():
        if not same_content(source,target):raise ValueError('目标已有另一份已存成果 '+str(target))
    else:
        try:os.link(source,target)
        except OSError:shutil.copy2(source,target)
    return str(target)


def publish_photos(folder,derived):
    original=json.loads((folder/'graph.json').read_text())
    photo_graph=json.loads((derived/'graph.json').read_text())
    if sorted(original['poses'])!=sorted(photo_graph['poses']) or not same_content(folder/'surface.ply',derived/'surface.ply'):
        raise ValueError('优化贴图与原始表面不符')
    version=build_route(folder)['map_version'];target=folder/'coverage-input'
    if target.exists():
        if json.loads((target/'map-origin.json').read_text()).get('map_version')!=version:
            raise ValueError('已有补充照片属于其他地图')
    else:
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            staging=Path(temp)/'coverage-input'
            shutil.copytree(derived/'texture-input',staging,copy_function=retain)
            atomic_file(staging/'map-origin.json',dict(map_version=version,source=folder.name))
            staging.rename(target)
    retain(derived/'textured.glb',folder/'textured-coverage.glb')


def publish_checked(folder,derived):
    evidence=json.loads((derived/'recovery.json').read_text())
    version=checked_version(folder,evidence)
    root=folder/'route_review';root.mkdir(exist_ok=True)
    current=root/'recovery.json'
    old=json.loads(current.read_text()) if current.is_file() else {}
    fragments=derived/'local-sections.json'
    if fragments.is_file():
        reviewed=json.loads(fragments.read_text())
        if reviewed.get('map_version')!=version or reviewed['run']!=folder.name:raise ValueError('片段批次不符')
        target=root/'fragments'
        if target.exists() and json.loads((target/'local-sections.json').read_text()).get('map_version')!=version:
            raise ValueError('已有独立片段属于另一版地图')
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=root) as temp:
                staging=Path(temp)/'fragments';staging.mkdir()
                for item in reviewed['sections']:
                    name=f"local-{item['group']}-{item['section']}.ply"
                    if item['asset']!=name or not (derived/name).is_file():raise ValueError('缺少片段文件')
                    retain(derived/name,staging/name)
                atomic_file(staging/'local-sections.json',reviewed)
                staging.rename(target)
        # 局部形状可单独保留；新增房间机位须通过本批原片留出检查。
        checks=evidence.get('held_recovered',[])
        if evidence.get('extra_paths') and (len(checks)<3 or any(
                v['distance_m']>.15 or v['angle_deg']>6. for v in checks)):
            evidence=dict(evidence,extra_paths_published=0,accepted=[r for r in evidence['accepted']
                                      if r.get('method')!='two_disjoint_temporal_RGBD_paths'])
    if old.get('map_version')==version:
        old_frames={r['frame'] for r in old['accepted']};new_frames={r['frame'] for r in evidence['accepted']}
        if new_frames<old_frames:return
        if not old_frames<=new_frames:raise ValueError('复查结果有差异，保留先前已发布版本')
    atomic_file(current,evidence)


def review(source,folder):
    from types import SimpleNamespace
    import recover_keyviews
    import gap_observations
    root=folder/'route_review';root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        direct=Path(temp)/'direct';fragments=Path(temp)/'sections'
        recover_keyviews.main(SimpleNamespace(source=source,run=folder,output=direct,width=640,features=700,
                                               minimum_gap=2.,candidates=26,hz=6.))
        publish_checked(folder,direct)
        data=json.loads((direct/'recovery.json').read_text())
        if data['target_frames']:
            gap_observations.run(source,folder,direct/'recovery.json',fragments,6.)
            publish_checked(folder,fragments)
    try:
        from gap_movie import build
        build(folder)
    except (ImportError,OSError,ValueError,RuntimeError,TimeoutError) as e:
        atomic_file(root/'gap-movie-error.json',{'reason':str(e)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['review','publish-photos','publish-checked'])
    p.add_argument('folder',type=Path);p.add_argument('source',type=Path)
    opt=p.parse_args();folder=opt.folder.resolve();source=opt.source.resolve()
    if opt.operation=='review':review(source,folder)
    elif opt.operation=='publish-photos':publish_photos(folder,source)
    else:publish_checked(folder,source)
