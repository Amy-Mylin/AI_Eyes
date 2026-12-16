"""从原采集目录读取已结束的实拍，在独立复查目录保存副本和后续标注。"""
from pathlib import Path
import json
import os
import shutil
import tempfile
import threading
from route_notebook import SESSION,atomic_file


IMPORT_LOCK=threading.Lock()


def retain_asset(source,dest):
    if not source.is_file() or dest.exists():return
    try:os.link(source,dest)
    except OSError:shutil.copy2(source,dest)


def sync_latest(archive,results,limit=2):
    source=Path(archive).resolve();root=Path(results).resolve()
    if root==source or root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError('复查目录与原采集目录需相互独立')
    root.mkdir(parents=True,exist_ok=True);sessions=[]
    with IMPORT_LOCK:
        for folder in sorted(source.iterdir(),reverse=True):
            if not SESSION.fullmatch(folder.name) or not (folder/'room_rgbd.db3').is_file():continue
            meta=folder/'summary.json'
            if not meta.is_file():continue
            summary=json.loads(meta.read_text())
            if summary.get('mode')!='live' or summary.get('phase')!='finished' or not summary.get('graph'):continue
            dest=root/folder.name
            if not dest.exists():
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    stage=Path(tmp)/folder.name;stage.mkdir()
                    for name in ('tracking.jsonl','graph.json','progress.json','registered-calibration.yaml','camera.jpg',
                                 'surface-state.json','texture-state.json','source-calibration.json','calibration.json'):
                        if (folder/name).is_file():shutil.copy2(folder/name,stage/name)
                    graph=json.loads((stage/'graph.json').read_text());cloud=graph['cloud']
                    if Path(cloud).name!=cloud:raise ValueError('原点云文件名无效')
                    for name in (cloud,'final.ply','surface.ply','textured.glb','textured-coverage.glb'):
                        retain_asset(folder/name,stage/name)
                    for sub in ('texture-input','coverage-input','route_review'):
                        if (folder/sub).is_dir():shutil.copytree(folder/sub,stage/sub)
                    summary=dict(summary,source_capture=str(folder),review_copy=True)
                    atomic_file(stage/'summary.json',summary)
                    stage.rename(dest)
            else:
                local=json.loads((dest/'summary.json').read_text())
                if not local.get('review_copy') or Path(local.get('source_capture','')).resolve()!=folder:
                    raise ValueError('复查编号已被其他来源使用')
                # 有的模型在第一次同步时仍在贴图，仅补齐后来完成的不可变产物。
                graph=json.loads((dest/'graph.json').read_text())
                fresh=json.loads((folder/'graph.json').read_text())
                if graph['poses']==fresh['poses']:
                    for name in ('surface.ply','textured.glb','textured-coverage.glb'):
                        retain_asset(folder/name,dest/name)
                    for sub in ('texture-input','coverage-input'):
                        if not (dest/sub).exists() and (folder/sub/'registered/metadata.json').is_file():
                            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                                added=Path(tmp)/sub;shutil.copytree(folder/sub,added);added.rename(dest/sub)
                    for attr in ('surface','textured'):
                        if fresh.get(attr) and (dest/fresh[attr]).is_file():graph[attr]=fresh[attr]
                    if graph!=json.loads((dest/'graph.json').read_text()):atomic_file(dest/'graph.json',graph)
            sessions.append(dest.name)
            if len(sessions)>=limit:break
    return sessions
