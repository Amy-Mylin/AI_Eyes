"""按真实坐标组列出全部局部段和跨段对齐结果，独立区域可单独查看。"""
import json,re
from pathlib import Path
from urllib.parse import parse_qs,urlparse
from refine_snapshots import committed_records


def coverage_models(folder):
    records=committed_records(folder)
    epochs={}
    for row in records:epochs.setdefault(row["epoch"],[]).append(row)
    items=[]
    for path in sorted(folder.glob("epoch-*.ply"),key=lambda p:int(p.stem.split("-")[-1])):
        epoch=int(path.stem.split("-")[-1]);source=epochs.get(epoch,[])
        items.append(dict(key=f"epoch-{epoch}",file=str(path),root=f"epoch-{epoch}",format="ply",
            label=f"原始局部段 {epoch} · {len(source)} 张关键帧",observed_ms=max((r["rgb_t_ms"] for r in source),default=0),
            scope="local_segment",view_pose=None))
    atlas=folder/"alignment/atlas.json"
    manifest=json.loads(atlas.read_text(encoding="utf8")) if atlas.exists() else {}
    if manifest.get("capture_id") not in (None,folder.name):return dict(capture_id=folder.name,items=items)
    for group in manifest.get("groups",[]):
        name=group.get("file")
        if not name or Path(name).name!=name:continue
        path=folder/"alignment"/name
        if not path.exists():continue
        times=[r["rgb_t_ms"] for r in records if r["stem"] in group["stems"]]
        items.insert(0,dict(key=f"group-{group['id']}",file=str(path),root=f"group-{group['id']}-{group['stems'][0]}",format="ply",
            label=f"对齐组 {group['id']} · 来源段 "+"/".join(map(str,group["epochs"]))+f" · {group['keyframes']} 张关键帧",
            observed_ms=max(times,default=0),scope="aligned_group",view_pose=group.get("view_pose"),quality=group["quality"]))
    items.sort(key=lambda item:(0 if item['key'].startswith('group-') else 1,int(item['key'].split('-')[-1])))
    return dict(capture_id=folder.name,keyframes=len(records),epochs=len(epochs),alignment_groups=len(manifest.get("groups",[])),
        pending_bridges=manifest.get("pending_bridges",[]),items=items)


def handle_coverage(handler,route,key,folder):
    if route=="/"+key+"/coverage":
        manifest=coverage_models(folder)
        manifest["items"]=[{k:v for k,v in item.items() if k!="file"} for item in manifest["items"]]
        handler.send_data("application/json",json.dumps(manifest,ensure_ascii=False).encode());return True
    if route not in ("/"+key+"/coverage-model","/"+key+"/coverage-bytes"):return False
    query=parse_qs(urlparse(handler.path).query);selected=query.get("key",[""])[0]
    item=next((item for item in coverage_models(folder)["items"] if item["key"]==selected),None)
    if item is None:handler.send_error(404);return True
    path=Path(item["file"]);revision=str(path.stat().st_mtime_ns)
    if route.endswith("/coverage-bytes"):
        if query.get("rev")!=[revision]:handler.send_error(409);return True
        handler.send_data("application/octet-stream",path.read_bytes());return True
    with path.open("rb") as stream:header=stream.read(2048)
    count=re.search(rb"element vertex ([0-9]+)\n",header)
    result={k:v for k,v in item.items() if k!="file"}
    result.update(revision=revision,capture_id=folder.name,gaussians=int(count[1]) if count else 0)
    handler.send_data("application/json",json.dumps(result,ensure_ascii=False).encode());return True


def handle_alignment_upload(handler,route,key,current):
    if route!="/"+key+"/alignment-upload":return False
    import os,math
    query=parse_qs(urlparse(handler.path).query)
    name=query.get("run",[current.name])[0]
    folder=current.parent/name
    if not re.fullmatch(r"[A-Za-z0-9_-]+",name) or folder.resolve().parent!=current.parent.resolve() or not folder.is_dir():
        handler.send_error(400);return True
    length=int(handler.headers.get("Content-Length","0"))
    if length<=0 or length>200_000_000:handler.send_error(413);return True
    data=handler.rfile.read(length)
    target=folder/"alignment";target.mkdir(exist_ok=True)
    kind=query.get("kind",[""])[0]
    if kind=="model":
        filename=query.get("file",[""])[0]
        if not re.fullmatch(r"aligned-[0-9]+-group-[0-9]+\.ply",filename):handler.send_error(400);return True
        header,separator,body=data.partition(b"end_header\n")
        count=re.search(rb"element vertex ([0-9]+)\n",header);fields=re.findall(rb"property float [^\n]+",header)
        if not separator or not count or len(body)!=int(count[1])*len(fields)*4:handler.send_error(400);return True
        path=target/filename
        if path.exists() and path.read_bytes()!=data:handler.send_error(409);return True
        temporary=target/(filename+".tmp");temporary.write_bytes(data);os.replace(temporary,path)
    elif kind=="manifest":
        atlas=json.loads(data)
        records={record["stem"] for record in committed_records(folder)}
        seen=[]
        for group in atlas["groups"]:
            seen.extend(group["stems"])
            filename=group.get("file")
            if filename and (Path(filename).name!=filename or not (target/filename).is_file()):
                handler.send_error(409);return True
        if len(seen)!=len(set(seen)) or not set(seen)<=records:handler.send_error(400);return True
        previous=target/'atlas.json'
        if previous.exists() and json.loads(previous.read_text(encoding='utf8')).get('source_keyframes',0)>atlas['source_keyframes']:
            handler.send_data('text/plain',b'kept newer atlas');return True
        atlas["capture_id"]=folder.name
        temporary=target/"atlas.tmp";temporary.write_text(json.dumps(atlas,ensure_ascii=False),encoding="utf8")
        os.replace(temporary,target/"atlas.json")
    else:handler.send_error(400);return True
    handler.send_data("text/plain",b"OK");return True

