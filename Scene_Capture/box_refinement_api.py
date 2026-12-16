"""电脑精修任务接口，仅处理用户在采集页明确排队的采集记录。"""
import io
import json
import os
import re
import tarfile
import time
import threading
from pathlib import Path
from urllib.parse import parse_qs,urlparse
from refine_snapshots import create_snapshot,committed_records


class RefinementAPI:
    def __init__(self,results):
        self.results=results.resolve()
        self.worker_seen=0.
        self.snapshot_lock=threading.Lock()

    def maybe_snapshot(self,folder,key):
        marker=folder.parent/(folder.name+'.parallel.json')
        if not marker.exists() or not self.snapshot_lock.acquire(blocking=False):return
        try:
            previous=folder/'refine-request.json'
            prior=json.loads(previous.read_text()) if previous.exists() else {}
            records=committed_records(folder)
            complete=(folder/'summary.json').exists()
            final_needed=complete and prior and not prior.get('final',False)
            if len(records)<5 or (len(records)<=prior.get('keyframe_count',0) and not final_needed):return
            started=json.loads(marker.read_text())['started_ms']
            if not complete and time.time()*1000-prior.get('requested_ms',started)<30000:return
            if not complete and len(records)-prior.get('keyframe_count',0)<5:return
            create_snapshot(folder,key,streaming=True)
        finally:self.snapshot_lock.release()

    def folder(self,name):
        if not re.fullmatch(r"[A-Za-z0-9_-]+",name):raise ValueError("采集编号无效")
        folder=self.results/name
        if folder.resolve().parent!=self.results or not folder.is_dir():raise ValueError("采集记录不存在")
        return folder

    def state(self,folder):
        path=folder/"refine-state.json"
        state=json.loads(path.read_text()) if path.exists() else {}
        request=folder/'refine-request.json'
        if request.exists():
            pending=json.loads(request.read_text())
            if state.get('request_id')!=pending['request_id']:
                return dict(phase="新快照等待电脑处理",request_id=pending['request_id'],keyframes=pending.get('keyframe_count'))
        return state

    def get(self,handler,route,key,current):
        if route=="/"+key+"/refine-jobs":
            self.worker_seen=time.monotonic()
            self.maybe_snapshot(current,key)
            jobs=[]
            for request in self.results.glob("*/refine-request.json"):
                folder=request.parent
                state=self.state(folder);details=json.loads(request.read_text())
                if details.get("owner_key",key if folder==current else None)!=key:continue
                if state.get("request_id")!=details["request_id"] or state.get("phase") not in ("完成","失败"):
                    jobs.append(dict(folder=folder.name,**details))
            handler.send_data("application/json",json.dumps(jobs).encode());return True
        if route=="/"+key+"/refined-state":
            path=current/"refined-model.json"
            if path.exists():
                model=json.loads(path.read_text())
                state=self.state(current)
                if not model.get("view_pose") and (not model.get('request_id') or state.get('request_id')==model['request_id']):
                    if state.get("view_pose"):model["view_pose"]=state["view_pose"]
                handler.send_data("application/json",json.dumps(model).encode())
            else:handler.send_data("text/plain",b"refined model not ready",404)
            return True
        if route=="/"+key+"/refine-input":
            options=parse_qs(urlparse(handler.path).query)
            name=options.get("run",[""])[0]
            try:folder=self.folder(name)
            except ValueError as error:handler.send_data("text/plain",str(error).encode(),400);return True
            if not (folder/"refine-request.json").exists():handler.send_error(409);return True
            requested=options.get('request',[''])[0]
            if not requested.isdigit():handler.send_error(409);return True
            snapshot=folder/'refine-snapshots'/requested
            if not (snapshot/'snapshot.json').exists():handler.send_error(409);return True
            archive=io.BytesIO()
            with tarfile.open(fileobj=archive,mode="w") as tar:
                for path in (snapshot/"calibration.json",snapshot/"detail-frames/frames.jsonl"):
                    tar.add(path,arcname=str(path.relative_to(snapshot)),recursive=False)
                for path in (snapshot/"detail-frames").glob("*.png"):
                    tar.add(path,arcname=str(path.relative_to(snapshot)),recursive=False)
            handler.send_data("application/x-tar",archive.getvalue());return True
        return False

    def post(self,handler,route,key,current):
        if route=="/"+key+"/refine":
            try:details=create_snapshot(current,key,streaming=not(current/'summary.json').exists())
            except ValueError as error:handler.send_data('text/plain',str(error).encode(),409);return True
            request_id=details['request_id']
            (current/"refine-state.tmp").write_text(json.dumps(dict(request_id=request_id,phase="等待电脑精修")))
            os.replace(current/"refine-state.tmp",current/"refine-state.json")
            handler.send_data("text/plain",b"OK");return True
        if route not in ("/"+key+"/refine-state","/"+key+"/refine-model"):return False
        name=parse_qs(urlparse(handler.path).query).get("run",[""])[0]
        try:folder=self.folder(name)
        except ValueError as error:handler.send_data("text/plain",str(error).encode(),400);return True
        if not (folder/"refine-request.json").exists():handler.send_error(409);return True
        length=int(handler.headers.get("Content-Length","0"))
        if length<=0 or length>200_000_000:handler.send_error(413);return True
        body=handler.rfile.read(length)
        if len(body)!=length:handler.send_error(400);return True
        if route.endswith("/refine-state"):
            self.worker_seen=time.monotonic()
            state=json.loads(body)
            request_id=state.get('request_id','')
            if not request_id.isdigit():handler.send_error(400);return True
            snapshot=folder/'refine-snapshots'/request_id
            if not snapshot.is_dir():handler.send_error(409);return True
            (snapshot/'state.tmp').write_text(json.dumps(state,ensure_ascii=False))
            os.replace(snapshot/'state.tmp',snapshot/'state.json')
            current_request=json.loads((folder/'refine-request.json').read_text())['request_id']
            if current_request!=request_id:handler.send_data('text/plain',b'archived previous snapshot state');return True
            temporary=folder/"refine-state.tmp";temporary.write_text(json.dumps(state,ensure_ascii=False))
            os.replace(temporary,folder/"refine-state.json")
            handler.send_data("text/plain",b"OK");return True
        head,separator,payload=body.partition(b"end_header\n")
        count=re.search(rb"element vertex ([0-9]+)\n",head)
        properties=re.findall(rb"property float [^\n]+",head)
        if not separator or not count or b"format binary_little_endian 1.0" not in head or len(payload)!=int(count[1])*len(properties)*4:
            handler.send_data("text/plain",b"invalid binary gaussian PLY",400);return True
        revision=str(time.time_ns());filename=f"model-{revision}.ply"
        (folder/(filename+".tmp")).write_bytes(body);os.replace(folder/(filename+".tmp"),folder/filename)
        request_id=parse_qs(urlparse(handler.path).query).get('request',[''])[0]
        if not request_id.isdigit():handler.send_error(409);return True
        snapshot=folder/'refine-snapshots'/request_id
        if not (snapshot/'state.json').exists():handler.send_error(409);return True
        state=json.loads((snapshot/'state.json').read_text())
        model=dict(file=filename,revision=revision,format="ply",root=state.get("view_space",state.get("root",1)),epoch=state.get("root",1),
            reference_label=str(state.get("root",1)),
            scope="refined_asset",gaussians=int(count[1]),capture_id=folder.name,request_id=request_id,
            observed_ms=state.get("observed_ms",0),published_ms=time.time()*1000)
        model['view_pose']=state.get('view_pose')
        model['coverage']=state.get('coverage')
        model['snapshot_keyframes']=json.loads((snapshot/'snapshot.json').read_text())['keyframe_count']
        model['training_steps']=state.get('training_steps')
        existing=folder/'refined-model.json'
        if existing.exists():
            prior=json.loads(existing.read_text())
            older=model['snapshot_keyframes']<prior.get('snapshot_keyframes',0)
            rougher=model['snapshot_keyframes']==prior.get('snapshot_keyframes') and (model.get('training_steps') or 0)<(prior.get('training_steps') or 0)
            if older or rougher:handler.send_data('text/plain',b'kept newer refined model');return True
        (folder/"refined-model.tmp").write_text(json.dumps(model))
        os.replace(folder/"refined-model.tmp",folder/"refined-model.json")
        handler.send_data("application/json",json.dumps(model).encode());return True
