"""已提交关键帧的不可变精修快照，文件均来自当前采集目录。"""
import json,os,time,shutil
from pathlib import Path


def committed_records(folder):
    path=folder/"detail-frames/frames.jsonl"
    if not path.exists():return []
    records=[]
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):continue
        record=json.loads(line)
        stem=record["stem"]
        if Path(stem).name!=stem:raise ValueError("关键帧文件名无效")
        if all((folder/"detail-frames"/(stem+"-"+kind+".png")).is_file() for kind in ("rgb","depth")):
            records.append(record)
    return records


def create_snapshot(folder,key,streaming=False):
    records=committed_records(folder)
    if len(records)<5:raise ValueError("正在等待更多完整彩深关键帧")
    request_id=str(time.time_ns())
    snapshot=folder/"refine-snapshots"/request_id
    frames=snapshot/"detail-frames";frames.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(folder/"calibration.json",snapshot/"calibration.json")
    for record in records:
        for kind in ("rgb","depth"):
            name=record["stem"]+"-"+kind+".png"
            source=folder/"detail-frames"/name;target=frames/name
            shutil.copyfile(source,target)
    (frames/"frames.jsonl").write_text("".join(json.dumps(record)+"\n" for record in records),encoding="utf8")
    details=dict(request_id=request_id,owner_key=key,requested_ms=time.time()*1000,
        keyframe_count=len(records),observed_ms=max(record["rgb_t_ms"] for record in records),streaming=streaming,final=(folder/"summary.json").exists())
    (snapshot/"snapshot.json").write_text(json.dumps(details))
    temporary=folder/"refine-request.tmp";temporary.write_text(json.dumps(details))
    os.replace(temporary,folder/"refine-request.json")
    return details
