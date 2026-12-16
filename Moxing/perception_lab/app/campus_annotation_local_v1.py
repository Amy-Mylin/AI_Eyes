"""单张草稿的派生物更新；复用批次检查，不改其他图或全局进度。"""
import shutil
import tempfile
from pathlib import Path
import campus_annotation_batch2_v1 as helper


def refresh(data,out,sid):
    root=helper.ROOT;read,write=helper.read,helper.write
    manifest=read(data/"manifest.json");item=next(x for x in manifest["items"] if x["id"]==sid)
    with tempfile.TemporaryDirectory(prefix="_local_"+sid+"_",dir=out) as temp:
        temp=Path(temp);td=temp/"data";to=temp/"results";(td/"annotations").mkdir(parents=True);to.mkdir()
        shutil.copyfile(data/"annotations"/(sid+".json"),td/"annotations"/(sid+".json"))
        shutil.copyfile(data/"label_schema_draft.json",td/"label_schema_draft.json")
        write(td/"manifest.json",{**manifest,"items":[item]})
        keys=("DATA","OUT","IDS","SELECTION","protected_first_four","update_progress","write_review","report")
        previous={k:getattr(helper,k) for k in keys}
        try:
            helper.DATA,helper.OUT,helper.IDS,helper.SELECTION=td,to,(sid,),{sid:item["candidate_id"]}
            helper.protected_first_four=lambda:{};helper.update_progress=lambda m:None
            helper.write_review=lambda m,a,r:(to/"review.html").write_text("<html>单张暂存检查</html>",encoding="utf-8")
            helper.report=lambda rows,visibility:None
            helper.render()
        finally:
            for k,v in previous.items():setattr(helper,k,v)
        local=read(to/"technical_checks.json");row=local["samples"][0]
        for folder,ext in (("masks",".png"),("labelme_exports",".json")):
            shutil.copyfile(td/folder/(sid+ext),data/folder/(sid+ext))
        for folder in ("overlays","details","network_inputs","input_visibility"):
            for p in (to/folder).rglob(sid+"*"):
                target=out/p.relative_to(to);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
        checks=read(out/"technical_checks.json")
        checks["samples"]=[row if x["id"]==sid else x for x in checks["samples"]]
        checks["risk_visibility"]=[x for x in checks["risk_visibility"] if x["sample_id"]!=sid]+local["risk_visibility"]
        write(out/"technical_checks.json",checks)
        for filename in ("risk_visibility_owner_checked.json","risk_visibility.json","ignore_regions.json"):
            old=read(out/filename);new=read(to/filename);write(out/filename,[x for x in old if x["sample_id"]!=sid]+new)
        basic=read(out/"checks.json");b=read(to/"checks.json")["samples"][0]
        basic["samples"]=[b if x["id"]==sid else x for x in basic["samples"]];write(out/"checks.json",basic)
    return row
