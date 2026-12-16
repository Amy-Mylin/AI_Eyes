"""汇总模型来源、校验、实际环境与占用，不把文件体积当运行内存。"""
import datetime
import hashlib
import importlib.metadata
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
pre = json.loads((ROOT/"results/evidence/preflight.json").read_text())
items = [
    {"file":"models/yolo26n-sem.pt", "task":"semantic", "classes":19,
     "source":"https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-sem.pt",
     "license":"AGPL-3.0", "implementation":"ultralytics==8.4.194",
     "actual_class":"SemanticSegmentationModel", "actual_head":"SemanticSegment",
     "inference_parameters":1627822},
    {"file":"models/PIDNet_S_Cityscapes_val.pt", "task":"semantic", "classes":19,
     "source":"https://s3.us-west-2.amazonaws.com/qaihub-public-assets/qai-hub-models/models/pidnet/v2/PIDNet_S_Cityscapes_val.pt",
     "source_loader":"https://github.com/qualcomm/ai-hub-models/blob/main/src/qai_hub_models/models/pidnet/model.py",
     "license":"MIT upstream PIDNet", "implementation":"XuJiacong/PIDNet",
     "commit":pre["pidnet_commit"], "strict_loaded_state_entries":453,
     "inference_parameters":7625715},
    {"file":"models/yolo_960_fp16.onnx", "task":"semantic_logits", "classes":19,
     "source":"locally exported from models/yolo26n-sem.pt", "license":"AGPL-3.0 source model",
     "input":[1,3,544,960], "output":[1,19,68,120], "dtype":"float16", "opset":17,
     "export_script":"app/export_onnx.py", "validation":"results/export_validation.json"},
]
for item in items:
    blob = (ROOT/item["file"]).read_bytes()
    item.update(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
(ROOT/"models/manifest.json").write_text(json.dumps({
    "created":datetime.datetime.now().astimezone().isoformat(),
    "pretrained_baselines_not_self_trained":True,"models":items},indent=2))
files = [p for folder in ["app","configs"] for p in (ROOT/folder).rglob("*")
         if p.is_file() and "__pycache__" not in p.parts]
files += list(ROOT.glob("*.ps1")) + [ROOT/"requirements-lock.txt",ROOT/"README.md"]
hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(ROOT/"results/code_checksums.json").write_text(json.dumps(hashes,indent=2))
packages = {d.metadata["Name"]:d.version for d in importlib.metadata.distributions()}
used = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
data_used = sum(p.stat().st_size for p in (ROOT/"data").rglob("*") if p.is_file())
inventory = {"time":datetime.datetime.now().astimezone().isoformat(),"packages":packages,
             "project_bytes":used,"input_data_bytes":data_used,
             "project_budget_bytes":25*1024**3,"input_budget_bytes":3*1024**3,
             "disk_free_bytes":shutil.disk_usage(ROOT).free,
             "scope":"E:/AI_Eyes/Moxing/perception_lab only; no system driver or global Python changes"}
(ROOT/"results/inventory.json").write_text(json.dumps(inventory,indent=2))
print(json.dumps({k:v for k,v in inventory.items() if k!="packages"},indent=2))
