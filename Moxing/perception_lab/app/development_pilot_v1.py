"""有限development_pilot：默认只审计，明确合同授权后才可执行A→B。"""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

from training_gate_v1 import ROOT,read,save,sha,audit
from development_pilot_contract_v1 import body_hash,dataset_fingerprint,SOURCE_SHA,TRAIN,TRAIN_PUBLIC,TRAIN_CAMPUS,VAL

CFG=ROOT/"configs/development_pilot_v1"
OUT=ROOT/"results/development_pilot_v1"
MODELS=ROOT/"models/development_pilot_v1"
ADMISSION=CFG/"admission.json"
CONTRACT=CFG/"contract.json"


def append(path,value):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(value,ensure_ascii=False)+"\n");f.flush()


def freeze_inputs(config,contract):
    target=OUT/"frozen_inputs"
    if target.exists():
        frozen=read(target/"manifest.json")
        if frozen["dataset_fingerprint"]!=dataset_fingerprint(config) or frozen["contract_body_sha256"]!=body_hash(contract):
            raise RuntimeError("已有冻结输入与当前合同不符，不覆盖")
        verify_frozen(frozen)
        return frozen
    target.mkdir(parents=True)
    frozen={"dataset_fingerprint":dataset_fingerprint(config),"contract_body_sha256":body_hash(contract),"items":[],"auxiliary_files":[],"live_bindings":{}}
    # 工作PNG/mask/canonical/schema/人审与来源记录都保留原字节；不复制庞大的原视频。
    for item in config["items"]:
        record={"id":item["id"],"split":item["split"],"files":{},"group":"campus_train" if item["id"].startswith("C") else ("public_train" if item["split"]=="train" else "seen_dev_holdout")}
        folder=target/item["id"];folder.mkdir()
        for role in ("image","mask","annotation","schema","provenance"):
            source=ROOT/item[role]
            if sha(source)!=item["binding"][role]:raise RuntimeError("数据源在冻结前变化:"+item["id"]+"/"+role)
            dest=folder/(role+source.suffix);shutil.copyfile(source,dest)
            record["files"][role]={"path":str(dest.relative_to(ROOT)),"sha256":sha(dest)}
        source=ROOT/item["approval_record"];dest=folder/"human_approval.json";shutil.copyfile(source,dest)
        record["files"]["approval"]={"path":str(dest.relative_to(ROOT)),"sha256":sha(dest)}
        frozen["items"].append(record)
        for role in ("image","mask","annotation","schema","provenance","source"):
            frozen["live_bindings"][item[role]]=item["binding"][role]
        frozen["live_bindings"][item["approval_record"]]=item["approval_record_sha256"]
    for source in (ADMISSION,CONTRACT,ROOT/config["initialization"]["path"],ROOT/"configs/training_pilot_v1/lighting_policy_v1.json"):
        dest=target/(source.name if source.suffix!=".pt" else "source_pretrained_19class.pt")
        shutil.copyfile(source,dest);frozen["auxiliary_files"].append({"path":str(dest.relative_to(ROOT)),"sha256":sha(dest)})
        if source not in (ADMISSION,CONTRACT):frozen["live_bindings"][str(source.relative_to(ROOT))]=sha(source)
    if sha(target/"source_pretrained_19class.pt")!=SOURCE_SHA:raise RuntimeError("初始化源不是固定官方19类n权重")
    save(target/"manifest.json",frozen);verify_frozen(frozen)
    return frozen


def verify_frozen(frozen):
    for item in frozen["items"]:
        for entry in item["files"].values():
            if sha(ROOT/entry["path"])!=entry["sha256"]:raise RuntimeError("冻结文件变化:"+entry["path"])
    for entry in frozen["auxiliary_files"]:
        if sha(ROOT/entry["path"])!=entry["sha256"]:raise RuntimeError("冻结辅助文件变化:"+entry["path"])
    for path,digest in frozen.get("live_bindings",{}).items():
        if sha(ROOT/path)!=digest:raise RuntimeError("原始执行输入/配置/批准发生变化:"+path)


def snapshot_sources(folder):
    files=[Path(__file__),ROOT/"app/development_pilot_contract_v1.py",ROOT/"app/training_gate_v1.py",ROOT/"app/lighting_policy_v1.py",
        ROOT/"app/semantic10_metrics_v1.py",ROOT/"app/annotation_pilot_v1.py",ROOT/"app/campus_annotation_review_v1.py",ROOT/"app/campus_primary14_review_v1.py"]
    files += [ROOT/".venv/Lib/site-packages/ultralytics"/part for part in ("utils/loss.py","nn/tasks.py","nn/modules/head.py","models/yolo/semantic/train.py")]
    records=[]
    for path in files:
        target=folder/"sources"/(path.parent.name+"_"+path.stem+"_"+sha(path)[:16]+".py");target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path,target);records.append({"path":str(path),"sha256":sha(path),"snapshot":str(target.relative_to(ROOT))})
    return records


def train_stage(stage,config,contract,frozen):
    folder=OUT/("stage_"+stage);folder.mkdir(parents=True,exist_ok=True)
    stage_contract=contract["stage_"+stage]
    if stage=="B":
        prior=read(OUT/"stage_A/result.json")
        if not prior.get("engineering_pass") or prior.get("optimizer_steps")!=52 or prior.get("contract_body_sha256")!=body_hash(contract):
            raise RuntimeError("A工程验收未通过，不能启动B")
        if (prior.get("dataset_fingerprint")!=dataset_fingerprint(config)
                or sha(ROOT/prior["last_checkpoint"]["path"])!=prior["last_checkpoint"]["sha256"]):
            raise RuntimeError("A验收输入或保存权重绑定变化")
    # 独占记录禁止误重复训练；异常也保留已用步数，不自动删除/重试。
    with (folder/"execution_lock.json").open("x",encoding="utf-8") as stream:
        json.dump({"stage":stage,"max_steps":stage_contract["max_optimizer_steps"],"contract_body_sha256":body_hash(contract)},stream)
    sources=snapshot_sources(folder)
    shutil.copyfile(CONTRACT,folder/"contract_at_execution.json")
    shutil.copyfile(ADMISSION,folder/"admission_at_execution.json")
    authorization=contract["training_execution_authorization"]
    shutil.copyfile(ROOT/authorization["path"],folder/"execution_authorization.json")
    result={"stage":stage,"purpose":"development_pilot","completed":False,"engineering_pass":False,"optimizer_steps":0,
        "contract_body_sha256":body_hash(contract),"contract_sha256":sha(CONTRACT),"admission_sha256":sha(ADMISSION),
        "dataset_fingerprint":dataset_fingerprint(config),"source_pretrained_sha256":SOURCE_SHA,"initialization":"fresh_from_original_19class_pretrained",
        "not_initialized_from_A_or_smoke":True,"train_ids":TRAIN,"seen_dev_holdout_ids":VAL,"final_test_ids":[],"independent_generalization_claim":False,
        "sources":sources,"command":sys.argv,"epochs":[],"seed":contract["seed"],"precision":"FP32","oom_fallback_executed":False}
    save(folder/"result.json",result)
    started=time.perf_counter()
    try:
        # 仅本测试进程，必须在首次Torch/CUDA导入前设定。
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=contract["cublas_workspace_config"]
        os.environ.setdefault("YOLO_CONFIG_DIR",str(ROOT/".cache/ultralytics"))
        os.environ.setdefault("YOLO_OFFLINE","true");os.environ.setdefault("YOLO_AUTOINSTALL","false")
        import importlib.metadata as metadata
        import cv2
        import numpy as np
        from PIL import Image
        import torch
        from types import SimpleNamespace
        from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer
        from ultralytics.utils.loss import SemanticSegmentationLoss
        from semantic10_metrics_v1 import evaluate_arrays,summarize_confusion,summarize_boundary,validate_human_truth
        torch.set_num_threads(4);cv2.setNumThreads(2)
        torch.manual_seed(contract["seed"]);torch.cuda.manual_seed_all(contract["seed"]);random.seed(contract["seed"]);np.random.seed(contract["seed"])
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
        if not torch.cuda.is_available():raise RuntimeError("固定CUDA FP32条件不可用，不自动换后端")
        result["environment"]={"python":sys.version,"torch":torch.__version__,"ultralytics":metadata.version("ultralytics"),
            "numpy":np.__version__,"opencv":cv2.__version__,"gpu":torch.cuda.get_device_name(0),"CUBLAS_WORKSPACE_CONFIG":os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "cudnn_benchmark":False,"cudnn_deterministic":True,"torch_deterministic_algorithms":True,"tf32":False}
        source_path=OUT/"frozen_inputs/source_pretrained_19class.pt"
        checkpoint=torch.load(source_path,map_location="cpu",weights_only=False);source=(checkpoint.get("ema") or checkpoint["model"]).float().cpu()
        trainer=object.__new__(SemanticSegmentationTrainer);trainer.data={"nc":10,"channels":3,"names":{x["id"]:x["name"] for x in config["taxonomy"]["classes"]}}
        trainer.args=SimpleNamespace(cls_remap=True)
        model=trainer.get_model(cfg=copy.deepcopy(source.yaml),weights=source,verbose=False)
        model.args=SimpleNamespace(data="pilot-v0.2");model.model[-1].export=False
        target=model.state_dict();origin=source.state_dict()
        loaded=[k for k,v in target.items() if k in origin and v.shape==origin[k].shape]
        reset=[k for k,v in target.items() if k in origin and v.shape!=origin[k].shape]
        if len(loaded)!=360 or len(reset)!=4 or not all(torch.equal(target[k],origin[k]) for k in loaded):raise RuntimeError("官方19→10迁移合同不符")
        result["transfer"]={"loaded_keys":loaded,"reset_keys":reset,"same_shape_exact":True,"source_names":source.names,"target_names":model.names}
        del source,checkpoint
        model=model.to("cuda").float();model.requires_grad_(True)
        before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        def state_hash(state):
            digest=hashlib.sha256()
            for key,value in state.items():digest.update(key.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
            return digest.hexdigest()
        result["initial_state_sha256"]=state_hash(before)
        if stage=="B" and result["initial_state_sha256"]!=read(OUT/"stage_A/result.json")["initial_state_sha256"]:
            raise RuntimeError("A/B同seed官方源重建的初始state不一致")
        parameter_keys=set(dict(model.named_parameters()));bn_keys=[k for k in before if "running_" in k or "num_batches_tracked" in k]
        criterion=SemanticSegmentationLoss(model)
        optimizer=torch.optim.AdamW(model.parameters(),lr=contract["lr"],weight_decay=contract["weight_decay"])
        items={x["id"]:x for x in frozen["items"]}
        def paired(sid):
            item=items[sid]
            with Image.open(ROOT/item["files"]["image"]["path"]) as image:rgb=np.asarray(image.convert("RGB"))
            with Image.open(ROOT/item["files"]["mask"]["path"]) as image:truth=np.asarray(image).copy()
            if truth.shape!=rgb.shape[:2] or truth.dtype!=np.uint8 or set(np.unique(truth))-set(list(range(10))+[255]):raise RuntimeError("标签规格/ID不符:"+sid)
            ann=read(ROOT/item["files"]["annotation"]["path"]);proof=read(ROOT/item["files"]["approval"]["path"])
            validate_human_truth(ann,item["files"]["mask"]["sha256"],proof)
            h,w=truth.shape
            if stage=="A":
                ih,iw=480,640;gain=min(ih/h,iw/w);nh,nw=round(h*gain),round(w*gain)
            else:
                gain=960/max(h,w);nh,nw=round(h*gain),round(w*gain);ih,iw=(nh+31)//32*32,(nw+31)//32*32
            top,left=(ih-nh)//2,(iw-nw)//2
            small=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_LINEAR)
            canvas=cv2.copyMakeBorder(small,top,ih-nh-top,left,iw-nw-left,cv2.BORDER_CONSTANT,value=(114,114,114))
            array=np.ascontiguousarray(canvas.transpose(2,0,1)[None],dtype=np.float32)/255
            mask=np.full((ih,iw),255,np.uint8);mask[top:top+nh,left:left+nw]=cv2.resize(truth,(nw,nh),interpolation=cv2.INTER_NEAREST)
            valid=mask!=255
            if not valid.any():raise RuntimeError("有效GT为空:"+sid)
            assert np.array_equal(mask[top:top+nh,left:left+nw],cv2.resize(truth,(nw,nh),interpolation=cv2.INTER_NEAREST))
            assert np.all(mask[~np.pad(np.ones((nh,nw),bool),((top,ih-nh-top),(left,iw-nw-left))) ]==255)
            tx={"reference_hw":[h,w],"tensor_hw":[ih,iw],"valid_hw":[nh,nw],"pad_top_left":[top,left],
                "reference_to_input":[[nw/w,0,left],[0,nh/h,top],[0,0,1]],"crop":False}
            return array,mask,truth,ann,tx
        def restore(raw,tx):
            if raw.ndim!=4 or raw.shape[:2]!=(1,10) or not np.isfinite(raw).all():raise RuntimeError("不是有限十类logits")
            ih,iw=tx["tensor_hw"];h,w=tx["reference_hw"];nh,nw=tx["valid_hw"];top,left=tx["pad_top_left"]
            full=cv2.resize(raw[0].transpose(1,2,0),(iw,ih),interpolation=cv2.INTER_LINEAR)
            full=cv2.resize(full[top:top+nh,left:left+nw],(w,h),interpolation=cv2.INTER_LINEAR)
            if not np.isfinite(full).all():raise RuntimeError("恢复后logits非有限")
            return full.argmax(2).astype(np.uint8)
        def train_mode():
            model.train()
            for module in model.modules():
                if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()
        def assert_bn():
            if any(not torch.equal(model.state_dict()[k].detach().cpu(),before[k]) for k in bn_keys):raise RuntimeError("BN运行缓冲变化")
        def summarize(records):
            cm=np.sum([x["confusion_matrix_gt_rows_pred_columns"] for x in records],axis=0)
            counts={k:sum(x["boundary"][k] for x in records) for k in ("pred_boundary_pixels","gt_boundary_pixels","matched_pred_boundary_pixels","matched_gt_boundary_pixels","safe_valid_pixels")}
            return {**summarize_confusion(cm),"boundary":summarize_boundary(counts),"image_count":len(records),"instance_count":None,"miss_rate":None}
        def evaluate(ids,epoch,kind):
            model.eval();records=[];raw_outputs={};directory=folder/"diagnostics"/f"epoch_{epoch:02d}"/kind;directory.mkdir(parents=True,exist_ok=True)
            evaluated_state_sha=state_hash(model.state_dict())
            for sid in ids:
                array,mask,truth,ann,tx=paired(sid)
                with torch.inference_mode():raw=model(torch.from_numpy(array).to("cuda")).cpu().numpy()
                prediction=restore(raw,tx);record=evaluate_arrays(truth,prediction,ann)
                Image.fromarray(prediction).save(directory/(sid+".png"))
                record.update(id=sid,transform=tx,input_tensor_sha256=hashlib.sha256(array.tobytes()).hexdigest(),
                    mask_png_sha256=sha(directory/(sid+".png")),model_role="development_pilot_only")
                records.append(record)
                if sid in VAL:raw_outputs[sid]=(array,raw.copy())
            aggregate=summarize(records)
            groups={}
            for group in ("campus_train","public_train","seen_dev_holdout"):
                selected=[r for r in records if items[r["id"]]["group"]==group]
                if selected:groups[group]=summarize(selected)
            payload={"scope":"开发诊断；seen留出非独立泛化","epoch":epoch,"stage":stage,"kind":kind,"samples":records,"aggregate":aggregate,"groups":groups,
                "model_state_sha256":evaluated_state_sha,"optimizer_steps":result["optimizer_steps"],
                "contract_body_sha256":body_hash(contract),"dataset_fingerprint":frozen["dataset_fingerprint"],"independent_test":False}
            save(directory/"metrics.json",payload)
            return payload,raw_outputs
        def save_checkpoint(epoch,name,reference_outputs):
            path=MODELS/("stage_"+stage)/(name+".pt");path.parent.mkdir(parents=True,exist_ok=True)
            cpu_state={k:v.detach().cpu() for k,v in model.state_dict().items()}
            torch.save({"artifact_role":"development_pilot_only","stage":stage,"epoch":epoch,"trained_optimizer_steps":result["optimizer_steps"],
                "state_dict":cpu_state,"yaml":model.yaml,"names":model.names,"schema":config["taxonomy"],"source_pretrained_sha256":SOURCE_SHA,
                "contract_body_sha256":body_hash(contract),"dataset_fingerprint":frozen["dataset_fingerprint"],"independent_generalization_validated":False},path)
            saved=torch.load(path,map_location="cpu",weights_only=False)
            clone=copy.deepcopy(model).eval();clone.load_state_dict(saved["state_dict"],strict=True)
            state_exact=all(torch.equal(v.detach().cpu(),saved["state_dict"][k]) for k,v in clone.state_dict().items())
            outputs={}
            for sid,(array,expected) in reference_outputs.items():
                with torch.inference_mode():actual=clone(torch.from_numpy(array).to("cuda")).cpu().numpy()
                outputs[sid]={"bit_exact":bool(np.array_equal(expected,actual)),"max_abs_error":float(np.abs(expected-actual).max())}
            del clone
            if not state_exact or not all(x["bit_exact"] for x in outputs.values()):raise RuntimeError("保存strict重载不一致")
            return {"path":str(path.relative_to(ROOT)),"sha256":sha(path),"epoch":epoch,"strict_state_exact":True,"reload_outputs":outputs}
        torch.cuda.reset_peak_memory_stats()
        baseline,_=evaluate(VAL,0,"seen_dev_holdout")
        result["baseline_seen_dev_miou"]=baseline["aggregate"]["miou"];best=None
        for epoch in range(1,stage_contract["epochs"]+1):
            verify_frozen(frozen)
            if sha(CONTRACT)!=result["contract_sha256"] or sha(ADMISSION)!=result["admission_sha256"]:raise RuntimeError("本阶段执行合同或准入配置变化")
            if any(sha(Path(x["path"]))!=x["sha256"] for x in sources):raise RuntimeError("执行源文件变化")
            train_mode();order=TRAIN.copy();random.Random(contract["seed"]+epoch).shuffle(order)
            epoch_rows=[];valid_sum=0;ce_sum=0.0
            for sid in order:
                if result["optimizer_steps"]>=stage_contract["max_optimizer_steps"]:raise RuntimeError("步数超界")
                array,mask,truth,ann,tx=paired(sid)
                tensor=torch.from_numpy(array).to("cuda");target=torch.from_numpy(mask.astype(np.int32)[None]).to("cuda")
                optimizer.zero_grad(set_to_none=True);preds=model(tensor);loss,parts=criterion(preds,{"semantic_mask":target})
                if not bool(torch.isfinite(loss)) or float(loss.detach())<=0:raise RuntimeError("损失非有限或非正")
                loss.backward();grads=[p.grad for p in model.parameters() if p.grad is not None]
                if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):raise RuntimeError("梯度为空或非有限")
                norm=math.sqrt(sum(float(g.detach().float().square().sum()) for g in grads))
                if not math.isfinite(norm) or norm<=0:raise RuntimeError("梯度非有限或为零")
                optimizer.step();result["optimizer_steps"]+=1
                valid=int((mask!=255).sum());valid_sum+=valid;ce_sum+=float(parts["ce_loss"])*valid
                entry={"stage":stage,"epoch":epoch,"step":result["optimizer_steps"],"id":sid,"loss":float(loss.detach()),
                    "parts":{k:float(v) for k,v in parts.items()},"gradient_l2":norm,"valid_training_pixels":valid,"ignore_training_pixels":int((mask==255).sum()),
                    "transform":tx,"input_tensor_sha256":hashlib.sha256(array.tobytes()).hexdigest(),"training_mask_sha256":hashlib.sha256(mask.tobytes()).hexdigest()}
                epoch_rows.append(entry);append(folder/"steps.jsonl",entry)
                save(folder/"progress.json",{"stage":stage,"epoch":epoch,"optimizer_steps":result["optimizer_steps"],"last_id":sid,"elapsed_seconds":time.perf_counter()-started})
            assert len(epoch_rows)==26 and set(x["id"] for x in epoch_rows)==set(TRAIN);assert_bn()
            validation,reference_outputs=evaluate(VAL,epoch,"seen_dev_holdout")
            summary={"epoch":epoch,"optimizer_steps":result["optimizer_steps"],"train_loss_mean_per_image":float(np.mean([r["loss"] for r in epoch_rows])),
                "train_ce_per_valid_pixel":ce_sum/valid_sum,"train_valid_pixel_denominator":valid_sum,
                "dice_scope":"逐图/逐类平均，未冒充可加性像素损失","seen_dev_miou":validation["aggregate"]["miou"],"bn_buffers_unchanged":True}
            if stage=="B" and epoch in (1,10,20):
                train_diagnostic,_=evaluate(TRAIN,epoch,"train_development_diagnostic")
                summary["train_diagnostic_groups"]={k:{"miou":v["miou"],"valid_pixels":v["valid_pixels"]} for k,v in train_diagnostic["groups"].items()}
            score=validation["aggregate"]["miou"]
            if score is None or not math.isfinite(score):raise RuntimeError("开发指标无有效分母或非有限")
            if stage=="B" and (best is None or score>best["miou"]):
                best={"epoch":epoch,"miou":score,"checkpoint":save_checkpoint(epoch,"best_seen_dev",reference_outputs)}
                result["best_seen_dev"]=copy.deepcopy(best)
            if epoch==stage_contract["epochs"]:result["last_checkpoint"]=save_checkpoint(epoch,"last_epoch"+str(epoch),reference_outputs)
            result["epochs"].append(summary);append(folder/"epochs.jsonl",summary);save(folder/"result.json",result)
        assert_bn();verify_frozen(frozen)
        after=model.state_dict();changes=[]
        for key,value in after.items():
            cpu=value.detach().cpu();delta=cpu.float()-before[key].float()
            changes.append({"key":key,"kind":"parameter" if key in parameter_keys else "buffer","changed_elements":int((cpu!=before[key]).sum()),
                "max_abs_change":float(delta.abs().max()),"before_sha256":hashlib.sha256(before[key].numpy().tobytes()).hexdigest(),
                "after_sha256":hashlib.sha256(cpu.numpy().tobytes()).hexdigest()})
        save(folder/"parameter_changes.json",changes)
        params=[r for r in changes if r["kind"]=="parameter" and r["changed_elements"]>0];buffers=[r for r in changes if r["kind"]=="buffer" and r["changed_elements"]>0]
        if not params or buffers:raise RuntimeError("无真实参数更新或非预期buffer变化")
        if result["optimizer_steps"]!=stage_contract["max_optimizer_steps"]:raise RuntimeError("完成步数不符")
        result.update(completed=True,engineering_pass=True,best_seen_dev=best,changed_parameter_tensors=len(params),changed_buffer_tensors=len(buffers),
            elapsed_seconds=time.perf_counter()-started,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
            last_is_primary_artifact=True,all_sources_unchanged=all(sha(Path(x["path"]))==x["sha256"] for x in sources),
            original_source_weights_unchanged=sha(ROOT/config["initialization"]["path"])==SOURCE_SHA)
        if not result["all_sources_unchanged"] or not result["original_source_weights_unchanged"]:raise RuntimeError("结束时源码或源权重变化")
        save(folder/"result.json",result)
        print(json.dumps({"stage":stage,"engineering_pass":True,"optimizer_steps":result["optimizer_steps"],"last_seen_dev_miou":result["epochs"][-1]["seen_dev_miou"],
                          "best_seen_dev_epoch":best["epoch"] if best else None,"elapsed_seconds":result["elapsed_seconds"]},ensure_ascii=False),flush=True)
        return result
    except Exception as exc:
        result.update(completed=False,engineering_pass=False,error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-started)
        save(folder/"result.json",result);append(folder/"failures.jsonl",{"step":result["optimizer_steps"],"error":repr(exc),"traceback":result["traceback"]})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["audit","execute"],nargs="?",default="audit")
    parser.add_argument("--stage",choices=["A","B","all"],default="all")
    args=parser.parse_args();config=read(ADMISSION);contract=read(CONTRACT)
    gate=audit(ROOT,config,purpose="development_pilot");OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/"gate_current.json",gate)
    if args.action=="audit":
        print(json.dumps({"blocked":gate["blocked"],"blocker_codes":[x["code"] for x in gate["blockers"]],"optimizer_steps":0},ensure_ascii=False));return
    if gate["blocked"]:raise RuntimeError("开发合同/数据未准入，不更新参数")
    stages=["A","B"] if args.stage=="all" else [args.stage]
    authorization=read(ROOT/contract["training_execution_authorization"]["path"])
    if any(stage not in authorization["allowed_stages"] for stage in stages):raise RuntimeError("所请求阶段未获主控执行授权")
    frozen=freeze_inputs(config,contract)
    for stage in stages:train_stage(stage,config,contract,frozen)


if __name__=="__main__":main()
