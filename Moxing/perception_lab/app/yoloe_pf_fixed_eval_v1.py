"""固定PF词表、三帧一次对照；合同先冻结，不训练或修改原标签/全局门槛。"""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import socket
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from eyeview_structure_batch_v1 import ROOT, save, sha
from key_structure_audit_v1 import region_mask
from semantic13_smoke_v1 import pair

CFG = ROOT / "configs/yoloe_object_frontend_v1/contract.json"
OUT = ROOT / "results/yoloe_object_frontend_v1/comparison"
RECOVERY = ROOT / "configs/yoloe_object_frontend_v1/recovery_02.json"
WEIGHT = ROOT / "models/yoloe_object_frontend_v1/yoloe-26n-seg-pf.pt"
INPUTS = ROOT / "results/object_frontend_inputs_v1/inputs.json"
NATIVE = {821: 10, 741: 11}
PARAMS = dict(imgsz=960, quantize=32, device=0, batch=1, conf=.25, iou=.7,
              max_det=50, retina_masks=True, classes=[821, 741], rect=True,
              nms=True, augment=False, compile=False, save=False, verbose=False)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bound(path, digest):
    p = ROOT / path
    assert sha(p) == digest, f"SHA改变：{path}"
    return p


def binding(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": sha(path)}


def verify_inputs(value):
    assert [r["id"] for r in value["frames"]] == ["N06D01", "N06D02", "N06D06"]
    for f in value["frames"] + value["terrain_controls"]:
        for k in ("image", "semantic_annotation", "semantic_mask"):
            bound(f[k]["path"], f[k]["sha256"])
        if f["id"] in ["N06D01", "N06D02", "N06D06"]:
            for k in ("instance_ids", "object_evaluation_valid"):
                bound(f[k]["path"], f[k]["sha256"])
        for c in f["semantic_cache"]:
            bound(c["prediction"]["path"], c["prediction"]["sha256"])


def freeze():
    assert not CFG.exists(), "不覆盖固定合同"
    assert sha(WEIGHT) == "ae805a9ac11c85214588b32da8248d68a516e1d071465e1e86a03cbfadb66ba7"
    inputs = read(INPUTS); verify_inputs(inputs)
    # 静态names检查已经通过；不在冻结阶段运行任何图像或文本编码。
    static = read(OUT / "pf_static_inspection.json")
    assert static["matching_names"]["821"] == "chair" and static["matching_names"]["741"] == "cardboard box"
    assert static["calls"] == {"vision_forwards": 0, "torchscript_loads": 0}
    versions = {k: md.version(k) for k in ["torch", "torchvision", "ultralytics", "numpy", "opencv-python", "Pillow"]}
    contract = {"task": "fixed_yoloe26n_PF_object_frontend_3frames_v1", "date": "2026-11-09",
      "scoped_evaluation_allowed": True, "training_allowed": False,
      "authorization": {"user_statement": "就按照你说的来做", "controller_decision": "固定PF词表替代许可不适用的文本编码路线；三帧各一次，原匹配协议保持",
                        "scope": "只限本合同三帧一次新增图像前向；不解除旧51审计全局门槛"},
      "input_manifest": binding(INPUTS), "weight": binding(WEIGHT),
      "asset_receipt": binding(WEIGHT.parent / "pf_asset.json"), "static_inspection": binding(OUT / "pf_static_inspection.json"),
      "license": {"checkpoint_declaration": static["checkpoint_license"],
         "license_snapshot": binding(WEIGHT.parent / "ULTRALYTICS_LICENSE.txt"),
         "source": "https://github.com/ultralytics/assets/releases/tag/v8.4.0",
         "scope": "AGPL研发评估边界；产品/企业许可未解决；不加载或使用MobileCLIP及其输出"},
      "mode": "prompt-free", "native_vocabulary_size": 4585,
      "native_class_mapping": {"821": {"name": "chair", "project_id": 10}, "741": {"name": "cardboard box", "project_id": 11}},
      "excluded_names": ["box(542)", "armchair", "carton", "office chair", "其他所有近义类"],
      "vocabulary_policy": "全原生词表参与模型计算，仅用classes过滤821/741；不set_classes、不编码文本，不事后扩映射",
      "parameters": PARAMS, "native_checkpoint_end2end": False,
      "postprocess": "显式nms=True保持end2end=False，IoU0.7用于实际外部NMS；运行时核对并记录",
      "forward_budget": {"new_real_images": 3, "automatic_warmup": False, "warmup_image_forwards": 0,
                         "constructor_dummy_forwards": "实际记录", "text_encoder_loading_or_encoding": 0},
      "matching": {"region": "GT和预测均裁每帧object_eval_valid", "IoU_min": .5,
         "algorithm": "同类别按IoU降序一对一贪婪；并列按预测序号、GT ID升序",
         "outside_valid_empty_prediction": "未评，不计FP", "other_unmatched_valid_prediction": "FP",
         "save": ["完整IoU矩阵", "intersection矩阵", "intersection/GT比例矩阵", "匹配/未匹配"]},
      "semantic_comparison": "每类所有mask并集，在原semantic-valid上独立二值P/R/IoU；跨类重叠分别计并报告，不最后绘制覆盖",
      "chair_support": "既有风险ROI可见GT原分母；分别统计任意chair并集和匹配chair实例覆盖，无匹配记未匹配；漏预测不称判地面",
      "controls": "D07/D11只复用旧三候选地形语义缓存，不调用PF",
      "software": versions, "script_at_freeze": binding(Path(__file__)),
      "independent_generalization_claim": False, "frame_instance_entries": 9,
      "no_training_no_hardware": True, "frozen_before_quality_results": True}
    CFG.parent.mkdir(parents=True, exist_ok=True); save(CFG, contract)
    print({"frozen_contract": str(CFG.relative_to(ROOT)), "sha256": sha(CFG), "new_image_forwards": 0})


def binary_metrics(gt, pred, valid):
    tp = int((gt & pred & valid).sum()); fp = int((~gt & pred & valid).sum()); fn = int((gt & ~pred & valid).sum())
    return {"TP": tp, "FP": fp, "FN": fn, "GT": tp+fn, "predicted": tp+fp,
            "precision": tp/(tp+fp) if tp+fp else None, "recall": tp/(tp+fn) if tp+fn else None,
            "IoU": tp/(tp+fp+fn) if tp+fp+fn else None}


def match_instances(gt_ids, valid, pred_masks, pred_classes):
    ids = [1, 2, 3]; classes = [10, 11, 11]
    gt = [(gt_ids == i) & valid for i in ids]; pm = [x & valid for x in pred_masks]
    inter = np.zeros((len(pm), 3), np.int64); ious = np.zeros((len(pm), 3), np.float64)
    cover = np.zeros((len(pm), 3), np.float64)
    ignored = [j for j, mask in enumerate(pm) if not mask.any()]
    pairs = []
    for j, mask in enumerate(pm):
        for k, target in enumerate(gt):
            n = int((mask & target).sum()); union = int((mask | target).sum()); inter[j,k] = n
            ious[j,k] = n/union if union else 0; cover[j,k] = n/int(target.sum())
            if j not in ignored and pred_classes[j] == classes[k] and ious[j,k] >= .5:
                pairs.append((-ious[j,k], j, ids[k]))
    matched = []; used_p = set(); used_g = set()
    for neg_iou, j, gid in sorted(pairs):
        if j not in used_p and gid not in used_g:
            matched.append({"prediction_index": j, "GT_id": gid, "class_id": classes[gid-1], "IoU": -neg_iou})
            used_p.add(j); used_g.add(gid)
    fp = [j for j in range(len(pm)) if j not in ignored and j not in used_p]
    fn = [i for i in ids if i not in used_g]
    return {"GT_ID_order": ids, "prediction_order": list(range(len(pm))), "IoU_matrix": ious.tolist(),
      "intersection_matrix": inter.tolist(), "intersection_over_GT_matrix": cover.tolist(), "matched": matched,
      "FP_prediction_indices": fp, "FN_GT_ids": fn, "outside_evaluation_prediction_indices": ignored,
      "by_class": {str(c): {"TP": sum(r["class_id"]==c for r in matched),
         "FP": sum(pred_classes[j]==c for j in fp), "FN": sum(classes[i-1]==c for i in fn)} for c in [10,11]}}


def roi_support(frame, truth, unions, masks, matching, baselines, folder):
    a = read(ROOT/frame["semantic_annotation"]["path"]); rows=[]
    for risk in a.get("risk_regions", []) + a.get("risk_attributes", []):
        if risk.get("risk_type") != "thin_support": continue
        expected = risk.get("expected_class_ids", [risk.get("expected_class_id")])
        if 10 not in expected: continue
        target = region_mask(risk, (truth.shape[1],truth.shape[0]), a["coordinate_system"].startswith("normalized")) & (truth==10)
        if risk.get("region_ids"):
            owner=np.full(truth.shape,-1,np.int32); regids=[r['id']for r in a['regions']]
            for n,r in enumerate(a['regions']):owner[region_mask(r,(truth.shape[1],truth.shape[0]),False)]=n
            target &= np.isin(owner,[regids.index(x)for x in risk['region_ids']])
        n=int(target.sum()); chair_match=next((r for r in matching['matched']if r['GT_id']==1),None)
        j=chair_match['prediction_index']if chair_match else None
        Image.fromarray(target.astype(np.uint8)*255).save(folder/f"ROI_{risk['id']}.png")
        rows.append({"risk_id":risk['id'],"GT_visible_pixels":n,"any_chair_covered":int((unions[10]&target).sum()),
          "any_chair_missed":int((~unions[10]&target).sum()),"matched_chair_status":"matched"if j is not None else"unmatched",
          "matched_prediction_index":j,"matched_chair_covered":int((masks[j]&target).sum())if j is not None else None,
          "baseline":{name:{"chair_covered":int(((p==10)&target).sum()),"as_ground":int(((p==0)&target).sum())}for name,p in baselines.items()},
          "scope":"原可见GT分母；PF未预测不是判为地面，零GT不当通过"})
    return rows


def score_frame(frame, records, masks, folder):
    truth=np.asarray(Image.open(ROOT/frame['semantic_mask']['path']));gt_ids=np.asarray(Image.open(ROOT/frame['instance_ids']['path']))
    valid=np.asarray(Image.open(ROOT/frame['object_evaluation_valid']['path']))==1
    classes=[r['project_class_id']for r in records];matching=match_instances(gt_ids,valid,masks,classes)
    unions={c:np.any(masks[np.asarray(classes)==c],axis=0)if c in classes else np.zeros(truth.shape,bool)for c in [10,11]}
    semvalid=truth!=255;baselines={r['candidate']:np.asarray(Image.open(ROOT/r['prediction']['path']))for r in frame['semantic_cache']}
    metrics={str(c):binary_metrics(truth==c,unions[c],semvalid)for c in [10,11]}
    baseline_metrics={name:{str(c):binary_metrics(truth==c,p==c,semvalid)for c in [10,11]}for name,p in baselines.items()}
    for c in [10,11]:Image.fromarray(unions[c].astype(np.uint8)*255).save(folder/f'union_class_{c}.png')
    value={'id':frame['id'],'matching':matching,'semantic_class_unions':metrics,'semantic_valid_pixels':int(semvalid.sum()),
      'baseline_semantic_unions':baseline_metrics,'cross_class_overlap_valid_pixels':int((unions[10]&unions[11]&semvalid).sum()),
      'chair_support':roi_support(frame,truth,unions,masks,matching,baselines,folder),
      'instances':records,'scope':'单组开发三帧；不报告AP、独立泛化、追踪或NX验收'}
    save(folder/'metrics.json',value);return value


def run():
    contract=read(CFG);assert contract['scoped_evaluation_allowed']and not contract['training_allowed']
    # 首次封装替换故障单独保留；恢复只修调用路径，不改类别、阈值和评分。
    recovery=read(RECOVERY)
    bound(recovery['original_contract']['path'], recovery['original_contract']['sha256'])
    bound(recovery['implementation']['path'], recovery['implementation']['sha256'])
    OUT.mkdir(parents=True, exist_ok=False)
    assert contract['parameters']==PARAMS and contract['native_class_mapping']['741']['name']=='cardboard box'
    bound(contract['input_manifest']['path'],contract['input_manifest']['sha256']);bound(contract['weight']['path'],contract['weight']['sha256'])
    inputs=read(INPUTS);verify_inputs(inputs)
    assert not(OUT/'execution_lock.json').exists(),'本固定对照不重复图前向'
    save(OUT/'execution_lock.json',{'contract_sha256':sha(CFG),'script_sha256':sha(Path(__file__))})
    (OUT/'executed_source.py').write_bytes(Path(__file__).read_bytes())
    os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_CONFIG_DIR=str(ROOT/'.cache/ultralytics'),CUBLAS_WORKSPACE_CONFIG=':4096:8')
    network=[]
    def offline(event,args):
        if event in {'socket.connect','socket.getaddrinfo','socket.sendto'}:
            network.append({'event':event,'arguments':str(args)[:200]});raise PermissionError('本进程禁止网络')
        if event=='open'and args and isinstance(args[0],str)and Path(args[0]).name=='mobileclip2_b.ts':
            raise RuntimeError('本批不得打开MobileCLIP')
    sys.addaudithook(offline)
    import torch
    import psutil
    from ultralytics import YOLOE
    from ultralytics.nn.tasks import BaseModel,YOLOEModel
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    counter={'real_image_forwards':0,'constructor_or_setup_forwards':0,'automatic_warmup_forwards':0,'text_model_load_attempts':0,'text_encoding_attempts':0}
    phase='load';old_forward=BaseModel.forward
    def counted(self,x,*args,**kwargs):
        key='real_image_forwards'if phase=='image'else'constructor_or_setup_forwards';counter[key]+=1
        assert counter['real_image_forwards']<=3
        return old_forward(self,x,*args,**kwargs)
    BaseModel.forward=counted
    def no_text(*args,**kwargs):counter['text_encoding_attempts']+=1;raise RuntimeError('PF禁止文本编码')
    def no_ts(*args,**kwargs):counter['text_model_load_attempts']+=1;raise RuntimeError('PF禁止加载文本编码器')
    YOLOEModel.get_text_pe=no_text;torch.jit.load=no_ts
    torch.set_num_threads(4);cv2.setNumThreads(2);torch.manual_seed(20261109)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    result={'completed':False,'contract_sha256':sha(CFG),'recovery_contract_sha256':sha(RECOVERY),'software':{k:md.version(k)for k in contract['software']},'frames':[],
            'training_steps':0,'MobileCLIP_used':False,'license_product_readiness':'unresolved','network_guard':'Python进程socket审计拒绝网络，未改整机网络；非OS级沙箱'}
    started=time.perf_counter()
    try:
        model=YOLOE(str(WEIGHT));assert model.model.names[821]=='chair'and model.model.names[741]=='cardboard box'
        assert model.model.end2end is False
        class Recorder(SegmentationPredictor):
            def preprocess(self,im):
                x=super().preprocess(im);array,_,tx=pair(self.current_frame_as_pair)
                assert x.dtype==torch.float32 and tuple(x.shape)==tuple(array.shape)
                native=x.cpu().numpy()
                # GPU除法可能差一个float32末位；先核像素一致，再直接复用基线输入。
                assert np.array_equal(np.rint(native*255),np.rint(array*255)), '完整画面像素/变换不同'
                assert np.max(np.abs(native-array))<=np.finfo(np.float32).eps
                tx['native_float_max_abs_difference']=float(np.max(np.abs(native-array)))
                x=torch.from_numpy(array).to(self.device)
                self.actual_transform=tx;self.tensor_sha256=hashlib.sha256(array.tobytes()).hexdigest();return x
            def inference(self,im,*args,**kwargs):
                begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                begin.record();raw=super().inference(im,*args,**kwargs);end.record();end.synchronize()
                self.cuda_forward_ms=begin.elapsed_time(end)
                def cpu(v):
                    if isinstance(v,torch.Tensor):return v.detach().cpu()
                    if isinstance(v,tuple):return tuple(cpu(x)for x in v)
                    if isinstance(v,list):return[cpu(x)for x in v]
                    if isinstance(v,dict):return{k:cpu(x)for k,x in v.items()}
                    return v
                torch.save(cpu(raw),self.output_folder/'raw_model_output.pt');return raw
        predictor=Recorder(overrides={**PARAMS,'agnostic_nms':True,'task':'segment','mode':'predict'})
        predictor.setup_model(model=model.model,verbose=False);predictor.done_warmup=True;model.predictor=predictor
        assert predictor.model.end2end is False and not predictor.model.fp16
        result.update(device=torch.cuda.get_device_name(0),native_end2end=False,actual_external_NMS=True,iou_used=.7,
                      loading_seconds=time.perf_counter()-started,free_GPU_bytes_before_images=torch.cuda.mem_get_info()[0])
        torch.cuda.reset_peak_memory_stats()
        for frame in inputs['frames']:
            folder=OUT/frame['id'];folder.mkdir(exist_ok=False)
            predictor.current_frame_as_pair={'image':frame['image']['path'],'mask':frame['semantic_mask']['path']};predictor.output_folder=folder
            phase='image';before_count=counter['real_image_forwards'];clock=time.perf_counter()
            # 直接运行已校验的推理器，防止外层将权重旧data配置合并后重建它。
            pred=predictor(source=str(ROOT/frame['image']['path']))[0]
            assert counter['real_image_forwards']==before_count+1
            phase='saving';h,w=pred.orig_shape;assert(h,w)==(720,1280)
            masks=pred.masks.data.cpu().numpy().astype(bool)if pred.masks is not None else np.zeros((0,h,w),bool)
            boxes=pred.boxes.data.cpu().numpy();assert len(masks)==len(boxes)
            records=[];overlay=np.asarray(Image.open(ROOT/frame['image']['path']).convert('RGB')).copy()
            for j,(mask,box)in enumerate(zip(masks,boxes)):
                native=int(box[5]);assert native in NATIVE
                path=folder/f'prediction_{j:03d}.png';Image.fromarray(mask.astype(np.uint8)*255).save(path)
                assert np.array_equal(mask,np.asarray(Image.open(path))!=0)
                records.append({'prediction_index':j,'native_class_id':native,'name':model.model.names[native],
                  'project_class_id':NATIVE[native],'score':float(box[4]),'box_xyxy':box[:4].tolist(),'mask':binding(path)})
                color=np.asarray((45,170,255)if native==821 else(255,90,160));overlay[mask]=(overlay[mask]*.4+color*.6).astype(np.uint8)
                contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(overlay,contours,-1,color.tolist(),1)
            Image.fromarray(overlay).save(folder/'overlay.png');save(folder/'predictions.json',records)
            np.savez_compressed(folder/'raw_results.npz',masks=masks,boxes=boxes)
            metrics=score_frame(frame,records,masks,folder)
            result['frames'].append({'id':frame['id'],'prediction_count':len(records),'CUDA_forward_ms':predictor.cuda_forward_ms,
              'official_speed_ms_includes_raw_storage':pred.speed,'wall_seconds_inference_save_score':time.perf_counter()-clock,
              'transform':predictor.actual_transform,'input_tensor_sha256':predictor.tensor_sha256,'metrics':binding(folder/'metrics.json')})
            print({'id':frame['id'],'predictions':len(records),'counts':metrics['matching']['by_class']},flush=True)
        assert counter['real_image_forwards']==3 and not counter['text_model_load_attempts']and not counter['text_encoding_attempts']
        result.update(completed=True,GPU_peak_allocated_bytes=torch.cuda.max_memory_allocated(),GPU_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
          process_peak_working_set_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss))
        verify_inputs(inputs);bound(contract['weight']['path'],contract['weight']['sha256'])
    finally:
        result.update(counter,network_attempts=network,elapsed_seconds=time.perf_counter()-started)
        save(OUT/'result.json',result)
    report()


def report():
    inputs=read(INPUTS);result=read(OUT/'result.json');values=[read(OUT/f['id']/'metrics.json')for f in inputs['frames']]
    totals={str(c):{k:sum(v['matching']['by_class'][str(c)][k]for v in values)for k in ['TP','FP','FN']}for c in [10,11]}
    save(OUT/'summary.json',{'instance_counts':totals,'frames':values,'terrain_controls':inputs['terrain_controls'],
      'text_mode_rejected':'MobileCLIP Research定义排除产品开发；未加载/未编码；本批改为固定PF词表',
      'scope':'9条同组逐帧观察，非9个独立实物；不计算AP、稳态/P95、追踪或NX性能',
      'filter_limit':'仅821 chair和741 cardboard box，armchair/carton/office chair等近义原生类均排除，可能漏掉相关实例；本轮不扩映射重跑'})
    lines=['# YOLOE-26n-seg-PF 固定三帧对照','',f'完成：{result["completed"]}；新图前向{result["real_image_forwards"]}，文本加载/编码尝试均0。','',
      '模式由文本提示改为官方PF内置词表，原因是MobileCLIP模型条款排除产品开发。权重AGPL；产品/企业许可仍未解决。',
      '',f'实例汇总（同类IoU≥0.5一对一，GT/预测同裁有效区）：{totals}','',
      '逐帧完整IoU、intersection/GT矩阵、并集P/R/IoU、旧缓存对比及椅脚两种覆盖见summary.json。']
    for v in values:lines.extend(['',f'## {v["id"]}',f'实例：{v["matching"]["by_class"]}',f'新PF语义类并集：{v["semantic_class_unions"]}',
      f'旧structure53同GT：{v["baseline_semantic_unions"]["structure53"]}',f'椅脚：{v["chair_support"]}'])
    lines.extend(['','## 范围与复现','仅3帧，首帧无暖机；时间与内存是本次单次PC记录，不称稳态、FPS或P95。不是NX测试。',
      '只保留原生chair/cardboard box；相关近义类可能被classes过滤漏掉，不事后改词表重跑。PF未覆盖不是判为地面。',
      'D07/D11仅复用既有语义缓存，地形能力不由物体实例效果整体替换。',
      '原合同在configs/yoloe_object_frontend_v1/contract.json；恢复合同为同目录recovery_01.json及recovery_02.json。原失败及0前向的归一化检查失败均保留，不能将本轮三次有效输出称全部历史调用仅三次。',
      '资源来源和SHA在models/yoloe_object_frontend_v1/pf_asset.json。',
      '冻结：.venv/Scripts/python.exe app/yoloe_pf_fixed_eval_v1.py --freeze',
      '执行：.venv/Scripts/python.exe app/yoloe_pf_fixed_eval_v1.py --run（已有执行锁拒绝重复）',
      '仅重建报告：.venv/Scripts/python.exe app/yoloe_pf_fixed_eval_v1.py --report（0模型前向）'])
    (OUT/'结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    page='<!doctype html><meta charset="utf-8"><title>PF固定三帧结果</title><style>body{font:17px/1.6 system-ui;max-width:1400px;margin:24px auto}img{max-width:100%}section{border-top:1px solid #ccc;padding-top:20px}</style><h1>YOLOE-26n-seg-PF 固定三帧</h1><p>'+str(totals)+'</p><p>非独立泛化、追踪或NX验证。仅chair/cardboard box固定类，不扫参。</p><a href="结果.md">结果说明</a> · <a href="summary.json">完整矩阵和缓存对照</a> · <a href="result.json">执行记录</a>'
    for f in inputs['frames']:
        sid=f['id'];page+=f'<section><h2>{sid}</h2><p>新PF输出</p><img src="{sid}/overlay.png"><p>原实例参考（蓝椅／粉上箱／橙下箱）</p><img src="../../object_frontend_inputs_v1/{sid}_instances_detail.png"><a href="{sid}/metrics.json">逐帧矩阵、分母和椅脚</a></section>'
    (OUT/'index.html').write_text(page,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze',action='store_true');group.add_argument('--run',action='store_true');group.add_argument('--report',action='store_true');args=parser.parse_args()
    freeze()if args.freeze else run()if args.run else report()
