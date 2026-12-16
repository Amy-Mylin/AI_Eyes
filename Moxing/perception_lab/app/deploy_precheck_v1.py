"""独立部署预检；FP32 CPU图与目标板状态分开，不改旧接口。"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT/"configs/deploy_precheck_v1"
OUT = ROOT/"results/deploy_precheck_v1"
MODEL = ROOT/"models/deploy_precheck_v1/yolo26n_sem_640x480_fp32_logits.onnx"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT/".cache/ultralytics"))
os.environ.setdefault("TORCH_HOME", str(ROOT/".cache/torch"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".cache/matplotlib"))
CONFIG = json.loads((CFG/"config.json").read_text(encoding="utf-8"))
cv2.setNumThreads(2)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def image_read(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"不可读图片: {path}")
    return image


def image_write(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(path.suffix, image)[1].tofile(str(path))


def preprocess(image):
    h,w = image.shape[:2]
    ih,iw = CONFIG["input_hw"]
    gain = min(ih/h, iw/w)
    nh,nw = round(h*gain),round(w*gain)
    top,left = (ih-nh)//2,(iw-nw)//2
    rgb = cv2.cvtColor(cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
    rgb = cv2.copyMakeBorder(rgb,top,ih-nh-top,left,iw-nw-left,
                             cv2.BORDER_CONSTANT,value=CONFIG["padding_rgb"])
    tensor = np.ascontiguousarray(rgb.transpose(2,0,1)[None],dtype=np.float32)/255.0
    tx = {"reference_hw":[h,w], "valid_hw":[nh,nw], "tensor_hw":[ih,iw],
          "pad_top_left":[top,left], "reference_to_input":[[nw/w,0,left],[0,nh/h,top],[0,0,1]],
          "coordinate_convention":"pixel boundaries; entire frame, no crop"}
    return tensor,tx


def restore(logits, tx):
    assert logits.shape[0:2] == (1,19) and np.isfinite(logits).all()
    # 两运行器共享同一CPU恢复；只还原到1280工作图，不触碰原始6400万像素。
    ih,iw = tx["tensor_hw"]
    h,w = tx["reference_hw"]
    top,left = tx["pad_top_left"]
    nh,nw = tx["valid_hw"]
    value = cv2.resize(logits[0].transpose(1,2,0),(iw,ih),interpolation=cv2.INTER_LINEAR)
    value = value[top:top+nh,left:left+nw]
    value = cv2.resize(value,(w,h),interpolation=cv2.INTER_LINEAR)
    return value.argmax(2).astype(np.uint8)


def environment():
    packages = {}
    for key in ["torch","torchvision","ultralytics","onnx","onnxruntime-gpu","onnxruntime","numpy","opencv-python"]:
        try:
            packages[key] = importlib.metadata.version(key)
        except importlib.metadata.PackageNotFoundError:
            packages[key] = None
    result = {"platform":platform.platform(), "machine":platform.machine(),
              "python":platform.python_version(), "packages":packages,
              "wsl_executable":shutil.which("wsl"), "docker_executable":shutil.which("docker")}
    if result["wsl_executable"]:
        proc = subprocess.run(["wsl.exe","--list","--verbose"],capture_output=True,timeout=20)
        raw = proc.stdout+proc.stderr
        text = raw.decode("utf-16-le",errors="replace") if b"\x00" in raw else raw.decode(errors="replace")
        result["wsl"] = {"returncode":proc.returncode,"output":text,
                         "usable_linux_detected":proc.returncode==0 and "VERSION" in text.upper()}
    save(OUT/"environment.json",result)
    print("environment saved; no OS installation or SSH",flush=True)


def torch_model():
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(CONFIG["cpu_threads"])
    weight = ROOT/CONFIG["weight"]
    assert hashlib.sha256(weight.read_bytes()).hexdigest()==CONFIG["weight_sha256"]
    wrapper = YOLO(str(weight),task="semantic")
    model = wrapper.model.eval().float().fuse(verbose=False).cpu()
    names = [model.names[k] for k in sorted(model.names)]
    assert wrapper.task=="semantic" and type(model).__name__=="SemanticSegmentationModel"
    assert type(model.model[-1]).__name__=="SemanticSegment" and names==CONFIG["class_names"]
    return model


def export_graph():
    import onnx
    import torch
    model = torch_model()
    dummy = torch.zeros(1,3,*CONFIG["input_hw"],dtype=torch.float32)
    started = time.perf_counter()
    with torch.inference_mode():
        torch.onnx.export(model,dummy,MODEL,opset_version=CONFIG["opset"],dynamo=False,
                          input_names=["rgb_0_1"],output_names=["semantic_logits"],
                          do_constant_folding=True)
    graph = onnx.load(MODEL)
    onnx.checker.check_model(graph,full_check=True)
    inferred = onnx.shape_inference.infer_shapes(graph)
    node_details = []
    for node in graph.graph.node:
        attrs = {}
        for attr in node.attribute:
            value = onnx.helper.get_attribute_value(attr)
            if isinstance(value,bytes):
                value=value.decode()
            elif isinstance(value,onnx.TensorProto):
                array=onnx.numpy_helper.to_array(value)
                value={"shape":list(array.shape),"dtype":str(array.dtype),"values":array.flatten().tolist() if array.size<=16 else "large constant"}
            attrs[attr.name]=value
        node_details.append({"name":node.name,"op":node.op_type,"domain":node.domain,
                             "inputs":list(node.input),"outputs":list(node.output),"attributes":attrs})
    dimensions = []
    for info in list(inferred.graph.input)+list(inferred.graph.output)+list(inferred.graph.value_info):
        if info.type.HasField("tensor_type"):
            shape = [dim.dim_param if dim.dim_param else int(dim.dim_value) if dim.HasField("dim_value") else None
                     for dim in info.type.tensor_type.shape.dim]
            dimensions.append({"name":info.name,"shape":shape})
    initializers={value.name:onnx.numpy_helper.to_array(value) for value in graph.graph.initializer}
    for node in graph.graph.node:
        if node.op_type=="Constant":
            for attr in node.attribute:
                if attr.name=="value":
                    initializers[node.output[0]]=onnx.numpy_helper.to_array(attr.t)
    nonconstant_params=[]
    for node in graph.graph.node:
        if node.op_type in {"Resize","Slice","Split","Reshape"}:
            nonconstant_params.append({"node":node.name,"op":node.op_type,
                                       "parameter_inputs":[{"name":name,"constant":name in initializers,
                                                            "value":initializers[name].tolist() if name in initializers else None}
                                                           for name in node.input[1:] if name]})
    io = {"inputs":[d for d in dimensions if d["name"] in {x.name for x in graph.graph.input}],
          "outputs":[d for d in dimensions if d["name"] in {x.name for x in graph.graph.output}]}
    summary = {"checker_pass":True,"opset":CONFIG["opset"],"export_seconds":time.perf_counter()-started,
               "sha256":hashlib.sha256(MODEL.read_bytes()).hexdigest(),"bytes":MODEL.stat().st_size,
               "io":io,"operators":dict(Counter(node.op_type for node in graph.graph.node)),
               "dynamic_dimensions":[d for d in dimensions if any(x is None or isinstance(x,str) for x in d["shape"])],
               "dimensions":dimensions,"nodes":node_details,"shape_parameter_audit":nonconstant_params,
               "task":"semantic logits","classes":CONFIG["class_names"],"model_license":"AGPL-3.0"}
    save(OUT/"graph_audit.json",summary)
    print("FP32 logits export/checker passed",io,summary["operators"],flush=True)


def cpu_session(profile=False):
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=CONFIG["cpu_threads"]
    options.inter_op_num_threads=1
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_profiling=profile
    options.profile_file_prefix=str(OUT/"ort_cpu_profile")
    session=ort.InferenceSession(str(MODEL),sess_options=options,providers=["CPUExecutionProvider"])
    assert session.get_providers()==["CPUExecutionProvider"]
    return session


def compare():
    import torch
    import psutil
    model=torch_model()
    started=time.perf_counter()
    session=cpu_session(True)
    session_load_ms=(time.perf_counter()-started)*1000
    corpus=load(ROOT/"results/xiamen_ns_v1/inputs.json")["items"]
    samples=[item for item in corpus if item["id"] in CONFIG["sample_ids"]]
    comparisons,timings=[],[]
    references=[]
    for item in samples:
        image=image_read(ROOT/item["reference_file"])
        assert max(image.shape[:2])<=1280
        array,tx=preprocess(image)
        # 检查真实RGB通道和浮点范围，补边归一化不得在转换器里重复执行。
        assert array.dtype==np.float32 and array.min()>=0 and array.max()<=1
        with torch.inference_mode():
            reference=model(torch.from_numpy(array)).numpy()
        begin=time.perf_counter()
        result=session.run(None,{session.get_inputs()[0].name:array})[0]
        first_ms=(time.perf_counter()-begin)*1000
        assert result.shape==reference.shape==(1,19,60,80)
        assert np.isfinite(result).all() and np.isfinite(reference).all()
        mask_a,mask_b=restore(reference,tx),restore(result,tx)
        delta=np.abs(result-reference)
        comparisons.append({"id":item["id"],"original_hw":item["decoded_original_hw"],
                            "source_to_reference":item["source_to_reference"],"transform":tx,
                            "source_to_input":(np.array(tx["reference_to_input"])@np.array(item["source_to_reference"])).tolist(),
                            "input_dtype":"float32","input_rgb":True,"output_shape":list(result.shape),
                            "output_dtype":str(result.dtype),"all_finite":True,
                            "max_absolute_logit_error":float(delta.max()),"mean_absolute_logit_error":float(delta.mean()),
                            "logits_allclose_rtol1e_3_atol1e_4":bool(np.allclose(result,reference,rtol=1e-3,atol=1e-4)),
                            "reference_class_agreement":float((mask_a==mask_b).mean()),
                            "different_reference_pixels":int((mask_a!=mask_b).sum()),
                            "first_image_call_ort_ms":first_ms})
        image_write(OUT/"pytorch_fp32"/(item["id"]+".png"),mask_a)
        image_write(OUT/"ort_cpu_fp32"/(item["id"]+".png"),mask_b)
        np.savez_compressed(OUT/(item["id"]+"_logits.npz"),pytorch=reference,ort_cpu=result)
        references.append((item,image))
    # 兼容性取证后停止profile，再测暖机时间，避免把诊断开销当部署速度。
    profile=Path(session.end_profiling())
    events=load(profile)
    providers=Counter(e.get("args",{}).get("provider") for e in events if e.get("args",{}).get("provider"))
    for _,image in references:
        array,_=preprocess(image)
        for _ in range(2):
            session.run(None,{session.get_inputs()[0].name:array})
    for repeat in range(3):
        for item,image in references:
            begin=time.perf_counter()
            array,tx=preprocess(image)
            prepared=time.perf_counter()
            result=session.run(None,{session.get_inputs()[0].name:array})[0]
            forwarded=time.perf_counter()
            mask=restore(result,tx)
            ended=time.perf_counter()
            timings.append({"id":item["id"],"repeat":repeat,"preprocess_ms":(prepared-begin)*1000,
                            "model_ms":(forwarded-prepared)*1000,"restore_ms":(ended-forwarded)*1000,
                            "pipeline_ms":(ended-begin)*1000})
    memory=psutil.Process().memory_info()
    summary={"pytorch_device":"cpu","ort_providers":session.get_providers(),"profile_provider_events":dict(providers),
             "ort_session_load_ms":session_load_ms,"threads":CONFIG["cpu_threads"],"comparisons":comparisons,
             "timings":timings,"latency":{key:{"p50":float(np.percentile([r[key] for r in timings],50)),
                                                  "p95":float(np.percentile([r[key] for r in timings],95)),
                                                  "max":max(r[key] for r in timings)}
                                         for key in ["preprocess_ms","model_ms","restore_ms","pipeline_ms"]},
             "peak_process_working_set_bytes":getattr(memory,"peak_wset",memory.rss),
             "memory_scope":"one precheck process includes Torch FP32 reference and ORT session; not board or standalone runtime peak",
             "speed_scope":"Windows x86-64 CPU only; not CM5 or RK3588 speed",
             "accuracy_measured":False,"profiling_during_warm_timing":False,
             "profile":str(profile.relative_to(ROOT))}
    save(OUT/"cpu_comparison.json",summary)
    print("CPU real-image comparison complete",summary["latency"],flush=True)


def infer_file(source, target):
    begin=time.perf_counter()
    image=image_read(source)
    decoded=time.perf_counter()
    h,w=image.shape[:2]
    factor=min(1,CONFIG["reference_long_side"]/max(h,w))
    reference=cv2.resize(image,(round(w*factor),round(h*factor)),interpolation=cv2.INTER_AREA)
    array,tx=preprocess(reference)
    prepared=time.perf_counter()
    session=cpu_session()
    loaded=time.perf_counter()
    result=session.run(None,{session.get_inputs()[0].name:array})[0]
    forwarded=time.perf_counter()
    mask=restore(result,tx)
    done=time.perf_counter()
    image_write(target,mask)
    save(target.with_suffix(".json"),{"source_hw":[h,w],"reference_hw":list(reference.shape[:2]),
                                      "transform":tx,"decode_ms":(decoded-begin)*1000,
                                      "prepare_ms":(prepared-decoded)*1000,"load_ms":(loaded-prepared)*1000,
                                      "model_ms":(forwarded-loaded)*1000,"restore_ms":(done-forwarded)*1000,
                                      "providers":session.get_providers(),"classes":CONFIG["class_names"],
                                      "torch_imported": "torch" in sys.modules})
    print(target,flush=True)


def adapt_resize():
    import onnx
    graph=onnx.load(MODEL)
    constants={value.name:onnx.numpy_helper.to_array(value) for value in graph.graph.initializer}
    for node in graph.graph.node:
        if node.op_type=="Constant":
            for attr in node.attribute:
                if attr.name=="value":
                    constants[node.output[0]]=onnx.numpy_helper.to_array(attr.t)
    changes=[]
    for node in graph.graph.node:
        if node.op_type!="Resize":
            continue
        attrs={a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
        scales=constants.get(node.input[2])
        assert attrs.get("mode")==b"nearest" and attrs.get("coordinate_transformation_mode")==b"asymmetric"
        assert attrs.get("nearest_mode")==b"floor" and np.array_equal(scales,[1,1,2,2])
        # 整数2倍nearest复制可换成half_pixel+默认round_prefer_floor；必须实测一致。
        keep=[a for a in node.attribute if a.name not in {"coordinate_transformation_mode","nearest_mode","cubic_coeff_a"}]
        del node.attribute[:]
        node.attribute.extend(keep+[onnx.helper.make_attribute("coordinate_transformation_mode","half_pixel")])
        changes.append({"node":node.name,"scales":scales.tolist(),
                        "before":"nearest/asymmetric/floor; cubic_coeff_a=-0.75",
                        "after":"nearest/half_pixel/default round_prefer_floor; unused cubic coefficient omitted"})
    assert len(changes)==2
    target=MODEL.with_name("yolo26n_sem_640x480_fp32_rknn_candidate.onnx")
    onnx.save(graph,target)
    onnx.checker.check_model(graph,full_check=True)
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=CONFIG["cpu_threads"]
    original=ort.InferenceSession(str(MODEL),sess_options=options,providers=["CPUExecutionProvider"])
    candidate=ort.InferenceSession(str(target),sess_options=options,providers=["CPUExecutionProvider"])
    comparisons=[]
    for item in load(ROOT/"results/xiamen_ns_v1/inputs.json")["items"]:
        if item["id"] not in CONFIG["sample_ids"]:
            continue
        tensor,tx=preprocess(image_read(ROOT/item["reference_file"]))
        a=original.run(None,{original.get_inputs()[0].name:tensor})[0]
        b=candidate.run(None,{candidate.get_inputs()[0].name:tensor})[0]
        comparisons.append({"id":item["id"],"logits_bit_exact":bool(np.array_equal(a,b)),
                            "max_absolute_error":float(np.max(np.abs(a-b))),
                            "reference_class_agreement":float((restore(a,tx)==restore(b,tx)).mean())})
    save(OUT/"resize_adaptation.json",{"model":str(target.relative_to(ROOT)),"checker_pass":True,
                                      "changes":changes,"comparisons":comparisons,
                                      "sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
                                      "rknn_conversion_executed":False,
                                      "scope":"ONNX-only candidate addressing documented Resize attributes; not compiled RKNN or board proof"})
    assert all(r["logits_bit_exact"] for r in comparisons)
    print("2 Resize nodes adapted; 4 real inputs bit-exact; RKNN conversion not executed",flush=True)


def report():
    env=load(OUT/"environment.json")
    graph=load(OUT/"graph_audit.json")
    comparison=load(OUT/"cpu_comparison.json")
    adapted=load(OUT/"resize_adaptation.json")
    standalone=load(OUT/"standalone_cpu.json")
    pypi=load(OUT/"evidence/onnxruntime_1.23.2_pypi.json")
    arm_wheels=[r["filename"] for r in pypi["urls"] if "aarch64" in r["filename"]]
    sdk_tree=load(OUT/"evidence/rknn-toolkit2_tree.json")
    sdk_wheels=[r["path"] for r in sdk_tree["tree"] if "rknn_toolkit2-2.5.0-cp311" in r["path"]]
    sentinel=np.empty((1,1,3),np.uint8)
    sentinel[0,0]=[5,17,231]
    prepared,tx=preprocess(sentinel)
    rgb=prepared[0,:,240,320]
    pad=prepared[0,:,0,0]
    assert np.allclose(rgb,np.array([231,17,5])/255,atol=1e-7)
    assert np.allclose(pad,114/255,atol=1e-7)
    save(OUT/"preprocessing_check.json",{"purpose":"预处理单元检查，不是模型结果",
                                         "bgr_input":[5,17,231],"normalized_rgb":rgb.tolist(),
                                         "padding":pad.tolist(),"pass":True})
    risk=[
        {"ops":["Conv","MaxPool","Add","Concat","Sigmoid","Mul"],
         "status":"资料有相关NPU算子，需实际编译检查融合/广播/形状",
         "actual":"60 Conv，核1×1/3×3，步长1/2，group含128深度卷积；SiLU为Sigmoid+Mul",
         "source":"ops PDF RK3588 pp71-76; graph_audit.json"},
        {"ops":["Resize"],"status":"原ONNX模型图的属性与文档配置有差异；另存候选已通过CPU等值检查，RKNN未编译",
         "actual":"2处nearest/asymmetric/floor、固定2倍；候选改half_pixel+默认nearest舍入，移除无关cubic系数",
         "source":"ops PDF pp104-105; resize_adaptation.json"},
        {"ops":["MatMul","Softmax","Transpose","Reshape"],
         "status":"注意力子图需核实NPU lowering、轴/尺寸、精度和CPU回退；不能按算子同名即判整图支持",
         "actual":"2 MatMul、1 Softmax(axis=-1)、2 Transpose、3 Reshape；文档exMatMul/Softmax有布局、轴及多核限制",
         "source":"ops PDF RK3588 pp106-108,123-124"},
        {"ops":["Shape","Gather","Div","Slice","Split","Constant"],
         "status":"固定IO仍有形状计算子图，须核实编译期折叠与Slice参数，不把推断未知维度称动态输入",
         "actual":f"Shape/Gather/Div各6、Slice12、Split2；shape inference有{len(graph['dynamic_dimensions'])}项中间符号/未知维度",
         "source":"graph_audit.json nodes/dimensions/shape_parameter_audit; ops PDF pp105-106"},
        {"ops":["model_output_layout"],"status":"19通道需查询输出fmt/stride/size_with_stride，防止按逻辑尺寸误读零拷贝内存",
         "actual":"当前ONNX为NCHW [1,19,60,80]；RK3588文档NHWC/NC1HWC2有对齐要求，NCHW条目无通道对齐要求，实际RKNN输出未测",
         "source":"ops PDF pp381-382"}
    ]
    save(OUT/"rknn_operator_risk.json",{"toolkit_version":"2.5.0","target":"rk3588",
                                        "rknn_conversion_executed":False,"risk_groups":risk})
    states={"cm5_arm64_cpu":{"candidate_status":"仅供测试",
                              "documented_support":"ONNX Runtime 1.23.2提供Linux aarch64 CPU wheels；须匹配Python/ABI/glibc",
                              "conversion":"FP32固定ONNX导出/checker成功，本机x86 CPU数值对照通过；不是ARM机器码编译或板端通过",
                              "target_board_run":"未执行；本轮未接入CM5，未SSH",
                              "full_parallel_system":"未执行；语音/空间/SLAM并行、2倍负载、内存余量、功耗热均未测"},
            "rk3588_rknn":{"candidate_status":"集成条件尚不明确",
                            "documented_support":"Toolkit2/Lite2/Runtime资料列RK3588，模型库有pp_liteseg等分割例，但YOLO26条目是检测，本模型整体支持未证",
                            "conversion":"未执行RKNN转换；仅保存ONNX适配候选并做CPU等值检查",
                            "target_board_run":"未执行；无本轮RK3588目标板/精确模组/驱动版本",
                            "full_parallel_system":"未执行；不得按TOPS或本机CPU/CUDA推断整机表现"}}
    save(OUT/"platform_status.json",states)
    manifest={"model_source":"https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-sem.pt",
              "weight":CONFIG["weight"],"weight_sha256":CONFIG["weight_sha256"],"license":"AGPL-3.0",
              "cpu_onnx":str(MODEL.relative_to(ROOT)),"cpu_onnx_sha256":graph["sha256"],
              "rknn_candidate":adapted["model"],"rknn_candidate_sha256":adapted["sha256"],
              "rknn_sdk_license":"Rockchip RKNN SDK License; model zoo Apache-2.0 is a different license",
              "rknn_tools_installed":False,"rknn_conversion_executed":False,
              "new_runtime_installations":[],"arm_cpu_wheels":arm_wheels,"rknn_cp311_linux_wheels":sdk_wheels,
              "existing_cuda_fp16_onnx_preserved":"models/yolo_960_fp16.onnx",
              "source_downloads":load(OUT/"evidence/source_downloads.json")}
    save(OUT/"artifact_manifest.json",manifest)
    rows=["|输入|最大logits绝对差|参考类别一致率|不同像素|","|---|---:|---:|---:|"]
    for row in comparison["comparisons"]:
        rows.append(f"|{row['id']}|{row['max_absolute_logit_error']:.8f}|{row['reference_class_agreement']*100:.6f}%|{row['different_reference_pixels']}|")
    time_rows=["|本机CPU分段（12次暖机后计时）|P50 ms|P95 ms|最大 ms|","|---|---:|---:|---:|"]
    for stage,values in comparison["latency"].items():
        time_rows.append(f"|{stage}|{values['p50']:.2f}|{values['p95']:.2f}|{values['max']:.2f}|")
    state_rows=["|路线|资料显示支持|转换成功|目标板运行成功|整机并行通过|","|---|---|---|---|---|"]
    for key,value in states.items():
        state_rows.append(f"|{key}（{value['candidate_status']}）|{value['documented_support']}|{value['conversion']}|{value['target_board_run']}|{value['full_parallel_system']}|")
    risk_rows=["|实际算子组|当前核查结论|证据|","|---|---|---|"]
    for row in risk:
        risk_rows.append(f"|{', '.join(row['ops'])}|{row['actual']}；{row['status']}|{row['source']}|")
    bytes_added=sum(p.stat().st_size for folder in [OUT,CFG,MODEL.parent] for p in folder.rglob("*") if p.is_file())
    content=f'''# 部署预检报告

日期：2026年11月1日。范围为独立部署协议预检；不训练、不开发语音/大模型、不改主方案、旧runtime或标注。本轮已读取根规则及主方案第0、2.3节；电脑只作开发测试，现有CM5不锁定最终计算平台。

## 结论与四个独立状态

**真实进展：已用真实n-sem权重导出固定FP32 logits ONNX；4张实际图片的本机ORT CPU与PyTorch FP32数值对照通过。另发现RKNN Resize属性风险并保存等值适配候选。未执行RKNN转换、任何板端模型运行或整机并行验证。**

{chr(10).join(state_rows)}

CM5现有套件仅供测试；RK3588精确核心板、国内供应、载板/供电/深度接口、尺寸及温升仍未核实，本轮软件资料不能把它升级成最终集成已通过。不预设Jetson或按桌面运行选择采购。

## 图与输入协议

来源为已有`models/yolo26n-sem.pt`，官方资产v8.4.0，SHA256 `{CONFIG['weight_sha256']}`，AGPL-3.0，用户已允许许可适合的预训练初始化；本轮仍只是公开基线，未训练。实际ultralytics8.4.194、PyTorch2.9.1+cu128、ONNX1.19.1、ORT1.23.2；实际类SemanticSegmentationModel、头SemanticSegment，19类映射逐项与配置核对。

新文件`{MODEL.relative_to(ROOT)}`（{graph['bytes']}字节）为FP32，opset17，输入`[1,3,480,640]`，输出`[1,19,60,80]`，checker/full_check通过。原CUDA FP16 ONNX保持原样，本轮不以它作为ARM CPU文件。640×480是本次协议预检形状，不是最终相机或训练分辨率定型。

用厦门X04停车街巷、X05玻璃店面、X06步行街、X14海滨步道4张既有真实参考PNG，完整工作图长边≤1280。RGB/255、FP32、批量1、等比fit+114补边；不裁近地面/上部。部分4:3图有效宽639、部分640，矩阵和补边逐图记录。输出只恢复到1280工作图，不放大至原始6400万像素。独立RGB哨兵/补边归一化检查通过；该哨兵仅单元检查，不是模型样本。CPU纯入口实际运行成功且`torch_imported={standalone['torch_imported']}`，可供板端以ORT CPU而非PyTorch/CUDA启动。

本次两个ONNX文件及通过结论均只针对**19类公开权重**。未来自训10类模型后，必须按新权重重新导出，更新当前配置和检查代码中的19类约束，重核实际输出维度、10类名称/ID映射、RGB预处理与输出恢复，再做运行器数值对照及RKNN转换验证；不能将本次19类通过结果直接沿用为10类部署通过。

Resize适配只修改**原ONNX模型图中的算子属性**，另存模型候选，不涉及修改照片文件或照片像素。

## 实际CPU对照（不是准确率）

同一预处理与CPU输出恢复，ORT只启用CPUExecutionProvider，profile实际事件为{comparison['profile_provider_events']}。所有logits有限，`rtol=1e-3, atol=1e-4`检查通过。

{chr(10).join(rows)}

这些是模型输出间一致性，不是准确率、mIoU或通行证明。原始低分辨率logits `.npz`、两运行器类别PNG与`cpu_comparison.json`保留。

本机为Windows AMD64 / Core Ultra9 275HX，4线程；每张预热2次，4图×3遍=12次计时，计时前已停止profile。读图、session加载、保存不计管线；恢复耗时包括1280×19类的CPU浮点缩放与argmax。

{chr(10).join(time_rows)}

本机ORT session加载{comparison['ort_session_load_ms']:.2f}ms。进程峰值工作集约{comparison['peak_process_working_set_bytes']/1024**2:.1f}MiB，包含同时常驻的PyTorch参照与ORT，不能视为板端或独立运行器峰值。**当前输出恢复比网络前向更重，加NPU不能自动消除CPU后处理成本；没有CM5/RK3588速度、内存、功耗或温升结果。** 初次带profile计时单独保留于evidence/initial_profiled_comparison.json，不与最终暖机计时混用。

## CM5 ARM64 CPU条件

官方PyPI固定版本1.23.2有Linux aarch64 CPU wheel，Python cp310/311/312/313，manylinux_2_27/2_28；需板端匹配Python ABI及glibc。官方CPU wheel为`onnxruntime`，不安装Windows/CUDA wheel。现有CM5记录仅提取身份/系统线索：Raspberry Pi Compute Module5 Rev1.0、Debian13/Trixie、aarch64，未读取凭据、未SSH；不以历史启动记录当作模型运行通过。

部署包需要新ONNX、configs/deploy_precheck_v1和独立入口，保留相对目录；板端用独立环境及`requirements-arm64.txt`，不复制Windows .venv。依赖/版本由板端再次核对，安装命令本轮未在板端执行。

## RKNN工具链与实际图风险

官方Toolkit2与Model Zoo当前版本2.5.0。QuickStart列Ubuntu18.04/20.04/22.04，建议Python3.8；仓库说明支持Python3.6–3.12，实际含cp311 Linux x86_64/aarch64 wheel。官方WSL说明验证过WSL2+Ubuntu22.04。本机`wsl --list --verbose`返回未安装WSL（returncode1），PATH未发现Docker，无现成兼容Linux环境；没有新装WSL/容器/SDK、没有改驱动或全局Python，故**RKNN转换未执行**。

板端需RKNPU驱动/Runtime配套；QuickStart建议驱动≥0.9.8，Toolkit2、rknn_server、librknnrt版本保持一致；Model Zoo2.5.0要求对应SDK≥2.5.0。模型库有pp_liteseg等语义分割示例，但YOLO26项明确是Object Detection，不证明本semantic图可运行。SDK使用Rockchip RKNN SDK License，限于约定的Rockchip兼容应用等条件；模型库Apache2.0不等于SDK或本权重可换证。

实际ONNX节点计数：`{graph['operators']}`。输入输出固定，但shape inference仍有{len(graph['dynamic_dimensions'])}项中间符号/未知维度，不代表存在动态输入；完整维度、节点属性及Slice参数依赖在graph_audit.json。

{chr(10).join(risk_rows)}

已另存`{adapted['model']}`，仅将2处固定整数2倍nearest换为half_pixel与默认舍入，并去除无关cubic属性。checker通过，4图CPU logits逐值完全一致（最大差0，参考类别图一致率100%）。这解决一个文档可见的属性风险，**不是已生成.rknn，不保证编译器接受、全NPU执行或目标精度**。MatMul/Softmax lowering、形状折叠、NPU/CPU分配及19通道输出布局仍要实际转换/板端核对。

后续若做RKNN，先以非量化/FP16路线核数值；INT8需独立校准与关键边缘验证。本ONNX已外部RGB/255，未来若在RKNN配置里烘入std=255，则主机应喂原始RGB uint8，不能再/255重复归一化；此约定本轮未作RKNN API实测。不能将SDK多核/TOPS直接当约2倍代表性负载余量，整机50%–60%可用内存目标和语音/几何/SLAM并行都未测。

## 复现与证据

```powershell
cd E:\\AI_Eyes\\Moxing\\perception_lab
.\\.venv\\Scripts\\python.exe app\\deploy_precheck_v1.py run
.\\.venv\\Scripts\\python.exe app\\deploy_precheck_v1.py adapt
.\\.venv\\Scripts\\python.exe app\\deploy_precheck_v1.py infer --image results\\xiamen_ns_v1\\reference\\X05.png --out results\\deploy_precheck_v1\\manual_cpu.png
```

`run`重新导出/对照仅写本预检目录；不自动下载、连接板子或装软件。纯CPU `infer`无需torch/onnx导出库。证据含environment.json、graph_audit.json、cpu_comparison.json、preprocessing_check.json、resize_adaptation.json、rknn_operator_risk.json、platform_status.json、artifact_manifest.json及evidence原始日志/源码/资料。新增文件约{bytes_added/1024**2:.1f}MiB，低于约3GiB增量预算，无新模型下载或训练。

官方来源：[ORT安装](https://onnxruntime.ai/docs/install/)、[ORT1.23.2官方PyPI元数据](https://pypi.org/pypi/onnxruntime/1.23.2/json)、[CM5硬件资料](https://www.raspberrypi.com/products/compute-module-5/)、[Toolkit2](https://github.com/airockchip/rknn-toolkit2)、[模型库](https://github.com/airockchip/rknn_model_zoo)、[RKNN SDK许可](https://github.com/airockchip/rknn-toolkit2/blob/master/LICENSE)。RK3588约束采用已下载官方2.5.0算子PDF的p75–76、104–108、123–124、381–382；对应截图/原文/校验在evidence，不以检测例子替代。
'''
    (OUT/"部署预检报告.md").write_text(content,encoding="utf-8")
    print("deployment report and four-state machine checks saved",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["run","environment","export","compare","adapt","report","infer"])
    parser.add_argument("--image",type=Path)
    parser.add_argument("--out",type=Path,default=OUT/"manual_cpu.png")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    MODEL.parent.mkdir(parents=True,exist_ok=True)
    if args.action=="run":
        environment()
        export_graph()
        compare()
    elif args.action=="environment":
        environment()
    elif args.action=="export":
        export_graph()
    elif args.action=="compare":
        compare()
    elif args.action=="adapt":
        adapt_resize()
    elif args.action=="report":
        report()
    else:
        if not args.image:
            parser.error("infer需要--image")
        infer_file(args.image,args.out)
