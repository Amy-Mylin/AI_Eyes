"""文件回放完整CPU管线；不联网、不访问摄像头、不管理服务。"""
import time
PROGRAM_START = time.perf_counter()

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
from array import array
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

IMPORT_DONE = time.perf_counter()
ROOT = Path(__file__).resolve().parents[1]
OVERLAY_LUT = None


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def proc_fields(path, keys):
    try:
        lines = path.read_text().splitlines()
        return {key: int(value.split()[0]) for line in lines if ":" in line
                for key,value in [line.split(":",1)] if key in keys}
    except (OSError, ValueError):
        return {}


def process_memory():
    status=proc_fields(Path("/proc/self/status"),{"VmRSS","VmHWM","RssAnon","RssFile","VmSwap","Threads"})
    result = {"proc_status_kib":{k:v for k,v in status.items() if k!="Threads"},
              "process_threads":status.get("Threads")}
    try:
        import resource
        result["ru_maxrss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["ru_maxrss_unit"] = "KiB" if sys.platform.startswith("linux") else "platform dependent"
    except ImportError:
        result["ru_maxrss"] = None
    if sys.platform == "win32":
        try:
            import psutil
            info = psutil.Process().memory_info()
            result.update(windows_rss_bytes=info.rss, windows_peak_working_set_bytes=info.peak_wset)
        except ImportError:
            pass
    return result


def command(args):
    if not shutil.which(args[0]):
        return {"available":False}
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=5)
        return {"available":True,"returncode":p.returncode,"stdout":p.stdout.strip(),"stderr":p.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"available":False,"error":str(error)}


def background(config):
    units = config["background_units"]
    return {"note":config["background_note"],"services_stopped_by_this_script":False,
            "isolation_claimed":False,"service_scope":"user; not-found/error does not mean stopped",
            "units":command(["systemctl","--user","show",*units,"--no-pager",
                "--property=Id,LoadState,ActiveState,SubState,MainPID,MemoryCurrent,CPUUsageNSec"]),
            "throttled":command(["vcgencmd","get_throttled"])}


def system_sample():
    temperatures,frequencies = {},{}
    for path in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            kind = (path.parent/"type").read_text().strip()
            temperatures[path.parent.name+":"+kind] = int(path.read_text())/1000
        except (OSError,ValueError):
            pass
    for path in Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_cur_freq"):
        try:
            frequencies[path.parent.name] = int(path.read_text())
        except (OSError,ValueError):
            pass
    try:
        loadavg = list(os.getloadavg())
    except (AttributeError,OSError):
        loadavg = None
    return {"process":process_memory(),"meminfo_kib":proc_fields(Path("/proc/meminfo"),
            {"MemTotal","MemFree","MemAvailable","Buffers","Cached","SwapTotal","SwapFree","CmaTotal","CmaFree"}),
            "temperature_c":temperatures,"cpu_frequency_khz":frequencies,"load_average":loadavg}


class Telemetry:
    def __init__(self, path, interval):
        self.path,self.interval = path,interval
        self.stop = threading.Event()
        self.error = None
        self.count = 0
        self.started = time.perf_counter()
        self.thread = threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def run(self):
        try:
            with self.path.open("w",encoding="utf-8") as file:
                while not self.stop.is_set():
                    row = {"elapsed_s":time.perf_counter()-self.started, **system_sample()}
                    line = json.dumps(row)+"\n"
                    if file.tell()+len(line.encode())>8*1024**2:
                        self.error = "telemetry_log_budget_reached"
                        break
                    file.write(line)
                    file.flush()
                    self.count += 1
                    self.stop.wait(self.interval)
        except Exception as error:
            self.error = repr(error)

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=3)


def preprocess(image, cfg):
    h,w = image.shape[:2]
    ih,iw = cfg["input_hw"]
    gain = min(ih/h,iw/w)
    nh,nw = round(h*gain),round(w*gain)
    top,left = (ih-nh)//2,(iw-nw)//2
    rgb = cv2.cvtColor(cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
    rgb = cv2.copyMakeBorder(rgb,top,ih-nh-top,left,iw-nw-left,cv2.BORDER_CONSTANT,value=cfg["padding_rgb"])
    data = np.ascontiguousarray(rgb.transpose(2,0,1)[None],dtype=np.float32)/255
    return data,{"reference_hw":[h,w],"tensor_hw":[ih,iw],"valid_hw":[nh,nw],"pad_top_left":[top,left],
                 "reference_to_input":[[nw/w,0,left],[0,nh/h,top],[0,0,1]]}


def resize_all(logits, tx):
    ih,iw = tx["tensor_hw"]
    h,w = tx["reference_hw"]
    nh,nw = tx["valid_hw"]
    top,left = tx["pad_top_left"]
    value = cv2.resize(logits[0].transpose(1,2,0),(iw,ih),interpolation=cv2.INTER_LINEAR)
    return cv2.resize(value[top:top+nh,left:left+nw],(w,h),interpolation=cv2.INTER_LINEAR)


def restore_stream(logits, tx, expected=None):
    ih,iw = tx["tensor_hw"]
    h,w = tx["reference_hw"]
    nh,nw = tx["valid_hw"]
    top,left = tx["pad_top_left"]
    best = np.full((h,w),-np.inf,np.float32)
    labels = np.zeros((h,w),np.uint8)
    max_error = 0.0
    tie_pixels = np.zeros((h,w),bool) if expected is not None else None
    for category in range(logits.shape[1]):
        plane = cv2.resize(logits[0,category],(iw,ih),interpolation=cv2.INTER_LINEAR)
        plane = cv2.resize(plane[top:top+nh,left:left+nw],(w,h),interpolation=cv2.INTER_LINEAR)
        if expected is not None:
            max_error = max(max_error,float(np.max(np.abs(plane-expected[:,:,category]))))
            equal = plane==best
        greater = plane>best
        if expected is not None:
            tie_pixels[greater] = False
            tie_pixels[equal] = True
        # 严格大于才更新，最大值并列时保留较小类别ID，与np.argmax一致。
        best[greater] = plane[greater]
        labels[greater] = category
    return labels,{"max_resized_logit_error":max_error,
                   "pixels_tied_at_final_best":int(tie_pixels.sum()) if tie_pixels is not None else None}


def frame(sample, session, cfg, method, overlay):
    start = time.perf_counter()
    blob = np.fromfile(ROOT/sample["path"],np.uint8)
    read_done = time.perf_counter()
    image = cv2.imdecode(blob,cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(sample["path"])
    decoded = time.perf_counter()
    sh,sw = image.shape[:2]
    scale = min(1.0,cfg["reference_long_side"]/max(sh,sw))
    if scale<1:
        image = cv2.resize(image,(round(sw*scale),round(sh*scale)),interpolation=cv2.INTER_AREA)
    referenced = time.perf_counter()
    tensor,tx = preprocess(image,cfg)
    prepared = time.perf_counter()
    logits = session.run(None,{session.get_inputs()[0].name:tensor})[0]
    forwarded = time.perf_counter()
    if list(logits.shape)!=cfg["output_shape"] or not np.isfinite(logits).all():
        raise ValueError("实际输出不是有限的19类预期形状")
    if method=="baseline":
        mask = resize_all(logits,tx).argmax(2).astype(np.uint8)
    else:
        mask,_ = restore_stream(logits,tx)
    restored = time.perf_counter()
    rendered = None
    if overlay:
        # 候选仅替换查表方式，直接生成连续BGR，颜色和混合权重不变。
        colors = (cv2.applyColorMap(mask, OVERLAY_LUT) if OVERLAY_LUT is not None
                  else np.asarray(cfg["colors_rgb"],np.uint8)[mask][:,:,::-1])
        rendered = cv2.addWeighted(image,.5,colors,.5,0)
    end = time.perf_counter()
    row = {"id":sample["id"],"read_ms":(read_done-start)*1000,"decode_ms":(decoded-read_done)*1000,
           "reference_resize_ms":(referenced-decoded)*1000,"preprocess_ms":(prepared-referenced)*1000,
           "forward_ms":(forwarded-prepared)*1000,"restore_ms":(restored-forwarded)*1000,
           "overlay_ms":(end-restored)*1000,"frame_ms":(end-start)*1000,
           "source_hw":[sh,sw],"transform":tx}
    return row,mask,rendered


def validate(session,cfg,out):
    results=[]
    for sample in cfg["samples"]:
        image=cv2.imdecode(np.fromfile(ROOT/sample["path"],np.uint8),cv2.IMREAD_COLOR)
        assert max(image.shape[:2])<=cfg["reference_long_side"]
        tensor,tx=preprocess(image,cfg)
        logits=session.run(None,{session.get_inputs()[0].name:tensor})[0]
        assert list(logits.shape)==cfg["output_shape"] and np.isfinite(logits).all()
        full=resize_all(logits,tx)
        baseline=full.argmax(2).astype(np.uint8)
        streamed,detail=restore_stream(logits,tx,full)
        difference=baseline!=streamed
        pc_path=ROOT/sample["pc_mask"]
        pc=cv2.imread(str(pc_path),cv2.IMREAD_GRAYSCALE) if pc_path.exists() else None
        row={"id":sample["id"],"pixels":int(baseline.size),"different_pixels":int(difference.sum()),
             "class_agreement":float((~difference).mean()),"first_difference_yx":np.argwhere(difference)[:16].tolist(),
             "pc_mask_available":pc is not None,"pc_baseline_class_agreement":float((pc==baseline).mean()) if pc is not None else None,
             "tie_rule":"strict >; lowest class ID wins",**detail}
        results.append(row)
        del image,tensor,logits,full,baseline,streamed,difference,pc
    write_json(out/"validation.json",{"comparisons":results,"accuracy_measured":False,
               "memory_comparison_valid":False,"reason":"validation holds both restore representations; use fresh benchmark processes for memory",
               "all_pixel_identical":all(r["different_pixels"]==0 for r in results),
               "scope":"only these four real images on this platform; not a proof of arbitrary-image equivalence"})
    print(json.dumps({"all_pixel_identical":all(r["different_pixels"]==0 for r in results),"rows":results}),flush=True)


def main():
    global OVERLAY_LUT
    parser=argparse.ArgumentParser(description="本次固定ORT CPU spin=0、inter-op=1；仅本地文件回放，不管理用户服务。",
                                 epilog="逐类恢复目前只在PC四图验证类别一致，不能宣称任意图/ARM平台完全等值。")
    parser.add_argument("--mode",choices=["benchmark","validate"],default="benchmark")
    parser.add_argument("--config",type=Path,default=ROOT/"configs/cm5_pipeline_v1/config.json")
    parser.add_argument("--threads",type=int,choices=[1,2,4],default=4)
    parser.add_argument("--restore",choices=["baseline","per_class"],default="baseline")
    parser.add_argument("--iterations",type=int,default=0)
    parser.add_argument("--seconds",type=float,default=0)
    parser.add_argument("--warmup",type=int,default=3)
    parser.add_argument("--overlay",action="store_true")
    parser.add_argument("--overlay-impl",choices=["numpy","opencv_lut"],default="numpy")
    parser.add_argument("--compare-pc-masks",action="store_true")
    parser.add_argument("--save-first",action="store_true")
    parser.add_argument("--telemetry-seconds",type=float,default=1)
    parser.add_argument("--max-log-mib",type=float,default=32)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if min(args.iterations,args.seconds,args.warmup)<0 or args.telemetry_seconds<=0 or args.max_log_mib<=0:
        parser.error("次数/秒数不可为负；采样间隔与日志预算须为正")
    if args.iterations==0 and args.seconds==0:
        args.iterations=100
    args.out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(args.config.read_text(encoding="utf-8"))
    if args.overlay_impl == "opencv_lut":
        OVERLAY_LUT = np.zeros((256,1,3),np.uint8)
        OVERLAY_LUT[:len(cfg["colors_rgb"]),0] = np.asarray(cfg["colors_rgb"],np.uint8)[:,::-1]
    cv2.setNumThreads(args.threads)
    model=ROOT/cfg["model"]
    assert hashlib.sha256(model.read_bytes()).hexdigest()==cfg["model_sha256"]
    initial_system=system_sample()
    initial_background=background(cfg)
    telemetry=Telemetry(args.out/"telemetry.jsonl",args.telemetry_seconds)
    options=ort.SessionOptions()
    options.intra_op_num_threads=args.threads
    options.inter_op_num_threads=1
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning","0")
    session_start=time.perf_counter()
    session=ort.InferenceSession(str(model),sess_options=options,providers=["CPUExecutionProvider"])
    session_done=time.perf_counter()
    assert session.get_providers()==["CPUExecutionProvider"]
    assert session.get_inputs()[0].shape==[1,3,*cfg["input_hw"]]
    assert session.get_inputs()[0].type=="tensor(float)" and session.get_outputs()[0].shape==cfg["output_shape"]
    assert len(cfg["class_names"])==19
    sentinel=np.full((2,2,3),[5,17,231],np.uint8)
    sentinel_tensor,_=preprocess(sentinel,cfg)
    assert np.allclose(sentinel_tensor[0,:,240,320],np.array([231,17,5])/255,atol=1e-7)
    metadata={"mode":args.mode,"restore":args.restore,"threads":args.threads,"opencv_threads":cv2.getNumThreads(),
              "ort_intra_op_allow_spinning":"0 (fixed test setting)","ort_inter_op_threads":1,
              "overlay":args.overlay,"overlay_impl":args.overlay_impl,"platform":platform.platform(),"machine":platform.machine(),"python":platform.python_version(),
              "numpy":np.__version__,"opencv":cv2.__version__,"onnxruntime":ort.__version__,"torch_imported":"torch" in sys.modules,
              "model":cfg["model"],"model_sha256":cfg["model_sha256"],"providers":session.get_providers(),
              "input_shape":session.get_inputs()[0].shape,"output_shape":session.get_outputs()[0].shape,
              "affinity":sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
              "background_start":initial_background,"system_start":initial_system,
              "isolation_claimed":False,"memory_attribution":"process VmHWM/RSS/ru_maxrss are separate from whole-system meminfo; no system-delta attribution",
              "source":"local static reference-file replay, not camera FPS","config":cfg}
    write_json(args.out/"metadata.json",metadata)
    try:
        if args.mode=="validate":
            validate(session,cfg,args.out)
            return
        cold,mask,rendered=frame(cfg["samples"][0],session,cfg,args.restore,args.overlay)
        write_json(args.out/"cold_start.json",{"imports_ms":(IMPORT_DONE-PROGRAM_START)*1000,
                   "session_load_ms":(session_done-session_start)*1000,"first_frame":cold,
                   "process_to_first_frame_ms":(time.perf_counter()-PROGRAM_START)*1000,"memory":process_memory(),
                   "scope":"fresh process; no OS page-cache flush; first frame not included in warm percentiles"})
        del mask,rendered
        for i in range(args.warmup):
            _,mask,rendered=frame(cfg["samples"][i%len(cfg["samples"])],session,cfg,args.restore,args.overlay)
            del mask,rendered
        metrics={}
        count=0
        comparison_done=set()
        comparison_rows=[]
        reason="completed"
        measured_start=time.perf_counter()
        with (args.out/"frames.jsonl").open("w",encoding="utf-8") as log:
            while True:
                elapsed=time.perf_counter()-measured_start
                if (args.iterations and count>=args.iterations) or (args.seconds and elapsed>=args.seconds):
                    break
                if count>=100000 or log.tell()>=args.max_log_mib*1024**2 or telemetry.error:
                    reason=telemetry.error or "bounded_log_or_sample_budget_reached"
                    break
                sample=cfg["samples"][count%len(cfg["samples"])]
                row,mask,rendered=frame(sample,session,cfg,args.restore,args.overlay)
                row.update(index=count,elapsed_s=time.perf_counter()-measured_start)
                if args.compare_pc_masks and sample["id"] not in comparison_done:
                    path=ROOT/sample["pc_mask"]
                    pc=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE) if path.exists() else None
                    comparison_rows.append({"id":sample["id"],"available":pc is not None,
                        "class_agreement_not_accuracy":float((pc==mask).mean()) if pc is not None and pc.shape==mask.shape else None})
                    comparison_done.add(sample["id"])
                    del pc
                if args.save_first and count==0:
                    cv2.imencode(".png",mask)[1].tofile(str(args.out/"first_mask.png"))
                    if rendered is not None:
                        cv2.imencode(".jpg",rendered)[1].tofile(str(args.out/"first_overlay.jpg"))
                for key,value in row.items():
                    if key.endswith("_ms"):
                        metrics.setdefault(key,array("d")).append(value)
                log.write(json.dumps(row)+"\n")
                count+=1
                del mask,rendered,row
        duration=time.perf_counter()-measured_start
        percentiles={key:{"p50":float(np.percentile(np.frombuffer(values),50)),
                          "p95":float(np.percentile(np.frombuffer(values),95)),
                          "p99":float(np.percentile(np.frombuffer(values),99)),
                          "max":float(max(values))} for key,values in metrics.items()}
        write_json(args.out/"summary.json",{"frames":count,"measured_seconds":duration,"throughput_file_replay_fps":count/duration,
                    "termination_reason":reason,"warmup_frames_excluded":args.warmup,"cold_first_excluded":True,
                    "latency":percentiles,"peak_process_memory":process_memory(),"system_end":system_sample(),
                    "background_end":background(cfg),"pc_mask_comparison":comparison_rows,
                    "statistics":"exact numeric samples bounded at100000; no image/output cache; JSONL capped, benchmark stops at budget",
                    "timing_scope":"frame_ms includes read/decode/reference resize/RGB-resize-normalize/forward/restore/optional overlay; logging, telemetry, optional first-save and PC-mask audit outside frame_ms but included in loop throughput",
                    "isolation_claimed":False,"torch_imported":"torch" in sys.modules})
        print(json.dumps({"frames":count,"file_replay_fps":count/duration,"frame_p95_ms":percentiles["frame_ms"]["p95"],"memory":process_memory()}),flush=True)
    finally:
        telemetry.finish()


if __name__=="__main__":
    main()
