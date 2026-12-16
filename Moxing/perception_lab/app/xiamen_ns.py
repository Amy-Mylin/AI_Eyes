"""厦门n/s独立初筛入口；统一1280参考画面，不修改旧推理接口。"""
import time
PROGRAM_START = time.perf_counter()

import argparse
import csv
import hashlib
import html
import importlib.metadata
import json
import os
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/xiamen_ns_v1"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
cv2.setNumThreads(2)


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(path.suffix, image)[1].tofile(str(path))


def file_key(url):
    return unquote(urlsplit(url).path).split("/wiki/")[-1].replace("_", " ")


def prepare_dataset():
    records = []
    csv_path = ROOT / "data/xiamen_extra/图片来源清单.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            records.append({"source_group":"user_extra", "path":"data/xiamen_extra/images/"+row["文件名"],
                            "file_page":row["来源页面链接"], "author":row["作者"],
                            "license":row["许可名称"], "license_url":row["许可链接"],
                            "date":row["拍摄日期"], "place":row["厦门具体地点"],
                            "provenance":row, "provenance_verification":"用户提供CSV；本轮不扩展在线核验"})
    old_root = ROOT / "data/xiamen_screening_v1"
    old_catalog = {r["catalog_id"]:r for r in read(old_root/"metadata/catalog.json")}
    old_variants = {r["catalog_id"]:r for r in read(old_root/"primary_variants.json")}
    for identifier in read(old_root/"selection.json"):
        item = old_catalog[identifier]
        records.append({"source_group":"existing_primary", "old_id":identifier,
                        "path":"data/xiamen_screening_v1/"+old_variants[identifier]["path"],
                        "file_page":item["info"]["descriptionurl"], "author":item["author"],
                        "license":item["license"], "license_url":item["license_url"],
                        "date":item["date"], "place":" / ".join(item["categories"]),
                        "provenance":item, "provenance_verification":"此前已缓存独立Commons文件元数据"})
    unique, duplicates, known = [], [], {}
    for item in records:
        key = file_key(item["file_page"])
        if key in known:
            kept = known[key]
            kept.setdefault("duplicate_aliases", []).append(item)
            duplicates.append({"kept":kept["path"], "removed_from_inference":item["path"],
                               "basis":"同一Commons原文件页；优先用户新提供原图", "file_key":key})
            continue
        item["id"] = f"X{len(unique)+1:02}"
        item["canonical_commons_file"] = key
        item["has_semantic_ground_truth"] = False
        known[key] = item
        unique.append(item)
    assert len(unique) == 22, len(unique)
    for item in unique:
        source = ROOT/item["path"]
        with Image.open(source) as header:
            item["stored_original_wh"] = list(header.size)
            item["exif_orientation"] = header.getexif().get(274, 1)
        started = time.perf_counter()
        blob = np.fromfile(source, dtype=np.uint8)
        read_done = time.perf_counter()
        image = cv2.imdecode(blob, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(source)
        decoded = time.perf_counter()
        height, width = image.shape[:2]
        scale = min(1.0, 1280/max(height,width))
        rh, rw = round(height*scale), round(width*scale)
        reference = cv2.resize(image, (rw,rh), interpolation=cv2.INTER_AREA)
        transformed = time.perf_counter()
        target = OUT/"reference"/(item["id"]+".png")
        write_image(target, reference)
        item.update(original_bytes=source.stat().st_size,
                    original_sha256=hashlib.sha256(blob).hexdigest(),
                    decoded_original_hw=[height,width], reference_hw=[rh,rw],
                    reference_file=str(target.relative_to(ROOT)),
                    source_to_reference=[[rw/width,0,0],[0,rh/height,0],[0,0,1]],
                    coordinate_convention="完整解码后画面、像素边界坐标；OpenCV应用EXIF方向，原存储尺寸另列",
                    source_read_ms=(read_done-started)*1000,
                    source_decode_ms=(decoded-read_done)*1000,
                    reference_resize_ms=(transformed-decoded)*1000)
        del image, reference, blob
    dump(OUT/"inputs.json", {"items":unique, "duplicates":duplicates,
                           "input_count":22, "reference_long_side":1280, "network_long_side":960,
                           "split":None, "no_semantic_ground_truth":True})
    print("22 full-view reference images ready; 2 duplicate aliases retained", flush=True)


def transform(reference, long_side=960):
    h,w = reference.shape[:2]
    nh,nw = round(h*long_side/max(h,w)),round(w*long_side/max(h,w))
    ph,pw = (nh+31)//32*32,(nw+31)//32*32
    top,left = (ph-nh)//2,(pw-nw)//2
    rgb = cv2.cvtColor(cv2.resize(reference,(nw,nh),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
    rgb = cv2.copyMakeBorder(rgb,top,ph-nh-top,left,pw-nw-left,cv2.BORDER_CONSTANT,value=(114,114,114))
    array = np.ascontiguousarray(rgb.transpose(2,0,1)[None])
    return array, {"reference_hw":[h,w], "valid_input_hw":[nh,nw], "tensor_hw":[ph,pw],
                   "pad_top_left":[top,left], "reference_to_input":[[nw/w,0,left],[0,nh/h,top],[0,0,1]]}


def quantiles(rows):
    return {key:{"p50":float(np.percentile([r[key] for r in rows],50)),
                 "p95":float(np.percentile([r[key] for r in rows],95)),
                 "p99":float(np.percentile([r[key] for r in rows],99)),
                 "max":float(max(r[key] for r in rows))}
            for key in rows[0] if key.endswith("_ms")}


def run_model(variant):
    import torch
    import torch.nn.functional as F
    from ultralytics import YOLO
    from resources import ResourceMonitor
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    target = OUT/variant
    target.mkdir(exist_ok=False)
    monitor = ResourceMonitor(target/"resources.jsonl")
    imported = time.perf_counter()
    wrapper = YOLO(str(ROOT/f"models/yolo26{variant}-sem.pt"), task="semantic")
    assert wrapper.task == "semantic" and type(wrapper.model).__name__ == "SemanticSegmentationModel"
    assert type(wrapper.model.model[-1]).__name__ == "SemanticSegment"
    names = {int(k):v for k,v in wrapper.model.names.items()}
    assert len(names) == 19 and names[0] == "road" and names[1] == "sidewalk"
    model = wrapper.model.eval().float().fuse(verbose=False).to("cuda",dtype=torch.float16)
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    info = {"variant":variant, "task":wrapper.task, "model_class":type(model).__name__,
            "head":type(model.model[-1]).__name__, "names":names,
            "parameters":sum(p.numel() for p in model.parameters()),
            "state_entries":len(model.state_dict()), "precision":"fp16", "backend":"pytorch",
            "ultralytics":importlib.metadata.version("ultralytics"), "torch":torch.__version__,
            "gpu":torch.cuda.get_device_name(), "batch":1}

    @torch.inference_mode()
    def infer(reference, size=960, capture=False):
        assert max(reference.shape[:2]) <= 1280
        torch.cuda.synchronize()
        start = time.perf_counter()
        array,tx = transform(reference,size)
        pre = time.perf_counter()
        tensor = torch.from_numpy(array).to("cuda",dtype=torch.float16).div_(255)
        torch.cuda.synchronize()
        copied = time.perf_counter()
        logits = model(tensor)
        if isinstance(logits,(tuple,list)):
            logits = logits[0]
        torch.cuda.synchronize()
        forward = time.perf_counter()
        assert logits.ndim == 4 and logits.shape[1] == 19
        raw = logits.cpu().numpy() if capture else None
        if capture:
            assert np.isfinite(raw).all()
        top,left = tx["pad_top_left"]
        nh,nw = tx["valid_input_hw"]
        logits = F.interpolate(logits,size=tx["tensor_hw"],mode="bilinear",align_corners=False)
        logits = logits[:,:,top:top+nh,left:left+nw]
        # 仅恢复到1280参考画面，禁止向6400万原像素放大19类logits。
        logits = F.interpolate(logits,size=tx["reference_hw"],mode="bilinear",align_corners=False)
        mask = logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
        torch.cuda.synchronize()
        end = time.perf_counter()
        return mask,{"preprocess_ms":(pre-start)*1000,"copy_normalize_ms":(copied-pre)*1000,
                     "model_ms":(forward-copied)*1000,"postprocess_ms":(end-forward)*1000,
                     "pipeline_ms":(end-start)*1000},tx,raw

    inputs = read(OUT/"inputs.json")["items"]
    images = [(item,cv2.imread(str(ROOT/item["reference_file"]))) for item in inputs]
    _,probe,probe_tx,probe_raw = infer(images[0][1],320,True)
    probe_done = time.perf_counter()
    np.savez_compressed(target/"probe_logits.npz",logits=probe_raw)
    _,first960,_,_ = infer(images[0][1])
    warmed = set()
    for _,image in images:
        shape = tuple(transform(image)[1]["tensor_hw"])
        if shape not in warmed:
            for _ in range(2):
                infer(image)
            warmed.add(shape)
    torch.cuda.reset_peak_memory_stats()
    timings = []
    with (target/"timings.jsonl").open("w",encoding="utf-8") as f:
        for repeat in range(3):
            for item,image in images:
                mask,timing,tx,_ = infer(image)
                row = {"id":item["id"],"repeat":repeat,**timing,"transform":tx}
                timings.append(row)
                f.write(json.dumps(row)+"\n")
                if repeat == 0:
                    write_image(target/"masks"/(item["id"]+".png"),mask)
                    dump(target/(item["id"]+"_output.json"),{
                        "output_frame":"1280-long-side reference, not original megapixel segmentation",
                        "output_hw":list(mask.shape), "source_hw":item["decoded_original_hw"],
                        "source_to_reference":item["source_to_reference"],"transform":tx,
                        "source_to_input":(np.array(tx["reference_to_input"])@np.array(item["source_to_reference"])).tolist(),
                        "class_pixel_counts":{str(k):int(v) for k,v in zip(*np.unique(mask,return_counts=True))},
                        "confidence":"not calibrated or provided", "semantic_ground_truth":False})
    summary = {"model":info,"startup":{"import_and_process_ms":(imported-PROGRAM_START)*1000,
                "model_load_ms":(loaded-imported)*1000,"cold_small320_probe":probe,
                "small_probe_input":probe_tx,"process_to_small_probe_result_ms":(probe_done-PROGRAM_START)*1000,
                "first960_after_small_probe":first960,"note":"fresh process; first CUDA probe is320; first960 is after that probe, not OS/disk cold start"},
               "warmup":"two runs for each actual tensor shape; small probe excluded from timing",
               "tensor_shapes":sorted(warmed), "timing_runs":len(timings),"repeats":3,
               "latency":quantiles(timings),
               "repeat_p95_ms":[quantiles([r for r in timings if r["repeat"]==i])["pipeline_ms"]["p95"] for i in range(3)],
               "peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),
               "peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved(),
               "resources":monitor.finish()}
    dump(target/"summary.json",summary)
    print(variant,"complete",summary["latency"]["pipeline_ms"],flush=True)


def make_previews():
    from runtime import CITY_COLORS
    data = read(OUT/"inputs.json")
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",17)
    cards = []
    for item in data["items"]:
        original = cv2.imread(str(ROOT/item["reference_file"]))
        panels = []
        for variant in ["reference","n","s"]:
            if variant == "reference":
                image = original
                label = item["id"]+" 完整参考画面（长边1280）"
            else:
                mask = cv2.imread(str(OUT/variant/"masks"/(item["id"]+".png")),cv2.IMREAD_GRAYSCALE)
                image = cv2.addWeighted(original,.5,CITY_COLORS[mask][:,:,::-1],.5,0)
                label = f"YOLO26{variant}-sem / 960 / FP16 / PyTorch"
            canvas = Image.new("RGB",(640,590),"#111827")
            rgb = Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            rgb.thumbnail((640,540))
            canvas.paste(rgb,((640-rgb.width)//2,45+(540-rgb.height)//2))
            ImageDraw.Draw(canvas).text((10,10),label,font=font,fill="white")
            panels.append(canvas)
        montage = Image.new("RGB",(1920,590))
        for index,panel in enumerate(panels):
            montage.paste(panel,(640*index,0))
        (OUT/"comparison").mkdir(exist_ok=True)
        montage.save(OUT/"comparison"/(item["id"]+".jpg"),quality=94)
        cards.append(f'<figure><h2>{item["id"]} {html.escape(item["place"])}</h2><a href="comparison/{item["id"]}.jpg"><img loading="lazy" src="comparison/{item["id"]}.jpg"></a><figcaption>{html.escape(item["author"])} · <a href="{html.escape(item["license_url"],quote=True)}">{html.escape(item["license"])}</a> · <a href="{html.escape(item["file_page"],quote=True)}">来源</a> · {html.escape(item["date"])}</figcaption></figure>')
    legend=" / ".join(f'<span style="border-left:14px solid rgb{tuple(map(int,color))};padding-left:4px">{name}</span>' for name,color in zip(read(OUT/"n/summary.json")["model"]["names"].values(),CITY_COLORS))
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>厦门n/s同帧初筛</title><style>body{font-family:Microsoft YaHei,system-ui;background:#111827;color:#eee;margin:24px}img{width:100%}a{color:#93c5fd}figure{margin:26px 0;border:1px solid #374151;padding:12px}p{line-height:1.7}</style><h1>厦门22张 · YOLO26n-sem / s-sem</h1><p>左为完整1280参考图，中为n，右为s。同预处理、960输入、FP16，单模型顺序测量。没有语义真值，不报准确率或mIoU。道路/人行道颜色不代表可通行，距离、玻璃碰撞与台阶高度均未验证。</p>'''+"<p>"+legend+"</p>"+"".join(cards)+"</html>"
    (OUT/"preview.html").write_text(doc,encoding="utf-8")
    print("22 comparisons and HTML saved",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","n","s","preview"])
    args=parser.parse_args()
    if args.action=="prepare":
        prepare_dataset()
    elif args.action=="preview":
        make_previews()
    else:
        run_model(args.action)
