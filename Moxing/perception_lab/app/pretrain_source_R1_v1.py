"""R1八图原类别观察：Cityscapes19/ADE150；不把跨标签输出计算成同类mIoU。"""
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pretrain_source_R1_v1"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
from annotation_pilot_v1 import font
from training_gate_v1 import read, save, sha
from semantic10_metrics_v1 import validate_human_truth

IDS = ["X01", "X04", "X14", "X17", "C03", "C05", "C14", "C17"]
SOURCES = {
    "Cityscapes19": ("models/yolo26n-sem.pt", "f3f293cca764de1f93044030d8d5612de9c5ffbf37c9c8ea1b69418b73038999", 19),
    "ADE150": ("models/ade20k_candidate_v1/yolo26n-sem-ade20k.pt", "68ac71bef2868c987fff7cd7c49cb656922f6d8447ad21af3893305577435000", 150),
}
CITY_ZH = "车行道路|人行道|建筑|墙|围栏|立杆|交通灯|交通标志|植被|地形地面|天空|人|骑乘者|轿车|卡车|公交车|轨道车辆|摩托车|自行车".split("|")
ADE_ZH = "墙|建筑|天空|地板|树木|天花板|道路|床|窗玻璃|草|柜子|人行道|人|泥土地面|门|桌子|山|植物|窗帘|椅子|汽车|水|画|沙发|架子|房屋|海|镜子|地毯|田地|扶手椅|座位|围栏|书桌|岩石|衣柜|灯具|浴缸|栏杆|靠垫|底座|箱体（材质未知）|柱子|招牌|抽屉柜|柜台|沙地|洗手池|高楼|壁炉|冰箱|看台|路径|台阶|跑道|箱柜|台球桌|枕头|纱门|楼梯通道|河流|桥|书架|百叶窗|茶几|坐便器|花|书|小山|长椅|台面|炉灶|棕榈|厨房岛台|电脑|转椅|小船|吧台|街机|棚屋|公交车|毛巾|灯光装置|卡车|塔|吊灯|遮阳篷|路灯|隔间|电视|飞机|土路|衣物|立杆|陆地|楼梯扶手|自动扶梯|软脚凳|瓶子|餐边柜|海报|舞台|面包车|轮船|喷泉|传送带|顶篷|洗衣机|玩具|游泳池|凳子|桶|篮子|瀑布|帐篷|包袋|小摩托|摇篮|烤箱|球|食物|单级台阶|储罐|商标|微波炉|锅盆|动物|自行车|湖|洗碗机|屏风|毯子|雕塑|罩|壁灯|花瓶|交通灯|托盘|垃圾桶|风扇|码头|显像管屏幕|盘子|显示器|公告板|淋浴装置|暖气片|玻璃|时钟|旗帜".split("|")


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def prepare(rgb):
    h, w = rgb.shape[:2]
    gain = 960 / max(h, w)
    nh, nw = round(h*gain), round(w*gain)
    ih, iw = (nh+31)//32*32, (nw+31)//32*32
    top, left = (ih-nh)//2, (iw-nw)//2
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = cv2.copyMakeBorder(resized, top, ih-nh-top, left, iw-nw-left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)/255, {
        "reference_hw": [h, w], "tensor_hw": [ih, iw], "valid_hw": [nh, nw], "pad_top_left": [top, left],
        "reference_to_input": [[nw/w, 0, left], [0, nh/h, top], [0, 0, 1]], "crop": False}


def restore(raw, tx, scratch):
    # 两次都整块多通道cv2.resize；memmap仅替换输出存储，不逐类别重采样。
    ih, iw = tx["tensor_hw"]
    h, w = tx["reference_hw"]
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    nc = raw.shape[1]
    full = cv2.resize(raw[0].transpose(1, 2, 0), (iw, ih), interpolation=cv2.INTER_LINEAR)
    mapped = np.memmap(scratch, mode="w+", dtype=np.float32, shape=(h, w, nc))
    actual = cv2.resize(full[top:top+nh, left:left+nw], (w, h), dst=mapped, interpolation=cv2.INTER_LINEAR)
    if not np.shares_memory(actual, mapped):
        raise RuntimeError("OpenCV未使用指定的连续输出存储")
    prediction = np.empty((h, w), np.uint8)
    for row in range(0, h, 64):
        block = mapped[row:row+64]
        if not np.isfinite(block).all():
            raise RuntimeError("恢复logits非有限")
        prediction[row:row+64] = block.argmax(2).astype(np.uint8)
    del block, actual, full
    mapped.flush()
    mapped._mmap.close()
    del mapped
    # 仅删除本进程明确命名、已关闭的临时文件，保留原始低分辨率logits。
    if not scratch.resolve().is_relative_to((OUT / "scratch").resolve()):
        raise RuntimeError("临时路径越界")
    scratch.unlink()
    return prediction


def restore_storage_check():
    rows = []
    for nc in (19, 150):
        raw = np.random.default_rng(20261101).normal(size=(1, nc, 5, 7)).astype(np.float32)
        tx = {"reference_hw": [89, 61], "tensor_hw": [40, 56], "valid_hw": [36, 50], "pad_top_left": [2, 3]}
        full = cv2.resize(raw[0].transpose(1, 2, 0), (56, 40), interpolation=cv2.INTER_LINEAR)
        expected = cv2.resize(full[2:38, 3:53], (61, 89), interpolation=cv2.INTER_LINEAR)
        path = OUT / "scratch" / f"synthetic_{nc}.f32"
        target = np.memmap(path, mode="w+", dtype=np.float32, shape=expected.shape)
        actual = cv2.resize(full[2:38, 3:53], (61, 89), dst=target, interpolation=cv2.INTER_LINEAR)
        assert np.array_equal(actual, expected)
        del actual
        target._mmap.close()
        del target
        path.unlink()
        pred = restore(raw, tx, OUT / "scratch" / f"synthetic_restore_{nc}.f32")
        assert np.array_equal(pred, expected.argmax(2).astype(np.uint8))
        rows.append({"channels": nc, "continuous_logits_bit_exact": True, "argmax_exact": True})
    save(OUT / "restore_storage_equivalence.json", {"passed": True, "tests": rows,
        "algorithm": "same two full-multichannel cv2.INTER_LINEAR resizes; memmap destination only"})


def main():
    with (OUT / "execution_lock.json").open("x", encoding="utf-8") as stream:
        json.dump({"samples": IDS, "sources": SOURCES, "new_optimizer_steps": 0}, stream)
    (OUT / "scratch").mkdir()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("当前固定CUDA条件不可用")
    assert len(ADE_ZH) == 150 and len(CITY_ZH) == 19
    restore_storage_check()
    fixed = read(ROOT / "results/development_pilot_v1/frozen_inputs/manifest.json")
    records, bindings, model_info = [], [], {}
    started = time.perf_counter()
    for role, (relative, digest, nc) in SOURCES.items():
        path = ROOT / relative
        assert sha(path) == digest
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = (checkpoint.get("ema") or checkpoint["model"]).float().eval()
        assert type(model).__name__ == "SemanticSegmentationModel" and type(model.model[-1]).__name__ == "SemanticSegment"
        assert model.model[-1].nc == nc and len(model.names) == nc
        names = {int(k): v for k, v in model.names.items()}
        model.model[-1].export = False
        model.to("cuda")
        model_info[role] = {"path": relative, "sha256": digest, "classes": nc, "original_names": names,
            "parameter_count_unfused": sum(p.numel() for p in model.parameters()), "model_class": type(model).__name__,
            "head_class": type(model.model[-1]).__name__, "new_optimizer_steps": 0}
        save(OUT / (role + "_model.json"), model_info[role])
        folder = OUT / role
        folder.mkdir()
        for sid in IDS:
            item = next(v for v in fixed["items"] if v["id"] == sid)
            for file in item["files"].values():
                assert sha(ROOT / file["path"]) == file["sha256"]
            ann = read(ROOT / item["files"]["annotation"]["path"])
            validate_human_truth(ann, item["files"]["mask"]["sha256"], read(ROOT / item["files"]["approval"]["path"]))
            with Image.open(ROOT / item["files"]["image"]["path"]) as image:
                rgb = np.asarray(image.convert("RGB")).copy()
            array, tx = prepare(rgb)
            kind = "seen_dev_holdout" if sid in ("X01", "X14") else "train_development_diagnostic"
            b = read(ROOT / f"results/development_pilot_v1/stage_B/diagnostics/epoch_20/{kind}/metrics.json")
            b = next(v for v in b["samples"] if v["id"] == sid)
            assert array_sha(array) == b["input_tensor_sha256"] and tx == b["transform"]
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                raw = model(torch.from_numpy(array).to("cuda")).cpu().numpy()
            assert raw.ndim == 4 and raw.shape[1] == nc and np.isfinite(raw).all()
            raw_path = folder / (sid + "_logits.npz")
            np.savez_compressed(raw_path, logits=raw)
            prediction = restore(raw, tx, OUT / "scratch" / (role + "_" + sid + ".f32"))
            target = folder / (sid + ".png")
            Image.fromarray(prediction).save(target)
            assert np.array_equal(np.asarray(Image.open(target)), prediction)
            record = {"source": role, "id": sid, "input_tensor_sha256": array_sha(array), "transform": tx,
                "raw_shape": list(raw.shape), "raw_sha256": array_sha(raw), "raw_file": str(raw_path.relative_to(ROOT)),
                "raw_file_sha256": sha(raw_path), "prediction": str(target.relative_to(ROOT)), "prediction_sha256": sha(target),
                "original_class_histogram": {int(k): int(v) for k, v in zip(*np.unique(prediction, return_counts=True))},
                "GPU_peak_allocated_bytes": torch.cuda.max_memory_allocated(), "GPU_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "scope": "原类别定性观察，非跨标签质量评分"}
            records.append(record)
            if role == "Cityscapes19":
                bindings.append(item)
            save(OUT / "progress.json", {"source": role, "id": sid, "completed_forwards": len(records), "total": 16})
            print(json.dumps({"source": role, "id": sid, "native_classes": nc, "completed": len(records)}, ensure_ascii=False), flush=True)
            del raw, prediction, rgb, array
            gc.collect()
        del model, checkpoint
        torch.cuda.empty_cache()
    save(OUT / "input_bindings.json", bindings)
    save(OUT / "R1_result.json", {"completed": True, "samples": records, "models": model_info,
        "elapsed_seconds": time.perf_counter()-started, "new_optimizer_steps": 0, "cross_taxonomy_miou_calculated": False,
        "source_sha256": sha(Path(__file__)), "environment": {n: importlib.metadata.version(n) for n in ("torch", "ultralytics", "numpy", "opencv-python")}})
    render(records, model_info, bindings)
    shutil.copyfile(Path(__file__), OUT / ("source_" + sha(Path(__file__))[:16] + ".py"))


def render(records, model_info, bindings):
    import colorsys
    import html
    panels = []
    for sid in IDS:
        item = next(v for v in bindings if v["id"] == sid)
        raw = Image.open(ROOT / item["files"]["image"]["path"]).convert("RGB")
        gt = np.asarray(Image.open(ROOT / item["files"]["mask"]["path"]))
        schema = read(ROOT / item["files"]["schema"]["path"])
        palette_gt = np.full((256, 3), 150, np.uint8)
        for row in schema["classes"]:
            palette_gt[row["id"]] = row["rgb"]
        parts = [("原工作图", raw), ("旧10类GT：只作旁观参照", Image.fromarray(palette_gt[gt]))]
        legends = []
        for role, zh in (("Cityscapes19", CITY_ZH), ("ADE150", ADE_ZH)):
            r = next(x for x in records if x["source"] == role and x["id"] == sid)
            pred = np.asarray(Image.open(ROOT / r["prediction"]))
            nc = model_info[role]["classes"]
            palette = np.array([np.array(colorsys.hsv_to_rgb((k*.61803398875)%1, .72, .95))*255 for k in range(nc)], np.uint8)
            blended = (np.asarray(raw).astype(np.float32)*.3 + palette[pred].astype(np.float32)*.7).astype(np.uint8)
            parts.append((role+"原类别预测叠加", Image.fromarray(blended)))
            used = sorted(r["original_class_histogram"], key=lambda k: int(r["original_class_histogram"][k]), reverse=True)
            legend = "、".join(f"{k} {zh[int(k)]} ({model_info[role]['original_names'][int(k)]})" for k in used)
            legends.append("<p><b>"+role+"本图原类：</b>"+html.escape(legend)+"</p>")
        sheet = Image.new("RGB", (1600, 750), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), sid+"：相同长边960完整画面；保留19/150原类，不计算跨标签总mIoU", font=font(21), fill="black")
        for k, (title, image) in enumerate(parts):
            draw.text((k*400+8, 48), title, font=font(17), fill="black")
            view = ImageOps.contain(image, (388, 650))
            sheet.paste(view, (k*400+(400-view.width)//2, 85+(650-view.height)//2))
        sheet.save(OUT / (sid + "_native_comparison.png"))
        panels.append("<h2>"+sid+"</h2><img src='"+sid+"_native_comparison.png'>"+"".join(legends))
    document = "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>R1预训练原类别观察</title><style>body{max-width:1600px;margin:28px auto;padding:0 20px;font:16px/1.65 system-ui;color:#172033;background:#f8fafc}img{max-width:100%;border:1px solid #cbd5e1}p{overflow-wrap:anywhere}</style><h1>R1：Cityscapes19与ADE150原类别观察</h1><p>固定8张已看开发图；完整画面长边960，原类别和names不改。旧10类GT只作旁观参照，标签集合不同，不计算总mIoU。box不证明纸箱材质，floor/path/grass不证明空间可通行。中文为显示译名，原英文与ID始终保留。</p>"+"".join(panels)+"<p><a href='R1_result.json'>实际输入/输出/原始logits摘要</a> · <a href='asset_verification.json'>官方资产来源与SHA</a></p></html>"
    (OUT / "index.html").write_text(document, encoding="utf-8")


if __name__ == "__main__":
    main()
