"""统一图片质量与单模型性能测量，结果、数值和原始类别图一起保存。"""
import argparse
import json
import time
from pathlib import Path

import psutil
import torch

from metrics import quality, read_truth, summarize_latency, summarize_quality
from runtime import ROOT, Segmentor, imread, imwrite, overlay
from resources import ResourceMonitor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["yolo","pidnet"], default="yolo")
    parser.add_argument("--size", type=int, choices=[960,1280], default=960)
    parser.add_argument("--precision", choices=["fp32","fp16"], default="fp16")
    parser.add_argument("--backend", choices=["torch","ort"], default="torch")
    parser.add_argument("--split", choices=["dev","holdout"], default="dev")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out",help="新结果目录，省略时用配置名称；不覆盖已有证据")
    args = parser.parse_args()
    tag = f"{args.model}_{args.size}_{args.precision}_{args.backend}_{args.split}"
    out = ROOT / args.out if args.out else ROOT / "results" / tag
    out.mkdir(parents=True, exist_ok=False)
    entries = [r for r in json.loads((ROOT / "data/manifest.json").read_text())
               if r["split"] == args.split]
    if args.limit:
        # 在各场次均匀取样，避免小测试只看第一个场次。
        entries = entries[::max(1,len(entries)//args.limit)][:args.limit]
    process_start = time.perf_counter()
    monitor = ResourceMonitor(out/"resource_samples.jsonl")
    model = Segmentor(args.model, args.size, args.precision, args.backend)
    first = imread(ROOT / entries[0]["image"])
    _, cold, _ = model.infer(first)
    for _ in range(12):
        model.infer(first)
    torch.cuda.reset_peak_memory_stats()
    # 计时输入预先解码，读盘单列；每次只有一个模型占用推理显卡。
    timing_entries = entries[::max(1,len(entries)//12)][:12]
    images = [(e, imread(ROOT / e["image"])) for e in timing_entries]
    timing_rows = []
    process = psutil.Process()
    ram_peak = process.memory_info().rss
    with (out / "timings.jsonl").open("w",encoding="utf-8") as f:
        for repeat in range(args.repeats):
            for entry, image in images:
                _, timing, transform = model.infer(image)
                ram_peak = max(ram_peak,process.memory_info().rss)
                row = {"id": entry["id"], "repeat": repeat,
                       "transform": transform, **timing, "rss_bytes": process.memory_info().rss}
                timing_rows.append(row)
                f.write(json.dumps(row) + "\n")
    quality_rows, per_image = [], []
    with (out / "quality.jsonl").open("w", encoding="utf-8") as f:
        for i, entry in enumerate(entries):
            read_start = time.perf_counter()
            image = imread(ROOT / entry["image"])
            read_ms = (time.perf_counter()-read_start)*1000
            prediction, timing, transform = model.infer(image)
            imwrite(out / "masks" / (entry["id"] + ".png"), prediction)
            metrics = quality(prediction, read_truth(ROOT / entry["mask"]), details=True)
            quality_rows.append(metrics)
            row = {**entry, **metrics, **timing, "decode_ms": read_ms, "transform": transform}
            f.write(json.dumps(row) + "\n")
            f.flush()
            per_image.append({"id":entry["id"], "session":entry["session"],
                              **summarize_quality([metrics])})
            if i % 20 == 0:
                imwrite(out / "examples" / (entry["id"] + ".jpg"), overlay(image,prediction))
            ram_peak = max(ram_peak,process.memory_info().rss)
            if (i+1)%10 == 0:
                print(tag, i+1, "/", len(entries), flush=True)
    summary = {"config": vars(args), "model": model.info, "load_ms": model.load_ms,
               "cold_first_inference": cold, "latency": summarize_latency(timing_rows),
               "repeat_pipeline_p95_ms": [summarize_latency([r for r in timing_rows if r["repeat"]==j])["pipeline_ms"]["p95"]
                                           for j in range(args.repeats)],
               "quality": summarize_quality(quality_rows), "images":per_image,
               "peak_rss_bytes":ram_peak,
               "peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),
               "peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved(),
               "elapsed_seconds":time.perf_counter()-process_start}
    summary["sessions"] = {session:summarize_quality([r for r,e in zip(quality_rows,entries) if e["session"]==session])
                           for session in sorted({e["session"] for e in entries})}
    resources = monitor.finish()
    summary["resource_sampling"] = {k:v for k,v in resources.items() if k != "samples"}
    (out / "resources.json").write_text(json.dumps(resources,indent=2))
    (out / "summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({"tag":tag,"latency":summary["latency"]["pipeline_ms"],
                      "quality":summary["quality"]["miou"]}),flush=True)


if __name__ == "__main__":
    main()
