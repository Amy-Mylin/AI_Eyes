"""同一E十类权重的一次NCNN转换/数值预检，不修改默认运行器。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/e10_ncnn_precheck_v1"
MODEL = ROOT / "models/e10_ncnn_precheck_v1"
SOURCE = ROOT / "models/head_warmup_development_v1/stage_E/last_epoch20.pt"
SOURCE_SHA = "202c739f050442052dee588ee700e433df4203f09e77cc7439c55672686d4cdc"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "execution.json").open("x", encoding="utf-8") as stream:
        json.dump({"purpose": "one_ncnn_runtime_candidate", "model_sha256": SOURCE_SHA,
                   "input": [1, 3, 960, 544], "FP32_only": True, "samples": ["C05", "C17"],
                   "numeric_gate": "allclose rtol1e-3 atol1e-4; mask changes <=0.1%; per-class/ROI added-ground <=max(1,floor(N*.001))",
                   "max_converter_wall_s": 120, "training_updates": 0}, stream)
    result = {"completed": False, "training_updates": 0, "default_changed": False}
    try:
        os.environ.setdefault("YOLO_OFFLINE", "true")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
        import cv2
        import numpy as np
        import torch
        from ultralytics.nn.tasks import SemanticSegmentationModel
        sys.path.insert(0, str(ROOT / ".toolchains/ncnn_pc_20261020"))
        import ncnn
        from e10_cpu_v1 import prepare, restore
        from semantic10_metrics_v1 import evaluate_arrays

        torch.set_num_threads(2)
        cv2.setNumThreads(2)
        assert sha(SOURCE) == SOURCE_SHA
        checkpoint = torch.load(SOURCE, map_location="cpu", weights_only=False)
        assert checkpoint["stage"] == "E" and checkpoint["epoch"] == 20 and checkpoint["trained_optimizer_steps"] == 520
        model = SemanticSegmentationModel(checkpoint["yaml"], ch=3, nc=10, verbose=False).float().eval()
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.model[-1].export = False
        assert len(model.state_dict()) == 364
        MODEL.mkdir(parents=True, exist_ok=False)
        traced_path = MODEL / "E_last20_raw.pt"
        torch.manual_seed(20261103)
        with torch.inference_mode():
            traced = torch.jit.trace(model, torch.zeros(1, 3, 960, 544), check_trace=False)
            traced.save(str(traced_path))
        converter = ROOT / ".toolchains/pnnx_20260526/pnnx/pnnx.exe"
        command = [str(converter), str(traced_path), "inputshape=[1,3,960,544]", "fp16=0",
                   "device=cpu", "optlevel=2"]
        with (OUT / "conversion_stdout.log").open("w", encoding="utf-8") as stdout, (OUT / "conversion_stderr.log").open("w", encoding="utf-8") as stderr:
            process = subprocess.run(command, cwd=MODEL, stdout=stdout, stderr=stderr, timeout=120)
        result["conversion"] = {"returncode": process.returncode, "command": command, "converter_sha256": sha(converter)}
        save(OUT / "result.json", result)
        if process.returncode:
            raise RuntimeError("PNNX转换未成功，见原始日志；不改第二种工具链重试")
        param, weights = MODEL / "E_last20_raw.ncnn.param", MODEL / "E_last20_raw.ncnn.bin"
        text = param.read_text(encoding="utf-8")
        if any(x in text for x in ["pnnx.", "aten::", "prim::"]):
            raise RuntimeError("NCNN图仍有未支持运算，不上板")
        net = ncnn.Net()
        net.opt.num_threads = 2
        net.opt.use_vulkan_compute = False
        net.opt.use_fp16_packed = False
        net.opt.use_fp16_storage = False
        net.opt.use_fp16_arithmetic = False
        net.opt.use_bf16_storage = False
        assert net.load_param(str(param)) == 0 and net.load_model(str(weights)) == 0
        input_names, output_names = list(net.input_names()), list(net.output_names())
        assert len(input_names) == len(output_names) == 1
        rows = []
        for sid in ["C05", "C17"]:
            parent = ROOT / "results/development_pilot_v1/frozen_inputs" / sid
            bgr = cv2.imdecode(np.fromfile(str(parent / "image.png"), np.uint8), cv2.IMREAD_COLOR)
            array, tx = prepare(bgr, (960, 544))
            start = time.perf_counter()
            with net.create_extractor() as extractor:
                assert extractor.input(input_names[0], ncnn.Mat(array[0])) == 0
                code, output = extractor.extract(output_names[0])
                assert code == 0
                raw = np.array(output).copy()[None]
            elapsed = (time.perf_counter() - start) * 1000
            reference = np.load(ROOT / "results/e10_cm5_probe_v1/offline_bundle/pc_reference" / (sid + ".npz"), allow_pickle=False)["logits"]
            assert raw.shape == reference.shape and raw.dtype == np.float32 and np.isfinite(raw).all()
            mask, expected = restore(raw, tx), restore(reference, tx)
            gt = cv2.imread(str(parent / "mask.png"), cv2.IMREAD_UNCHANGED)
            annotation = json.loads((parent / "annotation.json").read_text(encoding="utf-8"))
            before, after = evaluate_arrays(gt, expected, annotation), evaluate_arrays(gt, mask, annotation)
            risky = []
            for cls in range(1, 10):
                target = gt == cls
                added = int((target & (expected != 0) & (mask == 0)).sum())
                limit = max(1, int(target.sum() * .001))
                risky.append({"class_id": cls, "GT_pixels": int(target.sum()), "added_ground": added, "limit": limit, "passed": added <= limit})
            roi_rows = []
            for a, b in zip(before["roi"]["records"], after["roi"]["records"]):
                n = a["target_pixels"]
                limit = max(1, int(n * .001))
                decrease = a["exact_class_correct_pixels"] - b["exact_class_correct_pixels"]
                added_ground = b["as_ground_pixels"] - a["as_ground_pixels"]
                roi_rows.append({"id": a["id"], "GT_pixels": n, "recall_correct_decrease": decrease,
                                 "ground_increase": added_ground, "limit": limit,
                                 "passed": decrease <= limit and (0 in a["expected_class_ids"] or added_ground <= limit)})
            difference = int((mask != expected).sum())
            row = {"id": sid, "raw_allclose": bool(np.allclose(raw, reference, rtol=1e-3, atol=1e-4)),
                   "raw_max_abs": float(np.max(np.abs(raw-reference))), "mask_differences": difference,
                   "mask_change_fraction": difference / mask.size, "class_checks": risky, "ROI_checks": roi_rows,
                   "PC_single_forward_ms_not_board_benchmark": elapsed,
                   "input_tensor_sha256": hashlib.sha256(array.tobytes()).hexdigest(), "transform": tx}
            row["passed"] = row["raw_allclose"] and row["mask_change_fraction"] <= .001 and all(x["passed"] for x in risky + roi_rows)
            np.savez_compressed(OUT / (sid + "_ncnn_logits.npz"), logits=raw)
            ok, encoded = cv2.imencode(".png", mask)
            assert ok
            encoded.tofile(str(OUT / (sid + "_ncnn.png")))
            rows.append(row)
        result.update(completed=True, ncnn_version=ncnn.__version__, samples=rows,
                      numeric_pass=all(x["passed"] for x in rows), input_names=input_names, output_names=output_names,
                      model_files=[{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha(p)} for p in [param, weights]],
                      source_checkpoint_sha256=SOURCE_SHA, inference_precision="FP32; fp16/bf16/Vulkan disabled",
                      board_executed=False, quality_accepted=False)
        save(OUT / "result.json", result)
        print(json.dumps({"completed": True, "numeric_pass": result["numeric_pass"], "samples": [{k:r[k] for k in ["id","raw_allclose","mask_differences"]} for r in rows]}, ensure_ascii=False))
    except Exception as exc:
        result["error"] = repr(exc)
        save(OUT / "result.json", result)
        raise


if __name__ == "__main__":
    main()
