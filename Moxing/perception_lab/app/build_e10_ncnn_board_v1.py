"""复用CM5有界探针，仅替换NCNN推理worker；不运行或安装板端服务。"""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/e10_ncnn_precheck_v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


WORKER = '''def worker(config_path, out):
    import_started = time.perf_counter()
    base = config_path.resolve().parent
    sys.path.insert(0, str(base / "runtime"))
    import cv2
    import numpy as np
    import ncnn
    from e10_cpu_v1 import checked, prepare, restore, check_saved_mask, schema_check
    config = read(config_path)
    assert config["source_checkpoint_sha256"] == "202c739f050442052dee588ee700e433df4203f09e77cc7439c55672686d4cdc"
    assert config["threads"] == 4 and config["precision"] == "fp32"
    assert ncnn.__version__ == "1.0.20261020"
    schema_check(read(checked(base, config["schema"])))
    cv2.setNumThreads(4)
    net = ncnn.Net()
    net.opt.num_threads = 4
    net.opt.use_vulkan_compute = False
    net.opt.use_fp16_packed = False
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False
    net.opt.use_bf16_storage = False
    import_ms = (time.perf_counter() - import_started) * 1000
    load_started = time.perf_counter()
    assert net.load_param(str(checked(base, config["param"]))) == 0
    assert net.load_model(str(checked(base, config["weights"]))) == 0
    load_ms = (time.perf_counter() - load_started) * 1000
    assert list(net.input_names()) == config["input_names"]
    assert list(net.output_names()) == config["output_names"]
    results = []
    for repeat in range(3):
        for item in config["samples"]:
            started = time.perf_counter()
            image = cv2.imdecode(np.fromfile(str(checked(base,item["image"])),np.uint8),cv2.IMREAD_COLOR)
            array, tx = prepare(image,(960,544))
            assert hashlib.sha256(array.tobytes()).hexdigest() == item["input_tensor_sha256"] and tx == item["transform"]
            prepared = time.perf_counter()
            with net.create_extractor() as extractor:
                assert extractor.input(config["input_names"][0],ncnn.Mat(array[0])) == 0
                code, output = extractor.extract(config["output_names"][0])
                assert code == 0
                raw = np.array(output).copy()[None]
            forwarded = time.perf_counter()
            assert raw.shape == (1,10,120,68) and raw.dtype == np.float32 and np.isfinite(raw).all()
            mask = restore(raw,tx)
            ended = time.perf_counter()
            with np.load(base/"pc_reference"/(item["id"]+".npz"),allow_pickle=False) as z:
                reference=z["logits"]
            expected=cv2.imread(str(base/"pc_reference"/(item["id"]+".png")),cv2.IMREAD_UNCHANGED)
            close=bool(np.allclose(raw,reference,rtol=1e-3,atol=1e-4))
            differences=int((mask!=expected).sum())
            name=item["id"]+f"_r{repeat}"
            ok,encoded=cv2.imencode(".png",mask)
            assert ok
            encoded.tofile(str(out/(name+".png")))
            check_saved_mask(out/(name+".png"),mask,item["wh"])
            if repeat==0:
                np.savez_compressed(out/(name+"_logits.npz"),logits=raw)
            row={"id":item["id"],"repeat":repeat,"actual_inference_pid":os.getpid(),
                 "preprocess_ms":(prepared-started)*1000,"forward_ms":(forwarded-prepared)*1000,
                 "restore_ms":(ended-forwarded)*1000,"pipeline_ms_not_saving":(ended-started)*1000,
                 "raw_allclose":close,"max_abs_logits":float(np.max(np.abs(raw-reference))),
                 "pixel_differences":differences,"PNG_roundtrip":True,"process_memory":system_sample(os.getpid())["process"]}
            results.append(row)
            save(out/"progress.json",row)
            if not close or differences/mask.size > .001:
                raise RuntimeError("NCNN raw/类别变化超预设数值门槛，不追加性能运行")
    save(out/"worker_result.json",{"completed":True,"forwards":len(results),"samples":results,
         "import_ms":import_ms,"session_load_ms":load_ms,"actual_inference_pid":os.getpid(),
         "process_memory":system_sample(os.getpid())["process"],"NCNN":ncnn.__version__,
         "NumPy":np.__version__,"OpenCV":cv2.__version__,"torch_imported":"torch" in sys.modules,
         "threads":{"ncnn":4,"OpenCV":4},"precision":"FP32; Vulkan/fp16/bf16 disabled",
         "scope":"same E/input/restoration; two images six forwards; non-isolated CPU file probe"})


'''


def main():
    result = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    assert result["numeric_pass"]
    bundle = OUT / "board_bundle"
    bundle.mkdir(exist_ok=False)
    old = ROOT / "results/e10_cm5_probe_v1/offline_bundle"
    for name in ["images", "pc_reference"]:
        shutil.copytree(old / name, bundle / name)
    for name in ["schema.json", "e10_cpu_v1.py"]:
        shutil.copyfile(old / name, bundle / name)
    for name in ["E_last20_raw.ncnn.param", "E_last20_raw.ncnn.bin"]:
        shutil.copyfile(ROOT / "models/e10_ncnn_precheck_v1" / name, bundle / name)
    wheel = ROOT / ".cache/ncnn_precheck_v1/ncnn-1.0.20261020-cp313-cp313-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl"
    shutil.copyfile(wheel, bundle / wheel.name)
    old_config = json.loads((old / "config.json").read_text(encoding="utf-8"))
    config = {"source_checkpoint_sha256": result["source_checkpoint_sha256"], "threads": 4, "precision": "fp32",
              "param": {"path": "E_last20_raw.ncnn.param", "sha256": sha(bundle / "E_last20_raw.ncnn.param")},
              "weights": {"path": "E_last20_raw.ncnn.bin", "sha256": sha(bundle / "E_last20_raw.ncnn.bin")},
              "schema": old_config["schema"], "samples": old_config["samples"],
              "input_names": result["input_names"], "output_names": result["output_names"],
              "quality_accepted": False, "default_changed": False}
    (bundle / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    guard = (old / "board_probe.py").read_text(encoding="utf-8")
    start, end = guard.index("def worker("), guard.index("def main():")
    guard = guard[:start] + WORKER + guard[end:]
    guard = guard.replace('OMP_NUM_THREADS="2"', 'OMP_NUM_THREADS="4"')
    compile(guard, "board_probe.py", "exec")
    (bundle / "board_probe.py").write_text(guard, encoding="utf-8")
    records = [{"path": p.relative_to(bundle).as_posix(), "sha256": sha(p), "bytes": p.stat().st_size}
               for p in sorted(bundle.rglob("*")) if p.is_file()]
    (bundle / "bundle_manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    archive = OUT / "E_ncnn_board_bundle.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(bundle.rglob("*")):
            if p.is_file(): z.write(p, p.relative_to(bundle).as_posix())
    info = {"path": str(archive.relative_to(ROOT)), "bytes": archive.stat().st_size, "sha256": sha(archive),
            "ncnn_wheel": {"filename": wheel.name, "sha256": sha(wheel)}, "max_board_forwards": 6,
            "wall_cap_s": 60, "existing_environment_modified": False, "board_executed": False}
    (OUT / "board_bundle.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
