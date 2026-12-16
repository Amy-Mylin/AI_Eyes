"""盒端单次 CUDA 卷积核核验；仅创建小张量，不读取相机或模型。"""

import json
import time

import torch


def main():
    started = time.perf_counter()
    result = {"torch": torch.__version__, "device": torch.cuda.get_device_name(0),
              "compute_capability": list(torch.cuda.get_device_capability(0))}
    try:
        source = torch.ones((1, 3, 64, 64), device="cuda")
        layer = torch.nn.Conv2d(3, 8, 3).to("cuda").eval()
        with torch.inference_mode():
            output = layer(source)
        torch.cuda.synchronize(0)
        result.update(status="passed", output_on_cuda=bool(output.is_cuda),
                      output_shape=list(output.shape), checksum=float(output.sum().item()),
                      elapsed_ms=(time.perf_counter() - started) * 1000)
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] != "passed" or not result["output_on_cuda"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
