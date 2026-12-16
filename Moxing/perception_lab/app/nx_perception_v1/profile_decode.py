"""固定原片解码开销对照；纯文件，不调用模型。"""

import json
from pathlib import Path
import statistics
import time

import cv2

from measure_file_10min import load_config, module_path, sha256


def measure(source, auto, selected_only):
    capture = cv2.VideoCapture(str(source))
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, int(auto))
    rows = []
    try:
        for index in range(180):
            started = time.perf_counter_ns()
            if selected_only and index % 5:
                ok = capture.grab()
                image = None
            elif selected_only:
                ok = capture.grab()
                if ok:
                    ok, image = capture.retrieve()
            else:
                ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"解码未达到180帧：{index}")
            rows.append({"frame": index, "ms": (time.perf_counter_ns() - started) / 1e6,
                         "retrieved": image is not None})
        return {"auto": auto, "selected_only": selected_only,
                "backend": capture.getBackendName(), "meta": capture.get(cv2.CAP_PROP_ORIENTATION_META),
                "orientation_auto_readback": capture.get(cv2.CAP_PROP_ORIENTATION_AUTO),
                "elapsed_ms": sum(row["ms"] for row in rows),
                "median_all_ms": statistics.median(row["ms"] for row in rows),
                "median_retrieved_ms": statistics.median(row["ms"] for row in rows if row["retrieved"]),
                "retrieved_count": sum(row["retrieved"] for row in rows)}
    finally:
        capture.release()


def main():
    _, config = load_config()
    source = module_path(config["source"])
    if sha256(source) != config["source_sha256"]:
        raise RuntimeError("原片摘要不符")
    print(json.dumps({"source_sha256": config["source_sha256"],
                      "runs": [measure(source, True, False), measure(source, True, True),
                               measure(source, False, False), measure(source, False, True)]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
