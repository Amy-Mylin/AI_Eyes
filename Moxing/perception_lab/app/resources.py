"""100ms采样进程与设备总量，WDDM不支持的单进程显存不伪造。"""
import threading
import time
import json
from collections import deque
from pathlib import Path

import psutil
import pynvml


class ResourceMonitor:
    def __init__(self, output):
        self.process = psutil.Process()
        self.samples = deque(maxlen=600)
        self.output = Path(output)
        self.file = self.output.open("w",encoding="utf-8")
        self.peak_device = self.peak_process = 0
        self.stop = threading.Event()
        self.started = time.perf_counter()
        pynvml.nvmlInit()
        self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.thread = threading.Thread(target=self._sample,daemon=True)
        self.thread.start()

    def _sample(self):
        while not self.stop.is_set():
            mem = self.process.memory_info()
            row = {"elapsed_seconds":time.perf_counter()-self.started,
                   "rss_bytes":mem.rss,"windows_peak_working_set_bytes":mem.peak_wset,
                   "device_total_used_bytes":pynvml.nvmlDeviceGetMemoryInfo(self.gpu).used,
                   "gpu_temperature_c":pynvml.nvmlDeviceGetTemperature(self.gpu,pynvml.NVML_TEMPERATURE_GPU),
                   "gpu_power_w":pynvml.nvmlDeviceGetPowerUsage(self.gpu)/1000}
            self.samples.append(row)
            self.peak_device = max(self.peak_device,row["device_total_used_bytes"])
            self.peak_process = max(self.peak_process,row["windows_peak_working_set_bytes"])
            self.file.write(json.dumps(row)+"\n")
            self.stop.wait(.1)

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=2)
        self.file.close()
        pynvml.nvmlShutdown()
        return {"sampling_interval_ms":100,
                "process_gpu_bytes":"unavailable under WDDM; torch allocator reported separately",
                "device_total_includes_other_processes":True,
                "peak_device_used_bytes":self.peak_device,
                "peak_process_working_set_bytes":self.peak_process,
                "all_samples_jsonl":str(self.output),
                "samples":list(self.samples)}
