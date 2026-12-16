"""仅在本测试进程安装网络守卫；不修改整机网络或防火墙。"""
import json
import os
import socket
import sys
import time
import argparse

parser=argparse.ArgumentParser()
parser.add_argument("--backend",choices=["torch","ort"],default="ort")
args=parser.parse_args()

attempts = []


def guard(event,args):
    if event in {"socket.connect","socket.getaddrinfo","socket.sendto","subprocess.Popen","os.system"}:
        attempts.append({"event":event,"args":str(args)[:300]})
        raise PermissionError("本次离线验证进程禁止网络与子进程")


sys.addaudithook(guard)
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
started = time.perf_counter()
try:
    socket.create_connection(("example.com",443),timeout=1)
    raise RuntimeError("守卫挑战未阻断")
except PermissionError:
    challenge = True
challenge_events = list(attempts)
attempts.clear()

from runtime import ROOT, Segmentor, imread, imwrite

entries = json.loads((ROOT/"data/manifest.json").read_text())
model = Segmentor("yolo",960,"fp16",args.backend)
image = imread(ROOT/entries[0]["image"])
mask,timing,transform = model.infer(image)
imwrite(ROOT/"results/offline_mask.png",mask)
network_attempts=[r for r in attempts if r["event"].startswith("socket.")]
blocked_subprocesses=[r for r in attempts if r["event"] in {"subprocess.Popen","os.system"}]
result = {"backend":args.backend,"challenge_blocked":challenge,"challenge_events":challenge_events,
          "inference_network_attempts":network_attempts,"blocked_subprocess_attempts":blocked_subprocesses,
          "process_cold_start_to_result_seconds":time.perf_counter()-started,
          "timing":timing,"model":model.info,"mask_shape":list(mask.shape),
          "scope":"Python audit hooks deny socket DNS/connect/sendto and child processes; no system firewall change",
          "limitation":"native DLL direct networking is not an OS-isolated guarantee"}
(ROOT/"results/offline_validation.json").write_text(json.dumps(result,indent=2))
assert not network_attempts, network_attempts
print(json.dumps(result,indent=2))
