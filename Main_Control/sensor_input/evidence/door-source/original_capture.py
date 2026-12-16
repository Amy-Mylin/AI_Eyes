"""D435i 仅开 Z16 深度流，与 SC0874 同机并采。按盒端到帧时间近邻配对。"""
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from imx708_focus import CONFIG, motor_write, set_focus

root = Path(__file__).resolve().parent
out = root / "rgb-depth-check" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
settings = json.loads((CONFIG / "focus-capture.json").read_text())
scale = json.loads(next((root/"peizi/d435i").glob("door-depth-*/scale.json")).read_text())["meters_per_unit"]
device = "/dev/video1"
assert "RealSense" in Path("/sys/class/video4linux/video1/name").read_text()
formats = subprocess.check_output(["v4l2-ctl","-d",device,"--list-formats"],text=True)
assert "Z16" in formats

def color():
    pipe = ('nvarguscamerasrc sensor-id=0 sensor-mode=1 gainrange="1 6" exposuretimerange="500000 20000000" ! '
            'video/x-raw(memory:NVMM),width=2304,height=1296,format=NV12,framerate=20/1 ! '
            'nvvidconv ! video/x-raw,width=960,height=540,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! '
            'appsink max-buffers=1 drop=true sync=false')
    return cv2.VideoCapture(pipe,cv2.CAP_GSTREAMER)

def depth_frames():
    cmd = ["v4l2-ctl","-d",device,"--set-fmt-video=width=640,height=480,pixelformat=Z16 ",
           "--set-parm=15","--stream-mmap=4","--stream-count=180","--stream-to=-"]
    frames = []
    with (out/"depth.log").open("wb") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log)
        try:
            while True:
                data = proc.stdout.read(640*480*2)
                if not data: break
                if len(data) != 640*480*2: raise IOError("深度帧不完整")
                frames.append((time.monotonic(),np.frombuffer(data,"<u2").reshape(480,640)))
            if proc.wait(timeout=3): raise IOError("深度流退出异常")
        finally:
            if proc.poll() is None: proc.kill()
            proc.wait()
    return frames

cap = color()
assert cap.isOpened()
colors = []
try:
    for _ in range(12): assert cap.read()[0]
    motor_write(2,0)
    set_focus(settings["focus_position"])
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(depth_frames)
        until = time.monotonic()+22
        while not future.done() and time.monotonic()<until:
            ok, pic = cap.read()
            assert ok
            colors.append((time.monotonic(),cv2.imencode(".jpg",pic)[1]))
        depths = future.result(timeout=3)
finally:
    cap.release()

times = np.array([t for t,_ in colors])
rows = []
writer = cv2.VideoWriter(str(out/"paired.avi"),cv2.VideoWriter_fourcc(*"MJPG"),15,(1280,480))
assert writer.isOpened()
for i,(t,depth) in enumerate(depths):
    if not times[0]<=t<=times[-1]: continue
    j = int(np.argmin(np.abs(times-t)))
    rgb = cv2.imdecode(colors[j][1],cv2.IMREAD_COLOR)
    valid = (depth>0) & (depth<65535)
    roi = depth[220:261,300:341]
    patch = roi[(roi>0) & (roi<65535)]
    center_m = float(np.median(patch)*scale) if patch.size else None
    rows.append(dict(index=i,t=t,arrival_gap_ms=1000*abs(t-times[j]),valid_fraction=float(valid.mean()),center_m=center_m))
    vis = cv2.applyColorMap(np.uint8(np.clip(depth.astype(float)*scale/4,0,1)*255),cv2.COLORMAP_TURBO)
    vis[~valid]=0
    cv2.rectangle(vis,(300,220),(340,260),(255,255,255),1)
    rgbview = cv2.copyMakeBorder(cv2.resize(rgb,(640,360)),60,60,0,0,cv2.BORDER_CONSTANT)
    pair = np.hstack([rgbview,vis])
    cv2.putText(pair,"SC0874 RGB",(10,35),0,.8,(255,255,255),2)
    cv2.putText(pair,"D435i Z16 | black = invalid",(650,35),0,.65,(255,255,255),2)
    writer.write(pair)
    if i%15==0 and i>=15:
        cv2.imwrite(str(out/f"pair-{i:03d}.jpg"),pair)
        cv2.imwrite(str(out/f"depth-{i:03d}.png"),depth)
writer.release()
assert rows
summary = dict(rgb_frames=len(colors),depth_frames=len(depths),paired=len(rows),
    overlap_seconds=rows[-1]["t"]-rows[0]["t"],valid_frames=sum(r["valid_fraction"]>0 for r in rows),
    median_valid_percent=100*np.median([r["valid_fraction"] for r in rows]),
    median_arrival_gap_ms=np.median([r["arrival_gap_ms"] for r in rows]),
    p95_arrival_gap_ms=np.percentile([r["arrival_gap_ms"] for r in rows],95),
    scale_m=scale,folder=str(out))
(out/"result.json").write_text(json.dumps(dict(summary=summary,pairs=rows),indent=2))
print(json.dumps(summary),flush=True)
