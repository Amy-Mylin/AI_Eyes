"""按顺序运行真实短片、时效故障注入和同PTS对照，保存确切命令。"""
import datetime
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
videos=json.loads((ROOT/"data/videos.json").read_text())
commands=[]


def run(script,arguments,log):
    command=[sys.executable,"-u","app/"+script,*arguments]
    record={"command":command,"started":datetime.datetime.now().astimezone().isoformat()}
    with (ROOT/"results/evidence"/log).open("w",encoding="utf-8") as f:
        result=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    record.update(returncode=result.returncode,log="results/evidence/"+log)
    commands.append(record)
    (ROOT/"results/video_commands.json").write_text(json.dumps(commands,indent=2))
    if result.returncode:
        raise RuntimeError(f"视频验证失败: {log}")


for model,backend,precision in [("yolo","ort","fp16"),("pidnet","torch","fp32")]:
    for index,video in enumerate(videos):
        output=f"results/realtime_{model}_{index}"
        args=[video["path"],"--model",model,"--backend",backend,"--precision",precision,
              "--mode","realtime","--out",output]
        if index==0:
            args.append("--record")
        run("video.py",args,f"realtime_{model}_{index}.log")
run("video.py",[videos[0]["path"],"--backend","ort","--mode","realtime","--loop",
                 "--seconds","8","--test-delay-ms","350","--record",
                 "--out","results/expiry_injection"],"expiry-injection.log")
for model,backend,precision in [("yolo","ort","fp16"),("pidnet","torch","fp32")]:
    run("video.py",[videos[0]["path"],"--model",model,"--backend",backend,"--precision",precision,
                     "--mode","sequential","--save-masks","--out",f"results/aligned_{model}"],
        f"aligned_{model}.log")
run("build_video_comparison.py",[videos[0]["path"],"results/aligned_yolo","results/aligned_pidnet",
                                  "results/aligned_comparison.mp4"],"aligned_comparison.log")
print(f"completed {len(commands)} ordered video checks",flush=True)
