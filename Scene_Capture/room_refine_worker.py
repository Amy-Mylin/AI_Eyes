"""电脑端精修工作进程，从本机采集页领取任务并回传独立高斯模型。"""
import argparse
import io
import json
import os
import re
import socket
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE=Path(__file__).resolve().parent


def run(base,brush,steps):
    address=urllib.parse.urlparse(base)
    if address.hostname not in ("127.0.0.1","localhost"):raise ValueError("精修入口需要使用本机SSH隧道地址")
    lock=socket.socket()
    try:lock.bind(("127.0.0.1",int(address.port)+100))
    except OSError:
        print("同一采集入口的电脑精修进程已经运行",flush=True)
        return
    def request(path,data=None,content_type="application/json"):
        headers={"Content-Type":content_type}
        query=urllib.request.Request(base+path,data=data,headers=headers)
        with urllib.request.urlopen(query,timeout=180) as response:return response.read()
    def update(folder,state):
        request("/refine-state?run="+urllib.parse.quote(folder),json.dumps(state,ensure_ascii=False).encode())
    print("电脑精修已就绪 "+base,flush=True)
    while True:
        try:
            jobs=json.loads(request("/refine-jobs"))
            for job in jobs:
                folder=job["folder"];request_id=job["request_id"]
                if not re.fullmatch(r"[A-Za-z0-9_-]+",folder) or not request_id.isdigit():raise ValueError("任务编号不符合采集入口格式")
                capture=HERE/"captures"/folder
                output=capture/"refined"/request_id
                output.mkdir(parents=True,exist_ok=True)
                state_path=output/"refine-state.json"
                try:
                    update(folder,dict(request_id=request_id,phase="电脑正在读取原生彩深数据"))
                    job_steps=1000 if job.get('streaming') and not job.get('final') else steps
                    model=output/"fit"/f"export_{job_steps}.ply"
                    if not model.exists():
                        archive=request("/refine-input?run="+urllib.parse.quote(folder)+"&request="+request_id)
                        input_capture=capture/"snapshots"/request_id
                        input_capture.mkdir(parents=True,exist_ok=True)
                        with tarfile.open(fileobj=io.BytesIO(archive),mode="r:") as tar:
                            for member in tar:
                                name=member.name.replace(chr(92),"/")
                                allowed=name in ("calibration.json","detail-frames/frames.jsonl") or bool(re.fullmatch(r"detail-frames/[0-9]+-[0-9]+-(rgb|depth)\.png",name))
                                if not allowed or not member.isfile():raise ValueError("精修数据包包含非采集数据")
                                path=input_capture/name
                                path.parent.mkdir(parents=True,exist_ok=True)
                                path.write_bytes(tar.extractfile(member).read())
                        update(folder,dict(request_id=request_id,phase="核验全部分段的跨段联系"))
                        from align_capture import aligned_input
                        import subprocess,sys
                        alignment=output/"alignment"
                        alignment.mkdir(parents=True,exist_ok=True)
                        command=[sys.executable,'-B',str(HERE/'pc_align_worker.py'),str(input_capture),str(alignment),
                            '--cache-dir',str(capture/'alignment-pair-cache')]
                        if os.name=='nt':command.append('--performance-cores')
                        with (alignment/'process.log').open('wb') as log:
                            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800,
                                **({'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}))
                        atlas=json.loads((alignment/'atlas.json').read_text(encoding='utf8'))
                        training_input=aligned_input(input_capture,output/"aligned-input",atlas)
                        # 先发布可核验的跨段几何，精修训练继续后台执行。
                        publication=json.loads(json.dumps(atlas))
                        for group in publication['groups']:
                            filename=group.get('file')
                            if filename and (group['id']==1 or len(group['epochs'])>1):
                                path='/alignment-upload?run='+urllib.parse.quote(folder)+'&kind=model&file='+urllib.parse.quote(filename)
                                request(path,(alignment/filename).read_bytes(),'application/octet-stream')
                            else:group['file']=None
                        request('/alignment-upload?run='+urllib.parse.quote(folder)+'&kind=manifest',json.dumps(publication).encode())
                        # 独立子进程执行，可持续把阶段信息回传到采集页。
                        import subprocess,sys
                        with (output/"process.log").open("wb") as log:
                            process=subprocess.Popen([sys.executable,"-B",str(HERE/"refine_capture.py"),str(training_input),str(output),"--brush",str(brush),"--steps",str(job_steps),"--minimum-views","2"],
                                stdout=log,stderr=log,**({"creationflags":subprocess.CREATE_NO_WINDOW} if os.name=="nt" else {}))
                        last_state=None
                        while process.poll() is None:
                            if state_path.exists():
                                state=json.loads(state_path.read_text(encoding="utf8"))
                                if state!=last_state:
                                    update(folder,dict(state,request_id=request_id));last_state=state
                            time.sleep(1)
                        if process.returncode:raise RuntimeError("电脑精修执行失败，详见 "+str(output/"process.log"))
                    state=json.loads(state_path.read_text(encoding="utf8"));state['training_steps']=job_steps
                    update(folder,dict(state,request_id=request_id,phase="正在回传精修模型"))
                    request("/refine-model?run="+urllib.parse.quote(folder)+"&request="+request_id,model.read_bytes(),"application/octet-stream")
                    update(folder,dict(state,request_id=request_id,phase="完成"))
                    print("精修完成 "+folder,flush=True)
                except (urllib.error.URLError,TimeoutError):
                    raise
                except Exception as error:
                    update(folder,dict(request_id=request_id,phase="失败",error=str(error)))
                    print("精修失败 "+folder+" "+str(error),flush=True)
        except (urllib.error.URLError,TimeoutError,ConnectionError):
            pass
        time.sleep(2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",required=True)
    parser.add_argument("--brush",type=Path,default=HERE/"vendor/brush/brush_app.exe")
    parser.add_argument("--steps",type=int,default=4000)
    args=parser.parse_args()
    run(args.base.rstrip("/"),args.brush,args.steps)
