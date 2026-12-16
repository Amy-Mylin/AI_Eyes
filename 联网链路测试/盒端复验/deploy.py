"""把明确列出的运行文件装入联网目录，校验前后指纹，不搬动旧入口和离线版。"""
from pathlib import Path
import base64, hashlib, json, shlex, subprocess, sys

SRC = Path(__file__).resolve().parents[2]/'Main_Control/a_eyes_online'
SHARED_FILES = {
    'floor_obstacle.py': SRC.parent/'experience_stage1/floor_obstacle.py',
    'camera_source.py': SRC.parent/'experience_stage1/camera_source.py',
    'front_surface.py': SRC.parent/'spatial_check/contract_candidate/front_surface.py',
}
FILES = ('config.py','media.py','conversation.py','local_speech.py','input_audio.py','intent.py','volume.py','voice_prompts.py',
         'cloud_voice.py','guidance_priority.py','target_path.py','mic_check.py','server.py','index.html','style.css','app.js',
         'box_window.py','start.sh','小鹿联网对话.desktop','rgbd.py','pc-audio.js','audio-worklet.js',*SHARED_FILES)
SSH = ['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=5','ai-eyes']
INSTALL = r"""
import base64, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
from importlib import metadata
root=Path('/home/mylin/Desktop/A_Eyes_Online')
work=Path('/home/mylin/Desktop/Eyes/online_realtime')
fixed=Path('/home/mylin/Downloads/peizhi/online_realtime')
assert root.is_dir() and not root.is_symlink()
assert all(p.is_dir() and not p.is_symlink() and p.stat().st_uid==os.getuid() for p in (root,work,fixed))
os.umask(0o077)
bundle=json.load(sys.stdin)
mf=work/'artifacts'/'installed.json'
before=json.loads(mf.read_text()) if mf.exists() else {}
def sha(data):
    return hashlib.sha256(data).hexdigest()
def save(p,b,mode):
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(b); tmp=Path(f.name)
    try:
        tmp.chmod(mode); os.replace(tmp,p)
    finally:
        tmp.unlink(missing_ok=True)
for n,meta in bundle.items():
    assert Path(n).name==n, n
    b=base64.b64decode(meta['content'],validate=True)
    assert sha(b)==meta['sha256']
    p=root/n
    if p.exists() or p.is_symlink():
        assert p.is_file() and not p.is_symlink() and sha(p.read_bytes()) in (before.get(n),sha(b)), 'existing unrelated file: '+n
changed=any(not (root/n).is_file() or sha((root/n).read_bytes())!=meta['sha256'] for n,meta in bundle.items())
if changed and subprocess.run(['systemctl','--user','is-active','--quiet','a-eyes-online-realtime.service']).returncode==0:
    raise SystemExit('正在运行的联网版不原地覆盖。结束会话并停止该联网服务后再更新。')
for n,meta in bundle.items():
    p=root/n; b=base64.b64decode(meta['content'])
    if not p.exists() or p.read_bytes()!=b:
        save(p,b,0o700 if n.endswith(('.desktop','.sh')) else 0o600)
    assert sha(p.read_bytes())==meta['sha256']
save(mf,json.dumps({n:d['sha256'] for n,d in bundle.items()},ensure_ascii=False,indent=2).encode(),0o600)
unit=fixed/'a-eyes-online-realtime.service'
service='''[Unit]
Description=AI Eyes online conversation - idle until started by the user
After=pipewire.service

[Service]
Type=simple
WorkingDirectory=/home/mylin/Desktop/A_Eyes_Online
ExecStart=/usr/bin/python3 -B /home/mylin/Desktop/A_Eyes_Online/server.py
Environment=PYTHONNOUSERSITE=1
UMask=0077
Restart=no
'''
if unit.exists():
    assert not unit.is_symlink() and unit.read_text()==service
else:
    save(unit,service.encode(),0o600)
link=Path.home()/'.config/systemd/user'/unit.name
link.parent.mkdir(parents=True,exist_ok=True)
if link.exists() or link.is_symlink():
    assert link.is_symlink() and link.resolve()==unit
else:
    link.symlink_to(unit)
versions=sorted(d.metadata['Name']+'=='+d.version for d in metadata.distributions(path=[str(work/'deps')]))
save(fixed/'requirements.lock',('\n'.join(versions)+'\n').encode(),0o600)
print('Installed and hash-checked',len(bundle),'online files.')
"""


def main():
    bundle = {}
    for name in FILES:
        data = SHARED_FILES.get(name, SRC/name).read_bytes().replace(b'\r\n', b'\n')
        bundle[name] = dict(content=base64.b64encode(data).decode(), sha256=hashlib.sha256(data).hexdigest())
    proc = subprocess.run(SSH+['python3 -c '+shlex.quote(INSTALL)], input=json.dumps(bundle).encode(), check=False)
    if proc.returncode:
        return proc.returncode
    return subprocess.run(SSH+['systemctl --user daemon-reload && /home/mylin/Desktop/A_Eyes_Online/start.sh --server']).returncode

if __name__ == '__main__':
    raise SystemExit(main())
