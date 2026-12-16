"""主控只汇集送审的源码，核验所有文件的字节指纹。无网络或硬件调用。"""
from pathlib import Path, PurePosixPath
from hashlib import sha256
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import json
import io

here = Path(__file__).resolve().parent
evidence = Path('Big_idea/验证记录')
lab = Path('A_Eyes_Online/联网链路测试/整机联调')
review = evidence / '整机联调/B②/原地实听准备/单次实听控制页'
assets = PurePosixPath('原地实听准备/单次实听控制页')
fixed = [
    ('b1', evidence/'受控走廊摆障/原地彩深_B①/stationary_rgbd.zip',
     '440dc792dce13afa4f80edb0afd956a45e27a330fce910d507e71b5b77367316'),
    ('b2', lab/'原地实听准备/原地实听候选_v9.zip',
     '7f0de04e1acefba7e54445e4fe3b2c8b2ee76cc546cf73fce552ab6cf41871a8')
]
files = {}

def digest(data):
    return sha256(data).hexdigest()

def add(name, data, pin=None):
    if name in files or name.is_absolute() or '..' in name.parts or '\\' in str(name):
        raise RuntimeError('路径或文件名不符')
    if pin is not None and digest(data) != pin.lower():
        raise RuntimeError(f'与复核指纹不符 {name}')
    if name.suffix == '.py':
        compile(data, str(name), 'exec')
    files[name] = data

for prefix, path, pin in fixed:
    content = path.read_bytes()
    if digest(content) != pin:
        raise RuntimeError('固定包指纹不符')
    with ZipFile(io.BytesIO(content)) as z:
        for item in z.infolist():
            if not item.is_dir():
                add(PurePosixPath(prefix, item.filename), z.read(item))

panel = PurePosixPath('原地现场显示/server.py')
add(panel, (lab/panel).read_bytes(), 'c34f54048cd192d720564b97760afcfd48851c8c8be5901567495460c41e9787')
pins = json.loads((review/'C①定点修正_九文件指纹.json').read_bytes())
allowed = {'app.js','bridge.py','index.html','once_worker.py','server.py','style.css','verify.py','verify_bridge.py','verify_click.cjs'}
if set(item['name'] for item in pins) != allowed:
    raise RuntimeError('控制页清单有变，先复核送审范围')
for item in pins:
    name = assets/item['name']
    add(name, (lab/name).read_bytes(), item['sha256'])

hashes = {str(k):digest(v) for k, v in sorted(files.items())}
payload = io.BytesIO()
with ZipFile(payload, 'w') as out:
    for name in sorted(files):
        entry = ZipInfo(str(name), (2026,12,16,0,0,0))
        entry.external_attr = 0o100600 << 16
        entry.create_system = 3
        out.writestr(entry, files[name], compress_type=ZIP_DEFLATED)
with ZipFile(payload) as z:
    if z.testzip() or {n:digest(z.read(n)) for n in z.namelist()} != hashes:
        raise RuntimeError('合包二次检查失败')
receipt = dict(local_review_only=True, deployed=False, hardware=False, actual_hearing=False,
               files=hashes, archive_sha256=digest(payload.getvalue()))
stem = '原地实听_本机送审_' + receipt['archive_sha256'][:12]
for suffix,data in [('.zip',payload.getvalue()),('.json',(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n').encode())]:
    path = here/(stem+suffix)
    if path.is_file() and path.read_bytes()==data:
        continue
    with path.open('xb') as handle:
        handle.write(data)
print(stem,len(hashes),receipt['archive_sha256'])
