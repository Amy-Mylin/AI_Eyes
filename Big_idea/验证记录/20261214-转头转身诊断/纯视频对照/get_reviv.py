"""仅下载作者公开的 256 分支推断必需文件。校验 LFS 的 SHA-256。不上传本地内容。"""
from inputs import CACHE
import hashlib,urllib.request as u,concurrent.futures as cf,time,os,json
dest=CACHE/'models'
dest.mkdir(exist_ok=True)
def listing(repo,sub):
    url=f'https://huggingface.co/api/models/{repo}/tree/main'+sub
    return json.loads(u.urlopen(url,timeout=50).read())
def fetch(job):
    repo,f=job; key=f['path']; size=f['size']; dst=dest/key
    dst.parent.mkdir(exist_ok=True,parents=True)
    url=f'https://huggingface.co/{repo}/resolve/main/'+key+'?download=true'
    partial=dst.with_suffix(dst.suffix+'.part')
    if dst.exists():
        assert dst.stat().st_size==size
        return
    for r in range(4):
        n=partial.stat().st_size if partial.exists() else 0
        if n==size:break
        try:
            req=u.Request(url,headers={'Range':f'bytes={n}-'} if n else {})
            with u.urlopen(req,timeout=65) as src:
                if src.status==206:assert src.headers['Content-Range'].startswith('bytes '+str(n)+'-')
                else:n=0
                with partial.open('ab' if n else 'wb') as out:
                    while True:
                        block=src.read(1024*1024)
                        if not block:break
                        out.write(block)
        except Exception as err:
            print(key,n,str(err)[:95],flush=True);time.sleep(1+r)
    assert partial.stat().st_size==size,(key,partial.stat().st_size,size)
    with partial.open('rb') as h: sha=hashlib.file_digest(h,'sha256').hexdigest()
    if 'lfs' in f:assert sha==f['lfs']['oid']
    partial.replace(dst)
    print(key,size,sha,flush=True)
if __name__=='__main__':
    repo='SeanLyu/reviv'; tok='nvidia/Cosmos-0.1-Tokenizer-DV4x8x8'
    tasks=[(repo,f) for f in listing(repo,'/reviv_500b') if f['path'].split('/')[-1] in ('reviv_main.pth','reviv_tok_body.pth','reviv_tok_cam.pth')]
    tasks+=[(tok,f) for f in listing(tok,'') if f['path']=='encoder.jit']
    tasks+=[(repo,f) for f in listing(repo,'/reviv_500b/norm_stats') if f['path'].endswith('.npy')]
    with cf.ThreadPoolExecutor(6) as pool:list(pool.map(fetch,tasks))

