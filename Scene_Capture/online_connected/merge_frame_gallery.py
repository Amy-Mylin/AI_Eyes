"""给已存原片增加断点内的全密度观测，不改已有照片、深度或机位身份。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def copy(src,dst):
    if dst.exists():
        if src.stat().st_size!=dst.stat().st_size or hashlib.sha256(src.read_bytes()).digest()!=hashlib.sha256(dst.read_bytes()).digest():
            raise ValueError('同一原帧的文件内容不同 '+src.name)
        return
    try:os.link(src,dst)
    except OSError:shutil.copy2(src,dst)


def merge(first,extra,out):
    out.mkdir(exist_ok=True,parents=True)
    for d in ('images','depth'):(out/d).mkdir(exist_ok=True)
    metas=[json.loads((p/'views.json').read_text(encoding='utf8')) for p in (first,extra)]
    a,b=metas
    for key in ('capture','map_version','native','registered','raw_rgb_count'):
        if a[key]!=b[key]:raise ValueError('两组原片的标定或身份不符')
    rows={}
    for folder,meta in zip((first,extra),metas):
        for row in meta['rows']:
            n=row['frame']
            if n in rows and row!=rows[n]:raise ValueError('原图帧号重复而元信息不符')
            rows[n]=row
            for sub,key in [('images','image'),('depth','depth')]:copy(folder/sub/row[key],out/sub/row[key])
    copy(first/'seed.ply',out/'seed.ply')
    (out/'views.json').write_text(json.dumps(dict(a,rows=sorted(rows.values(),key=lambda r:r['stamp_s']),full_rate_ranges=b['ranges']),ensure_ascii=False),encoding='utf8')
    print(len(a['rows']),len(b['rows']),len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('base','extra','out'):p.add_argument(k,type=Path)
    s=p.parse_args();merge(s.base,s.extra,s.out)
