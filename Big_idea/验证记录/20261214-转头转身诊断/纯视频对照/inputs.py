"""仅从旧录制拣出左右红外图、相机时间戳、双目内外参，与评分资料隔离。"""
from pathlib import Path
import os, json, csv, tarfile, io, hashlib, sys, tempfile
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
DATA=ROOT/'联网链路测试/数据'
DEC=DATA/'20261201_交叉归档核对'
NOV=DATA/'20261128_153636_1a60b7f6_B3复验'
A='20261214_A_236d5d7f'
SOURCES={'B3':NOV/'V_4ddc13df/raw','D':DEC/'D_20261201_162948_e45f6ae4.tar.gz',
         'V':DEC/'V_20261201_163903_45b394eb.tar.gz','A':ROOT/'盒端文件备份/阶段二现场/development/20261214'/f'{A}.tar'}
SIDES={'B3':DATA/'20261128_111411_029fbccc_侧拍/B3_.mp4','D':DEC/'first.mp4','V':DEC/'second.mp4',
       'A':DATA/'20261214_到场'/A/'side_A_236d5d7f.mp4'}
CACHE=Path(tempfile.gettempdir())/'ai_eyes_vision_20261214'
OUT=HERE/'结果'
OUT.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)

def readcsv(raw):
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))

def prepare(name):
    src=SOURCES[name]
    tar=tarfile.open(src,'r:gz' if src.suffix=='.gz' else 'r:') if src.is_file() else None
    base={'D':'20261201_162948_e45f6ae4/V_ebf34a1b/raw/','V':'20261201_163903_45b394eb/D_0ec437da/raw/','A':'raw/'}.get(name,'')
    def get(fn):
        return tar.extractfile(base+fn).read() if tar else (src/fn).read_bytes()
    if tar and name!='A':
        # 压缩包只顺序解一次，防止按文件名反复解压整趟。
        meta={}
        for m in tar:
            if not m.name.startswith(base):continue
            f=m.name[len(base):]
            if f in ('cam0.csv','cam1.csv','calibration.json'):
                meta[f]=tar.extractfile(m).read()
            elif f.startswith(('cam0/','cam1/')) and f.endswith('.pgm'):
                k=int(f[3]);i=int(Path(f).stem.split('_')[0])
                if not 0<=i<10000:raise ValueError(f)
                with (CACHE/(name+'.bin')).open('r+b' if (CACHE/(name+'.bin')).exists() else 'w+b') as file:
                    file.seek((2*i+k)*307215);buf=tar.extractfile(m).read();assert len(buf)==307215
                    file.write(buf)
        get=meta.__getitem__
    cal=json.loads(get('calibration.json'))
    cal={k:cal[k] for k in ['left','right','left_to_right']}
    assert cal['left']==cal['right'] and not any(cal['left']['coeffs'])
    assert cal['left']['size']==[640,480] and cal['left_to_right']['rotation_column_major']==np.eye(3).ravel().tolist()
    tables=[readcsv(get(f'cam{k}.csv')) for k in range(2)]
    n=len(tables[0]); assert len(tables[1])==n
    ns=np.array([int(x['sensor_ns']) for x in tables[0]],dtype=np.int64)
    assert all(int(y['sensor_ns'])==x for x,y in zip(ns,tables[1])) and min(np.diff(ns))>0
    if name=='A':
        chunk=readcsv(get('chunk_index.csv'))
        index={(r['channel'],r['file']):r for r in chunk}
        files={}
    if name in ('D','V'):
        flat=np.memmap(CACHE/(name+'.bin'),dtype=np.uint8,mode='r').reshape(n,2,307215)
    out=np.lib.format.open_memmap(CACHE/(name+'.npy'),'w+',dtype=np.uint8,shape=(n,2,480,640))
    digest=hashlib.sha256()
    for i in range(n):
        for k in (0,1):
            r=tables[k][i]; fn=r['file']
            assert int(fn.split('_')[0])==i
            if name=='B3':buf=get(f'cam{k}/'+fn)
            elif name=='A':
                entry=index[f'cam{k}',fn]; path=entry['chunk_file']; assert path.startswith(f'cam{k}/')
                assert int(entry['sensor_ns'])==ns[i]
                if path not in files:
                    files={file_key:obj for file_key,obj in files.items() if not file_key.startswith(f'cam{k}/')}
                    files[path]=get(path)
                j=int(entry['offset']);buf=files[path][j:j+int(entry['length'])]
            else:buf=flat[i,k].tobytes()
            assert len(buf)==307215 and buf[:15].split()==[b'P5',b'640',b'480',b'255']
            out[i,k]=np.frombuffer(buf,np.uint8,offset=15).reshape(480,640)
        digest.update(out[i])
    if tar:tar.close()
    out.flush()
    if name in ('D','V'):
        del flat
        (CACHE/(name+'.bin')).unlink()
    meta=dict(source=src.relative_to(ROOT).as_posix(),cal=cal,frames=n,frame_bytes_sha256=digest.hexdigest(),
              first_ns=int(ns[0]),max_gap_s=max(np.diff(ns))*1e-9,elapsed_s=(ns[-1]-ns[0])*1e-9,
              time_sha256=hashlib.sha256(ns.tobytes()).hexdigest())
    np.save(CACHE/(name+'_time.npy'),ns)
    (OUT/(name+'_input.json')).write_text(json.dumps(meta,ensure_ascii=False,indent=2),'utf8')
    print(name,meta['frames'],meta['elapsed_s'],meta['max_gap_s'],flush=True)

def read(name):
    d=json.loads((OUT/(name+'_input.json')).read_bytes());cal=d['cal']
    ns=np.load(CACHE/(name+'_time.npy'))
    f,g=cal['left']['focal']; x,y=cal['left']['center']
    return np.load(CACHE/(name+'.npy'),mmap_mode='r'),(ns-ns[0])*1e-9,np.array([[f,0,x],[0,g,y],[0,0,1.]]),-cal['left_to_right']['translation_m'][0]

if __name__=='__main__':
    for code in sys.argv[1:] or ['B3','A','D','V']:prepare(code)

