"""构建本扫描模块的无损深度投影内核，并记录源码、参数及二进制校验值。"""
import hashlib,json,os,subprocess,uuid
from pathlib import Path

HERE=Path(__file__).resolve().parent
FLAGS=['-O3','-shared','-fPIC','-ffp-contract=off']


def build():
    source=HERE/'box_depth_projection.c';target=HERE/'depth_projection.so'
    temporary=target.with_name('depth_projection-'+uuid.uuid4().hex+'.so')
    try:
        subprocess.run(['gcc',*FLAGS,str(source),'-lm','-o',str(temporary)],check=True)
        metadata=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            binary_sha256=hashlib.sha256(temporary.read_bytes()).hexdigest(),flags=FLAGS,
            compiler=subprocess.check_output(['gcc','--version'],text=True).splitlines()[0])
        os.replace(temporary,target)
        stamp=HERE/('depth_projection-'+uuid.uuid4().hex+'.json.tmp')
        stamp.write_text(json.dumps(metadata,indent=2),encoding='utf8');os.replace(stamp,HERE/'depth_projection-build.json')
        print(json.dumps(metadata),flush=True)
    finally:
        if temporary.exists():temporary.unlink()


if __name__=='__main__':build()
