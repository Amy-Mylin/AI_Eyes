"""从当前联网版源码构建单独的声纹候选目录，供盒端回放或后续确认后的发布使用。"""
import argparse
from pathlib import Path
import runpy
import subprocess
import tempfile


def build(destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('请选择一个新的候选输出目录')
    destination.parent.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    deployment = runpy.run_path(str(root/'联网链路测试/盒端复验/deploy.py'))
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        output = Path(scratch)/'candidate'
        output.mkdir()
        for name in deployment['FILES']:
            source = deployment['SHARED_FILES'].get(name, deployment['SRC']/name)
            (output/name).write_bytes(source.read_bytes().replace(b'\r\n', b'\n'))
        subprocess.run(['git','apply','--no-index','--whitespace=nowarn',str(here/'integration.patch')],
                       cwd=output,check=True)
        module = here/'wearer_voice.py'
        (output/module.name).write_bytes(module.read_bytes().replace(b'\r\n', b'\n'))
        output.rename(destination)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    build(parser.parse_args().out)
