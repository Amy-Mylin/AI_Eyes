"""小鹿日常入口，复用Eyes中的已核硬件适配与测试资源。"""
import argparse
from pathlib import Path
import sys

TOOLS=Path('/home/mylin/Desktop/Eyes/experience_stage1')
sys.path.insert(0,str(TOOLS))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from acceptance_runtime import AcceptanceRun


class Application(AcceptanceRun):
    def __init__(self,**kwargs):
        super().__init__(foundation=True,**kwargs)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve',action='store_true')
    args=parser.parse_args()
    if args.serve:
        from acceptance_panel import serve
        serve(18861,run=Application())
    else:print('小鹿入口已就绪，待明确开始后启动设备。')
