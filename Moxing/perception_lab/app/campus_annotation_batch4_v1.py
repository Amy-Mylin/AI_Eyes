"""最后选定C15–C20的薄入口；复用第三批逻辑，不覆盖既有canonical。"""
import argparse
from pathlib import Path
import campus_annotation_batch3_v1 as core

ROOT=core.ROOT
SETTINGS={
    "DATA":ROOT/"data/campus_annotation_batch4_v1", "OUT":ROOT/"results/campus_annotation_batch4_v1",
    "IDS":("C15","C16","C17","C18","C19","C20"),
    "SELECTION":dict(zip(("C15","C16","C17","C18","C19","C20"),(
        "C01O_V001_f001273","C01O_V001_f003386","C01O_V002_f000006","C01O_V006_f000006","C01O_V005_f001727","C01O_V008_cvf000006"))),
    "PURPOSES":("转角黄色实体容器与轮子","强日光/栏杆影子下的门面","较小单椅与细脚尺度","三把完整椅子与腿间地面","三椅背面/侧背及遮挡","可辨真实弱光的墙柱栏杆与部分地面"),
    "BATCH_NO":4,"SEED_FILENAME":"seed_campus_annotation_batch4_v1.py","ENTRY_FILENAME":"campus_annotation_batch4_v1.py",
    "FOCUS_NOTES":"C15黄色容器只标静态实体5，不能假称纸箱；C16门面/阴影/亮斑不改表面类别，不新增开闭识别；C17小腿看不清不补、缩小消失如实记；C18/C19不同椅子布局不测净宽/可通过；C20只本帧可辨弱光，暗前景和窗内保持ignore，不借亮图补画。"
}


def run(action):
    previous={k:getattr(core,k) for k in SETTINGS}
    try:
        for k,v in SETTINGS.items():setattr(core,k,v)
        core.prepare() if action=="prepare" else core.render()
    finally:
        for k,v in previous.items():setattr(core,k,v)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("action",choices=["prepare","render"])
    run(parser.parse_args().action)
