"""从项目根目录运行。复用 C① 的合成输入与静音接口，独立核算直行所需时间。"""
from copy import deepcopy
from math import hypot
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "S1.3_C①复核"))
from 复核输入 import Session


def probe(speed, occluded, until):
    # 两侧均为空。远处高物体只影响能否从尽头墙得到纵向位置变化。
    boxes = ((.40, 1.35, 6.10, 6.50, 2.30),) if occluded else ()
    session = Session()
    for i, z in enumerate(np.linspace(-2.2, -.4 * speed, 9), 1):
        session.step(i, round(1 + (i - 1) * .4, 3), 0., float(z),
                     boxes=boxes, active=False, until=until)
    for j in range(1, 13):
        session.step(9 + j, 4.2 + j / 30, 0., speed * (j / 30 - .4),
                     boxes=boxes, active=False, until=until)

    # 第 22 帧才请求判定，所有分支沿用同一段历史，不要求人执行任何指令。
    variants = [('无偏差', 0., 0), ('位姿重复', -speed / 30, 0)]
    if occluded:
        variants.append(('位姿只更新0.1毫米', -speed / 30 + .0001, 0))
    elif speed == .20:
        variants.append(('端墙偏近2毫米', 0., -2))
    radius = hypot(.497 / 2 + .05, .245 / 2 + .05) + .035 + .025
    distance = .75 * (.90 + .25) + .035 + .38 + radius
    need = 4.6 + 1 / 30 + .02 + distance / speed + 1.15
    for label, error, mm in variants:
        q = deepcopy(session).step(22, 4.6 + 1 / 30, 0., speed / 30, boxes=boxes,
                                   error=(0., error), mode='end_offset' if mm else 'clean',
                                   mm=mm, until=until)
        assert not q['permission'] and abs(q['true_velocity'][1] - speed) < 1e-8
        yield dict(case=label, occluded=occluded, speed=speed, limit=until,
                   depth=q['depth_sha'], pose=q['pose_sha'], still=q['still'],
                   at_rest=q['at_rest'], estimate=q['progress_speed_m_s'],
                   estimated_end=q['straight'][0].get('through_s'), required_end=need,
                   status=q['status'], events=[e['text'] for e in q['events']],
                   false_clear=q['status'] == '可通行' and need >= until)


if __name__ == '__main__':
    rows = []
    for group in [(.20, False, 12.9), (.20, True, 12.9), (.35, False, 12.9),
                  (.20, False, 45.)]:
        rows.extend(probe(*group))
    print(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False))
