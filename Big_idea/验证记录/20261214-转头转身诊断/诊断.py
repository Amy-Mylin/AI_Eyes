"""只读 A 趟故障样本。侧拍只用于选择对照区间和解释，不输入运动判定。"""
import csv
import hashlib
import io
import json
import sys
import tarfile
import tempfile
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / '联网链路测试/数据'
SLOT = '20261214_A_236d5d7f'
NOTE = DATA / '20261214_到场' / SLOT
ARCHIVE = ROOT / '盒端文件备份/阶段二现场/development/20261214' / (SLOT + '.tar')
OFFSET = json.loads((NOTE / '侧拍对齐.json').read_bytes())['best_joint_s']
WD = DATA / '20261212_腰部检步与按步计程/远端核验177b828/联网链路测试/盒端复验/20261212_腰部检步与按步计程'
PD = DATA / '20261208_盒端BMI160四方案工作树/Main_Control/motion/waist_phone'
sys.path[:0] = [str(PD), str(WD)]
# 保留实验脚本的版本约束。工作树变化时，避免把新算法跑出的数当成原结果。
for source, digest in {
    PD / 'pair.py':'c2bb03c95146239d12c7827d7ee0393fd415c1e4937700f557a4ddc40c4b3ee8',
    WD / 'field.py':'2af832871ac6d3f336de139e57d6da6390ce18010547d804d6787009e6babef6',
    WD / 'waist.py':'0eab1e1cf8573ffa43c2e6749012b782ddb6eaa470bedddad07087ecf63bc870',
}.items():
    assert hashlib.sha256(source.read_bytes()).hexdigest()==digest,source
import pair
import field

LIMIT = 56.4
assert OFFSET == 53.46


class Capture:
    def __init__(self):
        self.tar = tarfile.open(ARCHIVE, 'r:')
        self.zero = self.read('raw/ready.json')['host_ns']
        self.cal = self.read('raw/calibration.json')
        self.left = self.csv('cam0')
        self.time = np.array([self.side(int(row['host_ns'])) for row in self.left])

    def side(self, ns):
        return (ns - self.zero) * 1e-9 - OFFSET

    def blob(self, name):
        return self.tar.extractfile(name).read()

    def read(self, name):
        return json.loads(self.blob(name))

    def csv(self, name):
        return list(csv.DictReader(io.StringIO(self.blob('raw/' + name + '.csv').decode())))


def diagnostic_frames(cap):
    """不改原回执，不补手机结束消息。仅对 FBOX 复算已知的时钟可用片段。"""
    receipt = cap.read('box/receipt.json')
    stream = cap.blob('box/stream.jsonl')
    assert receipt['session'] == '20261214/A_236d5d7f' and receipt['status'] == 'complete'
    assert hashlib.sha256(stream).hexdigest() == receipt['stream_sha256']
    values, pongs = pair.read_events(stream, receipt)
    times = {k:[v[0] for v in rows] for k,rows in values.items()}
    arrivals = {k:[v[1] for v in rows] for k,rows in values.items()}
    clock = [p[0] for p in pongs]
    frames = []
    for row, t in zip(cap.left, cap.time):
        if t >= LIMIT:
            break
        stamp,cut,wall = [int(row[k]) for k in ('sensor_ns','host_ns','wall_ns')]
        exposure = cut - (wall - stamp)
        assert row['domain'] == 'Global Time' and -2e6 <= wall - stamp < 300e6
        anchors = pongs[bisect_left(clock,cut-pair.CLOCK_MAX_AGE):bisect_right(clock,cut)]
        assert len(anchors) >= 2
        lo,hi = pair.bounds(anchors[-1][3], anchors)
        assert 0 <= hi - lo <= pair.CLOCK_MAX_WIDTH
        spans = {}
        for k in pair.CHANNELS:
            spans[k], why = pair.window(values[k],times[k],arrivals[k],anchors,cut,
                                        min(cut,exposure),receipt['observation_uncertainty_ns'])
            assert why is None, (k,t,why)
        frames.append(dict(sensor_ns=stamp,host_ns=cut,exposure_host_ns=exposure,
                           clock_pong_ids=[p[4] for p in anchors],clock_width_ns=hi-lo,
                           channels=spans,reason='usable'))
    assert sum(0 <= cap.side(f['host_ns']) < LIMIT for f in frames) == 846
    payload = dict(frames=frames,samples=values,identity={'qualification':'incomplete_diagnostic_only'},
                   sample_policy={'indices':'start_inclusive_stop_exclusive'})
    # 临时文件仅满足原版函数的读取接口，所有输出与正式评估完全隔离。
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ['accel.csv','gyro.csv','calibration.json']:
            (root/name).write_bytes(cap.blob('raw/'+name))
        path = root/'diagnostic.json'
        path.write_text(json.dumps(payload),encoding='utf-8')
        head = field.head_angles(root, root/'calibration.json', frames)
        # 沿用实验版函数要求的正步长参数。这里不取计距结果，也不推定实际步长。
        rows,_ = field.one(path,head,{}, {},0.38,False)
    return [dict(side_s=round(cap.side(x['host_ns']),5),**{k:x[k] for k in
            ('walking','steps','waist_yaw_deg','head_yaw_deg','action')}) for x in rows
            if 0 <= cap.side(x['host_ns']) < LIMIT]


if __name__ == '__main__':
    cap = Capture()
    rows = diagnostic_frames(cap)
    with (HERE/'旧实验逐帧.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for lo,hi in [(0,8),(10,13),(13,16),(19,21),(22,26),(27,35),(36,40),(40,44),(44,48),(48,53)]:
        win = [x for x in rows if lo <= x['side_s'] < hi]
        print(lo,hi, dict(Counter(x['action'] for x in win)), '走态帧',sum(x['walking'] or 0 for x in win))
    cap.tar.close()
