"""只读冻结包。借真实帧的匹配结果，在接口处逐项注入输入错误。"""
import hashlib, json, sys
from pathlib import Path
import cv2

root = Path.cwd()
frozen = root / "A_Eyes_Online/联网链路测试/短路线导航/目标入口/portable"
sys.path.insert(0, str(frozen))
from target_route import PlaceCatalog, TargetObservation
from segment_route import StereoReader, visual_evidence

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def test():
    cv2.setNumThreads(2)
    cv2.setRNGSeed(9)
    capture = root / "联网链路测试/数据/20261128_111411_029fbccc_运动复验/B_7be29ec9/raw"
    reader = StereoReader(capture)
    catalog, refs = PlaceCatalog.load(frozen / 'route_package.npz', frozen / 'place_catalog.json')
    new_request = json.loads((frozen / 'requests_demo.json').read_bytes())['create']
    def create():
        return TargetObservation(catalog, catalog.create_task(new_request))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def at(i):
        return visual_evidence(reader, i, refs, matcher, catalog.route)
    actual = [at(i) for i in (240, 248, 255, 263, 270)]
    assert all(row['near_landmark']=='P2' for row in actual)
    start = actual[2]['sensor_ns']
    def feed(rows):
        s = create()
        return [s.process(row)['status'] for row in rows]
    ordered = feed(actual[:3])
    same_time = feed([actual[0]]*3)
    duplicate = feed([{**actual[0], 'sensor_ns':t['sensor_ns'], 'timestamp_ms':t['timestamp_ms']} for t in actual[:3]])
    empty = feed([{**row, 'checkpoint_matches':[], 'appearance_matches':[], 'approach_matches':[]} for row in actual[:3]])
    def paused():
        s = create()
        for r in actual[:3]:
            s.process(r)
        assert s.control('pause', sensor_ns=start+100_000_000, clock=reader.clock)['accepted']
        return s
    backwards = paused().control('resume', sensor_ns=start+10_000_000, clock=reader.clock)
    active = paused()
    assert active.control('resume', sensor_ns=start+180_000_000, clock=reader.clock)['accepted']
    cross = [active.process({**row,'source_capture':'other-archive-test-only'})['status'] for row in actual[3:]]
    same = create()
    control = [same.process(row if i<2 else {**row, 'source_capture':'other-archive-test-only'})['status'] for i,row in enumerate(actual[:3])]
    return {'sample_ids':[row['frame_id'] for row in actual], 'normal':ordered,
            'repeat_same_timestamp':same_time,'changed_capture_in_active_session':control,
            'only_retimestamped_same_frame':duplicate, 'matched_lists_removed':empty,
            'reversed_control_time_accepted':backwards['accepted'],'changed_capture_after_resume':cross,
            'sha256':{name:digest(frozen / name) for name in ('target_route.py','segment_route.py','cross_trip.py','route_package.npz','place_catalog.json','requests_demo.json')},
            'test_only':True,'movement_permission':False}
if __name__ == '__main__':
    print(json.dumps(test(),ensure_ascii=False,indent=2))
