"""读取现有实拍，背景RGB-D求位姿，独立椅面SIFT+深度重观测作参考。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Main_Control/route_navigation'))
from navigation import LocalTracker, VisualMap, color_depth_map, load_capture_frame


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BackgroundVisualMap(VisualMap):
    def __init__(self):
        super().__init__()
        self.depth = None

    def project_depth(self, frame):
        return self.depth

    def features(self, frame):
        features = super().features(frame)
        keep = features['uv'][:, 1] < 180
        return {key: value[keep] if value is not None else None
                for key, value in features.items()}


def sample_point(uv, depth, intrinsics):
    u, v = np.rint(uv).astype(int)
    if not (2 <= u < depth.shape[1]-2 and 2 <= v < depth.shape[0]-2):
        return None
    z = float(depth[v, u])
    if not .2 < z < 8.:
        # 沿用现有VisualMap的两像素最近表面补洞，来源仍是该张原始深度。
        patch = depth[v-2:v+3, u-2:u+3]
        good = patch[(patch > .2) & (patch < 8.)]
        if not len(good):
            return None
        z = float(np.min(good))
    return [(float(uv[0])-intrinsics['ppx'])*z/intrinsics['fx'],
            (float(uv[1])-intrinsics['ppy'])*z/intrinsics['fy'], z]


def prepare(capture, output):
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(7)
    source = json.loads((capture/'capture.json').read_text(encoding='utf8'))
    seed_index = 20
    seed = load_capture_frame(capture, seed_index)
    seed_depth = color_depth_map(seed)
    mask = np.zeros(seed.rgb.shape[:2], dtype=np.uint8)
    polygon = np.array([[400,285],[470,260],[532,285],[510,360],
                        [430,479],[240,479],[285,400],[330,330]])
    cv2.fillPoly(mask, [polygon], 255)
    sift = cv2.SIFT_create(nfeatures=1600)
    seed_kp, seed_des = sift.detectAndCompute(cv2.cvtColor(seed.rgb, cv2.COLOR_BGR2GRAY), mask)
    chosen = []
    for i in sorted(range(len(seed_kp)), key=lambda i: -seed_kp[i].response):
        point = sample_point(seed_kp[i].pt, seed_depth, source['color'])
        if point and .5 < point[2] < 1.4 and all(np.linalg.norm(np.array(seed_kp[i].pt)-np.array(seed_kp[j].pt)) > 8 for j in chosen):
            chosen.append(i)
        if len(chosen) >= 12:
            break
    if len(chosen) < 4:
        raise ValueError(f'椅面内部只有{len(chosen)}个可用参考特征，未伪造补点')
    reference_uv = np.array([seed_kp[i].pt for i in chosen], dtype=np.float32)
    reference_des = seed_des[chosen]
    picture = seed.rgb.copy()
    cv2.polylines(picture, [polygon], True, (0, 220, 255), 2)
    for i, (u, v) in enumerate(reference_uv):
        cv2.circle(picture, (round(float(u)), round(float(v))), 4, (50, 255, 50), 1)
        cv2.putText(picture, str(i), (round(float(u))+3, round(float(v))-3), 0, .35, (50,255,50), 1)
    cv2.imwrite(str(output/'chair_reference_f20.png'), picture)
    visual = BackgroundVisualMap()
    tracker = LocalTracker(visual=visual, mode='offline_replay')
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    rows = []
    for index, sample in enumerate(source['samples']):
        frame = load_capture_frame(capture, index)
        started = time.perf_counter()
        visual.depth = color_depth_map(frame)
        pose = tracker.update(frame)
        observations = {}
        reference_status = 'before_reference_seed'
        if index >= seed_index:
            keypoints, descriptors = sift.detectAndCompute(cv2.cvtColor(frame.rgb, cv2.COLOR_BGR2GRAY), None)
            pairs = []
            if descriptors is not None and len(descriptors) >= 2:
                reverse = matcher.knnMatch(descriptors, reference_des, k=2)
                reverse_best = {m.queryIdx: m.trainIdx for pair in reverse if len(pair)==2
                                for m,n in [pair] if m.distance < .65*n.distance}
                forward = matcher.knnMatch(reference_des, descriptors, k=2)
                pairs = [m for pair in forward if len(pair)==2 for m,n in [pair]
                         if m.distance < .65*n.distance and reverse_best.get(m.trainIdx)==m.queryIdx]
            reference_status = 'not_reobserved'
            if len(pairs) >= 4:
                old = np.array([reference_uv[m.queryIdx] for m in pairs])
                new = np.array([keypoints[m.trainIdx].pt for m in pairs])
                _, inliers = cv2.findHomography(old, new, cv2.RANSAC, 2.5)
                if inliers is not None and int(inliers.sum()) >= 4:
                    for m, keep in zip(pairs, inliers.ravel()):
                        if keep:
                            uv = keypoints[m.trainIdx].pt
                            xyz = sample_point(uv, visual.depth, source['color'])
                            if xyz:
                                observations[str(m.queryIdx)] = {'uv': list(uv), 'point_in_camera_m': xyz}
                    reference_status = 'reobserved' if observations else 'depth_unavailable'
        rows.append({'index':index,'frame_id':frame.frame_id,
            'session_id':frame.session_id,'source_epoch':1,
            'reference_epoch':pose['reference_epoch'], 'clock_id':frame.clock,
            'observed_s':frame.rgb_timestamp_ms/1000,
            'depth_observed_s':frame.depth_timestamp_ms/1000,
            'rgb_frame_id':frame.rgb_frame_id,'depth_frame_id':frame.depth_frame_id,
            'rgb_sha256':digest(capture/'rgb'/(frame.frame_id+'.png')),
            'depth_sha256':digest(capture/'depth'/(frame.frame_id+'.png')),
            'tracking':pose['tracking'],'pose_reason':pose['reason'],
            'T_anchor_camera':pose.get('T_anchor_camera'),
            'pose_valid_until_s':(pose.get('valid_until_ms') or 0)/1000,
            'quality':pose.get('quality'), 'reference_status':reference_status,
            'reference_points':observations,
            'algorithm_ms':(time.perf_counter()-started)*1000})
    (output/'real_inputs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
    metadata={'data_kind':'real_recorded_rgbd','capture':str(capture.resolve()),
        'capture_sha256':digest(capture/'capture.json'),'frames':len(rows),
        'pose_module_sha256':digest(ROOT/'Main_Control/route_navigation/navigation.py'),
        'preparation_sha256':digest(Path(__file__)),
        'rgbd_extrinsics':'original capture SDK depth_to_color; distortion coefficients zero',
        'target_reference':'human selected chair-cloth interior ROI at f20, SIFT mutual ratio .65 + 2D homography + actual depth',
        'reference_seed_index':seed_index,'roi_polygon_pixels':polygon.tolist(),
        'seed_depth_band_m':[.5,1.4],
        'depth_sampling':'exact projected depth, else nearest valid within two pixels as existing VisualMap',
        'reference_uv':reference_uv.tolist(),'reference_count':len(reference_uv),
        'pose_target_exclusion':'only original ORB keypoints y<180, no image masking/added features',
        'body_transform':'unavailable','inertial_fusion':False,
        'reference_limits':'reobservation consistency, no external position ground truth or independent depth calibration',
        'tracking_frames':sum(r['tracking']=='tracking' for r in rows),
        'reference_frames':sum(bool(r['reference_points']) for r in rows)}
    (output/'input_provenance.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(metadata,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--capture',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();prepare(args.capture,args.out)
