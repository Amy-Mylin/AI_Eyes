"""教室高斯扫描的后台回接。跨段约束只用于场景展示，原分段和定位输出独立保留。"""
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from navigation import VisualMap
from box_cached_match import CachedMatcher


@dataclass
class Keyframe:
    epoch: int
    number: int
    stamp_ms: float
    pose: np.ndarray
    features: dict
    signature: np.ndarray


def signature(features):
    desc = features["des"]
    if desc is None or len(desc) < 35:
        return None
    if desc.dtype!=np.uint8:
        mean=desc.mean(axis=0).astype(np.float32)
        return mean/max(float(np.linalg.norm(mean)),1e-8)
    return np.unpackbits(desc, axis=1).mean(axis=0).astype(np.float32)


def disagreement(a, b):
    rotation = a[:3, :3].T @ b[:3, :3]
    angle = np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), float(angle)


class RoomLinks:
    """每个分段的原点固定。先找旧关键帧，再用后续不同画面复核或撤销回接。"""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.visual = VisualMap()
        self.visual.matcher=CachedMatcher()
        self.bank = []
        self.links = {}
        self.rejected = {}
        self.trials = {}
        self.count = Counter()
        self.epoch = None
        self.generation = None
        self.source = None
        self.revision = 0
        self.status = "local"

    def root_pose(self, epoch):
        transform = np.eye(4)
        while epoch in self.links:
            match = self.links[epoch]
            transform = np.array(match["T_parent_epoch"]) @ transform
            epoch = match["parent"]
        return epoch, transform

    def _publish(self):
        self.revision += 1
        tmp = self.folder / "room-links.tmp"
        tmp.write_text(json.dumps(dict(version=1, revision=self.revision,
            links=self.links, rejected=self.rejected), allow_nan=False), encoding="utf8")
        os.replace(tmp, self.folder / "room-links.json")

    def _remember(self, frame):
        if len(frame.features["uv"]) < 100:
            return
        prior = [item for item in self.bank if item.epoch == frame.epoch]
        if prior and frame.number - prior[-1].number < 22:
            return
        self.bank.append(frame)
        if len(self.bank) > 40:
            # 达到预算时优先疏化重复最多的分段，保留各段首张和近期视角。
            groups = Counter(item.epoch for item in self.bank)
            largest = max(groups, key=groups.get)
            pool = [i for i, item in enumerate(self.bank) if item.epoch == largest]
            del self.bank[pool[1] if len(pool) >= 3 else pool[0]]

    def _match(self, frame, calibration):
        self.visual.matcher=CachedMatcher(cv2.NORM_HAMMING if frame.features['des'].dtype==np.uint8 else cv2.NORM_L2)
        pool = [item for item in self.bank if item.epoch < frame.epoch]
        if not pool:
            return None, False
        pool.sort(key=lambda item: np.linalg.norm(item.signature - frame.signature))
        good = []
        for old in pool[:8]:
            try:
                relative, q = self.visual.estimate(old.features, frame.features, calibration)
            except cv2.error:
                continue
            if (relative is None or q["inliers"] < 35 or q["inlier_ratio"] < .65 or
                    q["reprojection_median_px"] > 1.6 or q["depth_matches"] < 35 or
                    q.get("depth_residual_median_m",float("inf"))>.08 or
                    min(q["inlier_span_px"])<65 or max(q["inlier_span_px"])<140):
                continue
            if not self._depth_support(old.features,frame.features,relative,calibration):
                continue
            root, parent_pose = self.root_pose(old.epoch)
            transform = parent_pose @ old.pose @ np.linalg.inv(relative) @ np.linalg.inv(frame.pose)
            good.append((q["inliers"], root, transform, old.number, old.epoch))
        if not good:
            return None, False
        best = max(good, key=lambda match: match[0])
        for inliers, root, transform, _, _ in good:
            if inliers < .75 * best[0]:
                continue
            distance, angle = disagreement(best[2], transform)
            if root != best[1] or distance > .12 or angle > 5:
                return None, True
        evidence=set()
        for solution in good:
            distance,angle=disagreement(best[2],solution[2])
            if solution[1]==best[1] and distance<=.09 and angle<=4:
                evidence.add((solution[4],solution[3]))
        supporting=[old for old in pool if (old.epoch,old.number) in evidence]
        independent=False
        for old in supporting[1:]:
            _,first_transform=self.root_pose(supporting[0].epoch)
            _,old_transform=self.root_pose(old.epoch)
            distance,angle=disagreement(first_transform@supporting[0].pose,old_transform@old.pose)
            if angle>=2 or distance>=.025:independent=True
        return (*best,independent,sorted({old.epoch for old in supporting})), False

    def _depth_support(self,reference,query,relative,calibration):
        pairs=self.visual.matcher.knnMatch(reference["des"],query["des"],k=2)
        matches=[first for pair in pairs if len(pair)==2 for first,second in [pair] if first.distance<.72*second.distance]
        if len(matches)<35:return False
        ri=[match.queryIdx for match in matches];qi=[match.trainIdx for match in matches]
        z=reference["z"][ri];other=query["z"][qi]
        valid=(z>.2)&(z<8)&(other>.2)&(other<8)
        if np.count_nonzero(valid)<35:return False
        uv=reference["uv"][ri][valid];q_uv=query["uv"][qi][valid];z=z[valid];other=other[valid]
        k=calibration["color"]
        xyz=np.column_stack(((uv[:,0]-k["ppx"])*z/k["fx"],(uv[:,1]-k["ppy"])*z/k["fy"],z))
        projected=xyz@relative[:3,:3].T+relative[:3,3]
        positive=projected[:,2]>.2
        projected=projected[positive];q_uv=q_uv[positive];other=other[positive]
        if len(projected)<35:return False
        pixels=projected[:,:2]/projected[:,2:3]*[k["fx"],k["fy"]]+[k["ppx"],k["ppy"]]
        supported=(np.linalg.norm(pixels-q_uv,axis=1)<2.5)&(np.abs(projected[:,2]-other)<.08)
        return np.count_nonzero(supported)>=35 and float(np.mean(supported))>=.6

    def observe(self, epoch, number, stamp_ms, pose, features, calibration, source, generation):
        if source != self.source:
            had_source=self.source is not None
            self.bank.clear()
            self.trials.clear()
            self.links.clear()
            self.rejected.clear()
            self.count.clear()
            self.source = source
            if had_source:self._publish()
        if epoch != self.epoch or generation != self.generation:
            self.epoch = epoch
            self.generation = generation
            if epoch not in self.links:
                self.trials.pop(epoch, None)
        self.count[epoch] += 1
        desc = signature(features)
        rejected=self.rejected.get(epoch)
        if rejected and number-rejected["frame"]>=30:
            del self.rejected[epoch]
            self.trials.pop(epoch,None)
            self._publish()
            rejected=None
        if desc is None or rejected:
            self.status = "separate"
            return
        frame = Keyframe(epoch, number, stamp_ms, pose, features, desc)
        # 已接段仍检查漂移，只有更早的地图才可成为父节点。
        linked = epoch in self.links
        if linked and self.count[epoch] % 3:
            self.status = "joined"
            return
        best, ambiguous = self._match(frame, calibration)
        if ambiguous and linked:
            self._reject(epoch, number, "conflicting_old_views")
            return
        if best is None:
            if not linked:
                self.trials.pop(epoch, None)
                self._remember(frame)
            self.status = "joined" if linked else "local"
            return
        _, parent, transform, ref, reference_epoch, independent,dependencies = best
        if linked:
            old = self.links[epoch]
            distance, angle = disagreement(np.array(old["T_parent_epoch"]), transform)
            if old["parent"] != parent or distance > .09 or angle > 4:
                self._reject(epoch, number, "later_view_disagrees")
            return
        trial = self.trials.get(epoch)
        if trial and (parent != trial["parent"] or stamp_ms - trial["last"] > 1600):
            trial = None
        if trial:
            recent = trial["observations"]
            center = self._center(recent)
            distance, angle = disagreement(center, transform)
            if distance > .09 or angle > 4:
                self._reject(epoch, number, "return_views_disagree")
                return
        else:
            trial = dict(parent=parent, via=reference_epoch, observations=[transform], start=stamp_ms,
                         first_pose=pose.copy(),novel=False,dependencies=set(),last=stamp_ms,last_vote=stamp_ms,first_frame=number,votes=0)
            self.trials[epoch] = trial
        trial["last"] = stamp_ms
        trial["dependencies"].update(dependencies)
        if stamp_ms - trial["last_vote"] >= 300:
            trial["votes"] += 1
            trial["last_vote"] = stamp_ms
            trial["observations"].append(transform)
        self.status = "checking"
        motion,rotation=disagreement(trial["first_pose"],pose)
        trial["novel"]=trial["novel"] or independent or motion>=.012 or rotation>=1
        if trial["votes"] >= 3 and stamp_ms - trial["start"] >= 1200 and trial["novel"]:
            self.links[epoch] = dict(parent=parent, via=trial["via"], T_parent_epoch=self._center(trial["observations"]).tolist(),
                first_frame=trial["first_frame"], confirmed_frame=number, reference_frame=ref,
                dependencies=sorted(trial["dependencies"]))
            self.status = "joined"
            self._publish()

    @staticmethod
    def _center(observations):
        # 从真实刚体解中选平移最接近中位数的一次，保留该次旋转。
        median = np.median([obs[:3, 3] for obs in observations], axis=0)
        return min(observations, key=lambda obs: np.linalg.norm(obs[:3, 3] - median))

    def _reject(self, epoch, number, reason):
        self.links.pop(epoch, None)
        # 已确认的父级若撤销，依赖其坐标的约束不得继续使用。
        dependents = [epoch]
        while dependents:
            parent = dependents.pop()
            children = [e for e, link in self.links.items() if link["parent"] == parent or link["via"] == parent or parent in link.get("dependencies",[])]
            for child in children:
                del self.links[child]
                self.rejected[child] = dict(frame=number, reason="parent_revoked")
            dependents.extend(children)
        self.trials.pop(epoch, None)
        self.rejected[epoch] = dict(frame=number, reason=reason)
        self.status = "separate"
        self._publish()


class BackgroundRoomLinks:
    """耗时搜图不占用采集线程。繁忙时跳过查询，保留每段原模型。"""

    def __init__(self, folder):
        self.engine = RoomLinks(folder)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="room-links")
        self.job = None
        self.generation = 0
        self.last_lost = False
        self.lock = threading.Lock()
        self.view = {}

    def lost(self):
        if not self.last_lost:
            self.generation += 1
            self.last_lost = True

    def submit(self, frame, pose, tracker):
        self.last_lost = False
        if self.job is not None:
            if not self.job.done():
                return
            self.job.result()
        source = (frame.source_capture, frame.run_id, frame.session_id, frame.stream_id,
                  tracker.calibration_key)
        args = (pose["reference_epoch"], frame.rgb_frame_id, frame.rgb_timestamp_ms,
                np.asarray(pose["T_anchor_camera"]), tracker.previous, frame.calibration,
                source, self.generation)
        self.job = self.pool.submit(self._work, args)

    def _work(self, args):
        self.engine.observe(*args)
        epoch = args[0]
        parent, transform = self.engine.root_pose(epoch)
        with self.lock:
            self.view = dict(epoch=epoch, status=self.engine.status, root=parent,
                T_root_epoch=transform.tolist(), revision=self.engine.revision,
                generation=args[-1], observed_frame=args[1], published_at_ms=time.time()*1000)
            self.view["links"]=json.loads(json.dumps(self.engine.links))

    def snapshot(self, epoch):
        with self.lock:
            return self.view.copy() if self.view.get("epoch") == epoch and self.view.get("generation")==self.generation else {}

    def close(self):
        self.pool.shutdown(wait=True)
        if self.job is not None:
            self.job.result()
