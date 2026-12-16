"""现场与文件回放共用的固定参考三态处理和版本化输出。"""
from dataclasses import dataclass
import time
import cv2
import numpy as np
from surface_v1 import SurfaceV1


@dataclass
class FramePacket:
    depth_u16: np.ndarray | None
    rgb_bgr: np.ndarray | None
    frame_id: int | None
    color_frame_id: int | None
    depth_timestamp_ms: float | None
    rgb_timestamp_ms: float | None
    depth_domain: str
    rgb_domain: str
    source: str
    capture_id: str | None
    source_sample: str | None
    source_capture_epoch_s: float | None
    ingest_epoch_s: float
    monotonic_s: float | None
    status_hint: str | None = None
    motion_px: float | None = None
    inliers: int = 0
    raw_depth_u16: np.ndarray | None = None
    aligned_depth_frame_id: int | None = None
    source_record_version: int | None = None
    source_elapsed_s: float | None = None
    phase_elapsed_s: float | None = None


@dataclass
class Output:
    status: dict
    blobs: dict
    rgb_jpg: bytes
    masks: dict


class SceneCore:
    def __init__(self, intrinsics, depth_scale_m, source_info):
        self.intrinsics = intrinsics
        self.depth_scale_m = float(depth_scale_m)
        self.source_info = source_info
        self.surface = SurfaceV1((240, 320))
        self.phase = 'PREVIEW'
        self.previous_status = None
        self.version = 0
        self.started_mono = None
        self.reference = None
        self.orb = cv2.ORB_create(nfeatures=1500)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        yy, xx = np.mgrid[0:480:2, 0:640:2]
        self.ray_x = (xx - intrinsics['ppx']) / intrinsics['fx']
        self.ray_y = (yy - intrinsics['ppy']) / intrinsics['fy']
        self.last_output = None

    def control(self, event, monotonic_s=None):
        if event == 'begin':
            self.phase = 'LIVE'
            self.surface.reset()
            self.reference = None
            self.started_mono = monotonic_s
        elif event == 'reset':
            self.phase = 'PREVIEW'
            self.surface.reset()
            self.reference = None
            self.started_mono = None
        else:
            raise ValueError('未知控制事件')

    def _pose_status(self, rgb):
        kp, des = self.orb.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), None)
        if self.phase == 'PREVIEW':
            return ('PREVIEW' if des is not None and len(kp) > 80 else 'WARMUP', 0.0, 0)
        if self.reference is None:
            if des is not None and len(kp) > 80:
                self.reference = (kp, des)
                return 'LIVE', 0.0, 0
            return 'FROZEN', None, 0
        if des is None:
            return 'FROZEN', None, 0
        pairs = self.matcher.knnMatch(self.reference[1], des, k=2)
        good = [a for pair in pairs if len(pair) == 2 for a,b in [pair] if a.distance < .7*b.distance]
        if len(good) <= 30:
            return 'FROZEN', None, 0
        src = np.float32([self.reference[0][m.queryIdx].pt for m in good])
        dst = np.float32([kp[m.trainIdx].pt for m in good])
        affine, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2)
        if affine is None:
            return 'FROZEN', None, 0
        inliers = int(mask.sum())
        corners = np.float32([[0,0],[640,0],[0,480],[640,480],[320,240]])
        motion = float(np.max(np.linalg.norm(corners @ affine[:, :2].T + affine[:, 2] - corners, axis=1)))
        return ('LIVE' if inliers >= 30 and motion < 2 else 'FROZEN', motion, inliers)

    def _blob(self, mask, depth, color_bgr, fixed_rgb=None):
        if not mask.any():
            return b''
        points = np.column_stack((self.ray_x[mask]*depth[mask], self.ray_y[mask]*depth[mask], depth[mask]))
        colors = (np.tile(fixed_rgb, (len(points),1)) if fixed_rgb is not None else
                  color_bgr[mask, ::-1].astype(np.float32)/255)
        return np.column_stack((points, colors)).astype('<f4').tobytes()

    def process(self, packet):
        t0 = time.monotonic()
        valid_frame = (packet.depth_u16 is not None and packet.rgb_bgr is not None and
                       packet.depth_u16.shape == (480,640) and packet.rgb_bgr.shape == (480,640,3))
        if not valid_frame:
            status, motion, inliers = 'FROZEN', packet.motion_px, packet.inliers
            update = self.surface.freeze('missing_or_malformed_rgbd')
            raw_depth = np.zeros((240,320),np.float32)
            rgb = None
        else:
            rgb = packet.rgb_bgr
            raw_depth = packet.depth_u16[::2,::2].astype(np.float32)*self.depth_scale_m
            source_time=(packet.source_capture_epoch_s if packet.source_capture_epoch_s is not None else packet.monotonic_s)
            device_domains_ok=packet.depth_domain in ('System Time','timestamp_domain.system_time') and packet.rgb_domain in ('System Time','timestamp_domain.system_time')
            device_timestamps_ok=(packet.depth_timestamp_ms is not None and packet.rgb_timestamp_ms is not None and
                np.isfinite(packet.depth_timestamp_ms) and np.isfinite(packet.rgb_timestamp_ms))
            source_age_ms=(packet.ingest_epoch_s*1000-min(packet.depth_timestamp_ms,packet.rgb_timestamp_ms)
                if device_timestamps_ok else None)
            if packet.source=='device' and not device_domains_ok:
                status,motion,inliers='FROZEN',packet.motion_px,packet.inliers
                update=self.surface.freeze('time_mapping_unverified')
            elif packet.source=='device' and (not device_timestamps_ok or source_age_ms < -100):
                status,motion,inliers='FROZEN',packet.motion_px,packet.inliers
                update=self.surface.freeze('invalid_or_future_source_time')
            elif packet.source=='device' and source_age_ms>500:
                status,motion,inliers='FROZEN',packet.motion_px,packet.inliers
                update=self.surface.freeze('source_stale_at_ingest')
            elif packet.source=='replay' and (source_time is None or not np.isfinite(source_time)):
                status,motion,inliers='FROZEN',packet.motion_px,packet.inliers
                update=self.surface.freeze('missing_source_timebase')
            else:
                status=motion=inliers=update=None
            if update is not None:
                pass
            elif packet.status_hint is None:
                status, motion, inliers = self._pose_status(rgb)
            else:
                status, motion, inliers = packet.status_hint, packet.motion_px, packet.inliers
            if update is not None:
                pass
            elif status in ('PREVIEW','WARMUP'):
                self.surface.reset(advance_epoch=False)
                update = (self.surface.update(raw_depth, rgb[::2,::2], frame_id=packet.frame_id,
                          timestamp_s=source_time,
                          raw_timestamp_ms=packet.depth_timestamp_ms,
                          reason='preview_single_frame') if status == 'PREVIEW' else self.surface.freeze('warmup_no_reference'))
            elif status == 'LIVE':
                if self.previous_status in ('PREVIEW','WARMUP',None):
                    self.surface.reset(advance_epoch=False)
                update = self.surface.update(raw_depth, rgb[::2,::2], frame_id=packet.frame_id,
                    timestamp_s=source_time,
                    raw_timestamp_ms=packet.depth_timestamp_ms, source=packet.source_sample)
                if update.reason != 'fixed_reference_valid':
                    status = 'FROZEN'
            elif status == 'FROZEN':
                update = self.surface.freeze('fixed_reference_pose_invalid')
            else:
                raise ValueError('未知帧状态')
            if packet.source=='device' and status in ('LIVE','PREVIEW') and device_timestamps_ok and (
                time.time()*1000-min(packet.depth_timestamp_ms,packet.rgb_timestamp_ms)>500):
                status='FROZEN'
                update=self.surface.freeze('source_stale_after_processing')
        self.previous_status = status
        current = update.current if status in ('LIVE','PREVIEW') else np.zeros((240,320),bool)
        unknown = (self.surface.surface > 0) & ~current
        cleared = update.cleared if status == 'LIVE' else np.zeros((240,320),bool)
        if status != 'LIVE':
            cleared[:] = False
        self.version += 1
        blobs = {
            'current': self._blob(current,self.surface.surface,self.surface.color),
            'historical_unknown': self._blob(unknown,self.surface.surface,self.surface.color,fixed_rgb=(1.0,.55,.1)),
            'confirmed_interval': self._blob(cleared,(self.surface.current_clear_start_m+self.surface.current_clear_end_m)/2,
                                              self.surface.color,fixed_rgb=(1.0,.12,.12))}
        rgb_jpg = cv2.imencode('.jpg',rgb)[1].tobytes() if rgb is not None else b''
        output_epoch = time.time()
        source_deadline=(min(packet.depth_timestamp_ms,packet.rgb_timestamp_ms)/1000+.5
            if packet.source=='device' and packet.depth_timestamp_ms is not None and
               packet.rgb_timestamp_ms is not None and
               packet.depth_domain in ('System Time','timestamp_domain.system_time') and
               packet.rgb_domain in ('System Time','timestamp_domain.system_time') else None)
        state = {'schema':'scene-live-output.v1','schema_version':1,'version':self.version,'status':status,'reason':update.reason,
                 'epoch':self.surface.epoch,'source':packet.source,'capture_id':packet.capture_id,
                 'source_sample':packet.source_sample,'source_info':self.source_info,
                 'source_record_version':packet.source_record_version,
                 'frame_id':packet.frame_id,'color_frame_id':packet.color_frame_id,
                 'aligned_depth_frame_id':packet.aligned_depth_frame_id,
                 'original_depth_timestamp_ms':packet.depth_timestamp_ms,
                 'original_rgb_timestamp_ms':packet.rgb_timestamp_ms,
                 'original_timestamp_domain':{'depth':packet.depth_domain,'rgb':packet.rgb_domain},
                 'source_capture_epoch_s':packet.source_capture_epoch_s,
                 'source_monotonic_s':packet.monotonic_s,
                 'source_elapsed_s':packet.source_elapsed_s,
                 'phase_elapsed_s':packet.phase_elapsed_s,
                 'ingest_epoch_s':packet.ingest_epoch_s,'output_epoch_s':output_epoch,
                 'output_time_role':'local processing/publication, not new sensor observation',
                 'source_age_at_ingest_ms':(packet.ingest_epoch_s*1000-min(packet.depth_timestamp_ms,packet.rgb_timestamp_ms)
                    if packet.source=='device' and packet.depth_timestamp_ms is not None and
                       packet.rgb_timestamp_ms is not None else None),
                 'time_mapping_verified_for_age':bool(source_deadline is not None),
                 'depth_coordinate_frame':'color_aligned_depth_not_raw_depth_optical',
                 'depth_array_shape_yx':[240,320],'pixel_stride_xy':[2,2],
                 'depth_scale_m':self.depth_scale_m,'color_intrinsics':self.intrinsics,
                 'raw_depth_available':packet.depth_u16 is not None,
                 'observation_valid':bool(current.any()),
                 'filtered_depth_available':bool(self.surface.depth_history),
                 'depth_arrays':'snapshot NPZ raw_depth_m,filtered_depth_m,surface_depth_m; 320x240 sampled color-aligned',
                 'pose_motion_px':motion,'pose_inliers':inliers,
                 'current_points':int(current.sum()),'historical_unknown_points':int(unknown.sum()),
                 'confirmed_interval_points':int(cleared.sum()),'new_clear_events':len(update.clear_events),
                 'blob_format':'little-endian float32 xyz rgb; layer via query parameter',
                 'rgb_version':self.version,'layer_versions':{name:self.version for name in blobs},
                 'process_ms':(time.monotonic()-t0)*1000,
                 'expiry':'historical_replay_only' if packet.source=='replay' else 'current_until_source_deadline_or_stop',
                 'valid_until_output_epoch_s':source_deadline,
                 'metric_pose_available':False}
        result = Output(state, blobs, rgb_jpg, {'current':current.copy(),'historical_unknown':unknown.copy(),
                          'confirmed_interval':cleared.copy(),'raw_depth_m':raw_depth.copy(),
                          'filtered_depth_m':self.surface.last_filtered_depth.copy(),
                          'surface_depth_m':self.surface.surface.copy(),
                          'current_clear_start_m':self.surface.current_clear_start_m.copy(),
                          'current_clear_end_m':self.surface.current_clear_end_m.copy()})
        self.last_output = result
        return result

    def expire(self, reason='source_timeout'):
        self.surface.freeze(reason)
        self.previous_status='FROZEN'
        self.version += 1
        old=self.last_output.status if self.last_output else {}
        state={**old,'version':self.version,'status':'FROZEN','reason':reason,
               'current_points':0,'confirmed_interval_points':0,'new_clear_events':0,
               'observation_valid':False,'rgb_version':self.version,
               'layer_versions':{k:self.version for k in ('current','historical_unknown','confirmed_interval')},
               'expiry':'expired_source_timeout','valid_until_output_epoch_s':None,
               'output_epoch_s':time.time(),
               'output_time_role':'timeout publication, not new sensor observation'}
        empty={'current':b'','historical_unknown':b'','confirmed_interval':b''}
        masks={'current':np.zeros((240,320),bool),'historical_unknown':self.surface.surface>0,
               'confirmed_interval':np.zeros((240,320),bool)}
        result=Output(state,empty,b'',masks)
        self.last_output=result
        return result

    def stop(self, reason='source_ended'):
        self.surface.freeze(reason)
        self.version += 1
        old = self.last_output.status if self.last_output else {}
        state = {**old,'version':self.version,'status':'STOPPED','reason':reason,
                 'current_points':0,'confirmed_interval_points':0,'historical_unknown_points':int((self.surface.surface>0).sum()),
                 'new_clear_events':0,'output_epoch_s':time.time(),
                 'valid_until_output_epoch_s':None,
                 'expiry':'expired_no_new_sensor_observation','rgb_version':self.version,
                 'observation_valid':False,
                 'layer_versions':{k:self.version for k in ('current','historical_unknown','confirmed_interval')}}
        empty = {'current':b'','historical_unknown':b'','confirmed_interval':b''}
        masks = {'current':np.zeros((240,320),bool),'historical_unknown':self.surface.surface>0,
                 'confirmed_interval':np.zeros((240,320),bool)}
        result = Output(state,empty,b'',masks)
        self.last_output=result
        return result
