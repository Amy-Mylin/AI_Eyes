"""教室统一彩深候选会话；候选只表示图像空隙，不签发通行许可。"""

import argparse
import base64
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import sys
import threading
import time
import uuid

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integration'))
from continuous_box import change_metrics, median_depth
from continuous_chairs import visible_pair
from rear_surface import rear_surface
from corridor_evidence import observe_corridor
from recovery_runtime import RecoveryRuntime
from candidate_display import CandidateDisplay
from classroom_audio import ClassroomAudio, VoiceSemantics
from classroom_recovery import RecoveryTrend, RecoveryVotes, reference_quality
from classroom_occlusion_exit import OcclusionExit, largest


DEFAULT_SOURCE = Path('/home/mylin/Desktop/Eyes/spatial_check/results/continuous_box_20261111T135155Z_5521')
DEFAULT_OUT = Path('/home/mylin/Desktop/Eyes/spatial_check/results')
VALID_NS = 500_000_000
PREVIEW_NS = 200_000_000
HEARTBEAT_NS = 5_000_000_000
NARROW_RATIO = .65
NARROW_REQUIRED_FRAMES = 3


_transport = None


def emit(value):
    if _transport is not None:
        _transport.publish(value)
        return
    sys.stdout.write(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')
    sys.stdout.flush()


def input_thread(commands, acknowledge_pings=False):
    for line in sys.stdin:
        try:
            item = json.loads(line)
            if not isinstance(item, dict) or item.get('action') not in ('ping', 'pause', 'resume', 'stop'):
                raise ValueError('控制动作无效')
            item.pop('pongSent', None)
            item.pop('receivedNs', None)
            if acknowledge_pings and item['action'] == 'ping':
                item['receivedNs'] = time.monotonic_ns()
                emit({'kind': 'pong', 'id': item.get('id'), 'boxNs': item['receivedNs']})
                item['pongSent'] = True
            commands.put(item)
        except (ValueError, TypeError):
            commands.put({'action': 'invalid'})
    commands.put({'action': 'eof'})


def median_reference_roi(arrays, roi):
    """中位数逐射线独立，只计算原检测区；区外明确保留未知。"""
    x0, y0, x1, y1 = roi
    baseline = np.full(arrays[0].shape, np.nan, dtype=np.float32)
    baseline[y0:y1, x0:x1] = median_depth(
        [sample[y0:y1, x0:x1] for sample in arrays])
    return baseline


class BoxMonitor:
    """沿用两椅可见对与箱体变化的现有阈值；暂停后整套参考重建。"""

    def __init__(self, session, epoch, *, recovery_mode=False, occlusion_exit_mode=False,
                 pair_far_mm=None):
        if recovery_mode and occlusion_exit_mode:
            raise ValueError('两种恢复试验模式互斥')
        self.display = CandidateDisplay()
        self.session, self.epoch = session, epoch
        self.identity = f'{session}:epoch{epoch}'
        self.buffers = deque(maxlen=10)
        self.buffer_sources = deque(maxlen=10)
        self.pairs = deque(maxlen=10)
        self.baseline = None
        self.pending_reference = None
        self.roi = None
        self.baseline_gap = None
        self.risk_count = self.narrow_count = self.clear_count = 0
        self.blocked = False
        self.warmup = 0
        self.recovery_mode = recovery_mode
        self.occlusion_exit_mode = occlusion_exit_mode
        self.pair_far_mm = pair_far_mm
        self.occlusion = None
        self.pending_seed = None
        self.pending_confirm = []
        self.recovery = None
        self.trend = RecoveryTrend() if recovery_mode else None
        self.had_confirmed_risk = False
        self.reference_quality_summary = None
        self.source_start_ns = None
        self.source_start_origin = None
        self.last_reference_reject = '尚无可核参考帧'
        self.pending_last_seq = self.pending_last_observed_ns = None
        self.last_initial_seq = self.last_initial_observed_ns = None

    def set_source_start(self, started_ns, origin):
        if self.source_start_ns is not None:
            raise ValueError('本轮来源起点不得重设')
        self.source_start_ns, self.source_start_origin = started_ns, origin

    @staticmethod
    def _occlusion_reference_frame(sample, baseline, roi, pair, baseline_gap):
        """初始模型只核当前可见性与新增大近物，不要求远背景精确归位。"""
        if pair is None or not .80 * baseline_gap <= pair['gap_px'] <= 1.25 * baseline_gap:
            return False, '两侧椅对丢失或间隔越出参考范围'
        metrics = change_metrics(sample, baseline, roi)
        if metrics['current_valid_fraction'] < .60:
            return False, '原ROI当前有效深度不足60%'
        if metrics['new_near_fraction'] >= .06:
            return False, '原ROI当前新增近物达到6%'
        x0, y0, x1, y1 = roi
        old, current = baseline[y0:y1, x0:x1], sample[y0:y1, x0:x1]
        near = np.isfinite(old) & (current >= 300) & (current <= 8000) & ((old-current) > 300)
        component = largest(near)[1] / max(metrics['reference_pixels'], 1)
        if component >= .04:
            return False, '原ROI当前近物8连片达到4%'
        return True, '初始对照当前帧质量足够'

    def update(self, raw, scale, seq, observed_ns, *, now_ns=None):
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        if self.source_start_ns is None:
            self.set_source_start(observed_ns, 'epoch_first_observation_offline_limit')
        if self.occlusion_exit_mode and self.baseline is None:
            if (self.last_initial_seq is not None and
                    (seq <= self.last_initial_seq or observed_ns <= self.last_initial_observed_ns)):
                raise ValueError('初始化同帧重读或原观测时间倒退')
            if now_ns >= observed_ns + VALID_NS:
                raise ValueError('初始化原观测已到期')
            self.last_initial_seq, self.last_initial_observed_ns = seq, observed_ns
        mm = raw.astype('float32') * (scale * 1000)
        pair = visible_pair(mm) if self.pair_far_mm is None else visible_pair(mm, far_mm=self.pair_far_mm)
        self.warmup += 1
        if self.baseline is None:
            if self.pending_reference is not None:
                base, roi, gap, clears = self.pending_reference
                if self.occlusion_exit_mode:
                    fresh = (seq == self.pending_last_seq + 1
                             and self.pending_last_observed_ns < observed_ns
                             < self.pending_last_observed_ns + VALID_NS
                             and now_ns < observed_ns + VALID_NS)
                    clean, reason = (self._occlusion_reference_frame(mm, base, roi, pair, gap)
                                     if fresh else (False, '独立确认帧断序、倒退或过期'))
                    self.last_reference_reject = reason
                else:
                    metrics = change_metrics(mm, base, roi)
                    clean = (pair is not None
                             and .80 * gap <= pair['gap_px'] <= 1.25 * gap
                             and metrics['current_valid_fraction'] >= .60
                             and metrics['reference_return_fraction'] >= .75
                             and metrics['new_near_fraction'] < .04)
                if clean:
                    clears += 1
                    if self.occlusion_exit_mode:
                        self.pending_last_seq, self.pending_last_observed_ns = seq, observed_ns
                    if self.recovery_mode:
                        self.pending_confirm.append({'mm': mm.copy(), 'id': {
                            'seq': seq, 'epoch': self.identity, 'observed_ns': observed_ns,
                            'deadline_ns': observed_ns + VALID_NS}})
                    if clears >= 5:
                        self.baseline, self.roi, self.baseline_gap = base, roi, gap
                        self.pending_reference = None
                        if self.occlusion_exit_mode:
                            self.occlusion = OcclusionExit(base, roi, self.session, self.epoch)
                        if self.recovery_mode:
                            quality = reference_quality(base, roi, self.pending_seed,
                                                        self.pending_confirm)
                            self.recovery = RecoveryVotes(base, roi, quality)
                            self.reference_quality_summary = {key: value for key, value in quality.items()
                                                              if key != 'mask'}
                    else:
                        self.pending_reference = (base, roi, gap, clears)
                else:
                    self.pending_reference = None
                    self.pending_last_seq = self.pending_last_observed_ns = None
                    self.pending_seed = None
                    self.pending_confirm = []
            if self.warmup > (30 if self.occlusion_exit_mode else 6) and pair and pair['gap_px'] >= 20:
                self.buffers.append(mm)
                self.pairs.append(pair)
                if self.recovery_mode:
                    self.buffer_sources.append({'mm': mm.copy(), 'id': {
                        'seq': seq, 'epoch': self.identity, 'observed_ns': observed_ns,
                        'deadline_ns': observed_ns + VALID_NS}})
            else:
                self.buffers.clear()
                self.pairs.clear()
                self.buffer_sources.clear()
                if self.occlusion_exit_mode:
                    self.last_reference_reject = ('预热未满30个原始新帧' if self.warmup <= 30
                                                  else '两侧椅对缺失或间隔不足20像素')
            if self.baseline is None and self.pending_reference is None and len(self.buffers) == 10 and np.ptp([p['gap_px'] for p in self.pairs]) <= max(
                    8, .2 * np.median([p['gap_px'] for p in self.pairs])):
                span = self.pairs[-1]['span_px']
                roi = [span[0] + 3, max(250, min(span[1] - 15, 315)), span[2] - 3, 465]
                base = (median_reference_roi(self.buffers, roi) if self.occlusion_exit_mode
                        else median_depth(self.buffers))
                x0, y0, x1, y1 = roi
                fraction = float(np.isfinite(base[y0:y1, x0:x1]).mean()) if x1 > x0 else 0
                # 仅建参考时核最近5帧确实回到窗口中位深度；漂移窗口继续滚动，不冻结早期假参考。
                if self.occlusion_exit_mode:
                    recent = [self._occlusion_reference_frame(sample, base, roi, item,
                              float(np.median([p['gap_px'] for p in self.pairs])))
                              for sample, item in list(zip(self.buffers, self.pairs))[-5:]]
                    stable_depth = x1 - x0 >= 12 and fraction >= .35 and all(ok for ok, _ in recent)
                    self.last_reference_reject = (recent[-1][1] if stable_depth else
                        next((reason for ok, reason in recent if not ok),
                             '原ROI中位参考支持不足35%或宽度不足12像素'))
                else:
                    stable_depth = x1 - x0 >= 12 and fraction >= .35 and all(
                        (metrics := change_metrics(sample, base, roi))['current_valid_fraction'] >= .60
                        and metrics['reference_return_fraction'] >= .75
                        and metrics['new_near_fraction'] < .04
                        for sample in list(self.buffers)[-5:])
                if stable_depth:
                    self.pending_reference = (base, roi,
                                              float(np.median([p['gap_px'] for p in self.pairs])), 0)
                    if self.recovery_mode:
                        self.pending_seed = list(self.buffer_sources)
                        self.pending_confirm = []
                    if self.occlusion_exit_mode:
                        self.pending_last_seq, self.pending_last_observed_ns = seq, observed_ns
            elif self.occlusion_exit_mode and len(self.buffers) == 10 and self.pending_reference is None:
                self.last_reference_reject = '十帧椅对间隔波动超过原稳定门'
            if (self.occlusion_exit_mode and self.baseline is None
                    and now_ns - self.source_start_ns >= 15_000_000_000):
                raise TimeoutError(f'启流后15秒未建立初始对照：{self.last_reference_reject}')
            row = {'state': 'calibrating', 'text': '正在建立可见空隙参考',
                   'candidate': None, 'pair': pair, 'metrics': None}
            if self.recovery_mode:
                row['reference_quality'] = self.reference_quality_summary
            if self.occlusion_exit_mode:
                row['reference_start_origin'] = self.source_start_origin
                row['reference_reject_reason'] = self.last_reference_reject if self.baseline is None else None
            return row
        metrics = change_metrics(mm, self.baseline, self.roi)
        near = metrics['new_near_fraction']
        matches = bool(pair and .80 * self.baseline_gap <= pair['gap_px'] <= 1.25 * self.baseline_gap)
        uncertain = near >= .06 or metrics['current_valid_fraction'] < .60 or pair is None
        self.risk_count = self.risk_count + 1 if near >= .12 else 0
        self.narrow_count = (self.narrow_count + 1 if pair and
                             pair['gap_px'] <= NARROW_RATIO * self.baseline_gap else 0)
        recovery_metrics = None
        recovery_trend = None
        occlusion_exit = None
        current_risk = self.risk_count >= 3 or self.narrow_count >= NARROW_REQUIRED_FRAMES
        if current_risk:
            self.had_confirmed_risk = True
        if self.recovery_mode:
            recovery_metrics = self.recovery.update(mm, seq=seq, epoch=self.identity,
                observed_ns=observed_ns, now_ns=now_ns, raw_metrics=metrics, pair=pair,
                blocked=current_risk)
            recovery_trend = self.trend.update(recovery_metrics, observed_ns=observed_ns,
                now_ns=now_ns, raw_metrics=metrics, pair_matches=matches,
                current_risk=current_risk, had_confirmed_risk=self.had_confirmed_risk)
            # 趋势计数是恢复模式唯一权威；源断续后的新票必须从1重新计。
            self.clear_count = recovery_trend['qualified_count']
        elif self.occlusion_exit_mode:
            occlusion_exit = self.occlusion.update(mm, seq=seq, observed_ns=observed_ns,
                now_ns=now_ns, raw_metrics=metrics, pair=pair,
                baseline_gap_px=self.baseline_gap)
            self.clear_count = occlusion_exit['b_count']
        else:
            clean = near < .04 and metrics['reference_return_fraction'] >= .75 and matches
            self.clear_count = self.clear_count + 1 if clean else 0
        if current_risk:
            self.blocked = True
        if self.blocked and self.clear_count >= 5:
            self.blocked = False
        current_deadline = observed_ns + VALID_NS
        candidate_deadline = (min(current_deadline, recovery_trend['held_deadline_ns'])
                              if recovery_trend is not None and recovery_trend['held_deadline_ns'] is not None
                              else current_deadline)
        visible = self.display.update(session=self.identity, frame=seq, observed_ns=observed_ns,
                                      now_ns=now_ns, raw_state='uncertain' if uncertain or self.blocked else 'clear',
                                      confirmed_clear=self.clear_count >= 5,
                                      span=pair['span_px'] if pair else None,
                                      max_age_ns=max(1, candidate_deadline - observed_ns))
        decision_deadline = candidate_deadline if visible['visible'] else current_deadline
        if self.blocked:
            state = 'blocked'
            if not current_risk:
                text = '先停一下，等待重新确认'
            else:
                text = ('前方可见空隙变窄，先停一下' if self.narrow_count >= NARROW_REQUIRED_FRAMES and self.risk_count < 3
                        else '前方可见空隙出现新遮挡，先停一下')
        elif visible['visible']:
            state, text = 'candidate', '可见空隙候选，通路待确认'
        else:
            state, text = 'unknown', '可见空隙待确认'
        row = {'state': state, 'text': text, 'candidate': visible['candidate'],
               'pair': pair, 'metrics': metrics}
        if self.blocked and not current_risk:
            gap_reason = 'held'
        elif current_risk and self.risk_count >= 3:
            gap_reason = 'occlusion'
        elif current_risk and self.narrow_count >= NARROW_REQUIRED_FRAMES:
            gap_reason = 'narrow'
        elif self.narrow_count > 0:
            gap_reason = 'pending'
        else:
            gap_reason = 'observing'
        row['gap_evidence'] = {
            'sourceRef': f'{self.identity}:{seq}',
            'span': pair['span_px'] if pair else None,
            'baselinePx': float(self.baseline_gap),
            'currentPx': float(pair['gap_px']) if pair else None,
            'narrowFrames': self.narrow_count,
            'newNearFraction': float(near),
            'nearFrames': self.risk_count,
            'reason': gap_reason,
            'thresholdRatio': NARROW_RATIO,
            'requiredFrames': NARROW_REQUIRED_FRAMES,
        }
        if self.recovery_mode:
            row['recovery_metrics'] = recovery_metrics
            row['recovery_trend'] = recovery_trend
            row['decision_deadline_ns'] = decision_deadline
        if self.occlusion_exit_mode:
            row['occlusion_exit'] = occlusion_exit
        return row


def preview(raw, color_bgr):
    depth_8 = cv2.convertScaleAbs(raw, alpha=255 / 4000)
    depth_bgr = cv2.applyColorMap(depth_8, cv2.COLORMAP_TURBO)
    depth_bgr[(raw == 0) | (raw == 65535)] = 0
    ok1, color = cv2.imencode('.jpg', color_bgr, [cv2.IMWRITE_JPEG_QUALITY, 72])
    ok2, depth = cv2.imencode('.jpg', depth_bgr, [cv2.IMWRITE_JPEG_QUALITY, 72])
    if not ok1 or not ok2:
        raise IOError('彩深预览编码失败')
    return base64.b64encode(color).decode('ascii'), base64.b64encode(depth).decode('ascii')


def latest_live_frames(pipe):
    """只处理已排空队列后的最新组，避免计算变慢时逐个消费积压旧图。"""
    group=pipe.poll_for_frames()
    if not group:
        return group,0
    for discarded in range(16):
        newer=pipe.poll_for_frames()
        if not newer:
            return group,discarded
        group=newer
    # 未排空时本轮不发布；下一轮继续排空，断流看门狗仍按原规则生效。
    return None,17


class Session:
    def __init__(self, args):
        self.args = args
        self.mode = args.mode
        self.session = 'classroom_' + args.mode + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:4]
        self.out = args.out_root / self.session
        self.out.mkdir(parents=True, exist_ok=False)
        self.log = (self.out / 'events.jsonl').open('x', encoding='utf-8')
        self.commands = queue.Queue()
        threading.Thread(target=input_thread, args=(self.commands, True), daemon=True).start()
        self.state = 'starting'
        self.epoch = 1
        self.seq = 0
        self.last_ping = time.monotonic_ns()
        self.last_preview = 0
        self.last_display_state = None
        self.pipe = None
        self.scale = None
        self.source_meta = None
        self.depth_intrinsics = None
        self.capture_boot_id = None
        self.corridor_profile = None
        if getattr(args, 'corridor_profile', None):
            self.corridor_profile = json.loads(args.corridor_profile.read_text(encoding='utf-8'))
        self.observation_recovery = bool(getattr(args, 'observation_recovery', False))
        if self.observation_recovery:
            self.corridor_profile = None  # 新视角只报本帧镜头相对事实，不使用旧机位地面图。
        self.recovery_runtime = None
        self.near_ground_profile = None
        if getattr(args, 'near_ground_profile', None):
            self.near_ground_profile = json.loads(args.near_ground_profile.read_text(encoding='utf-8-sig'))
        self.last_depth_sdk = None
        self.pair_far_mm = (self.corridor_profile.get('pair_depth_far_mm')
                            if self.corridor_profile else None)
        self.last_live_frame_ns = None
        self.last_live_poll_ns = None
        self.discard_after_poll_gap = False
        self.monitor = BoxMonitor(self.session, self.epoch,
                                  recovery_mode=args.recovery_votes,
                                  occlusion_exit_mode=args.occlusion_exit_trial,
                                  pair_far_mm=self.pair_far_mm)
        self.replay_rows = None
        self.replay_pos = 0
        self.replay_calibration = 0
        self.replay_previous_original_ns = None
        self.replay_target_ns = None
        self.replay_pending = False
        self.original_session = None
        self.started_ns = time.monotonic_ns()
        self.audio = None
        self.voice = None
        self.audio_events = queue.Queue()

    def record(self, value):
        self.log.write(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')
        self.log.flush()

    def status(self, state, message):
        self.state = state
        row = {'kind': 'status', 'session': self.session, 'mode': self.mode,
               'state': state, 'message': message}
        self.record({**row, 'boxNs': time.monotonic_ns()})
        emit(row)

    def close_source(self):
        try:
            if getattr(self, 'recovery_runtime', None):
                runtime,self.recovery_runtime=self.recovery_runtime,None
                runtime.close()
        finally:
            if self.pipe is not None:
                pipe,self.pipe = self.pipe,None
                pipe.stop()

    def drain_audio(self):
        completed = []
        while True:
            try:
                row = self.audio_events.get_nowait()
            except queue.Empty:
                break
            self.record(row)
            emit(row)
            if getattr(self, 'recovery_runtime', None):
                self.recovery_runtime.audio_event(row)
            if self.voice is not None:
                self.voice.audio_event(row)
            completed.append(row)
        return completed

    def finish_audio(self, phrase):
        if self.audio is None or self.audio.config is None:
            return
        until = time.monotonic() + 1.8
        while time.monotonic() < until:
            if any(row['phrase'] == phrase and row['state'] in ('completed', 'cancelled', 'error')
                   for row in self.drain_audio()):
                return
            time.sleep(.01)

    def audio_observation(self, row, observed_ns, deadline_ns):
        if getattr(self, 'observation_recovery', False):
            return
        if self.voice is not None:
            self.voice.observe(state=row['state'], text=row['text'], epoch=self.epoch,
                               seq=self.seq, observed_ns=observed_ns,
                               now_ns=time.monotonic_ns(), deadline_ns=deadline_ns,
                               source_deadline_ns=observed_ns + VALID_NS,
                               recovery_trend=row.get('recovery_trend'),
                               occlusion_event=row.get('occlusion_exit'),
                               gap_evidence=row.get('gap_evidence'))

    def open_live(self):
        import pyrealsense2 as rs
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device('045322072127')
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 15)
        profile = pipe.start(cfg)
        self.pipe = pipe
        self.last_live_frame_ns = time.monotonic_ns()
        self.last_live_poll_ns = self.last_live_frame_ns
        self.discard_after_poll_gap = False
        self.monitor.set_source_start(self.last_live_frame_ns, 'live_pipe_start')
        self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
        from capture import intrinsics_record
        self.source_meta = {'depthScaleM': self.scale, 'depthSerial': '045322072127',
                            'depthIntrinsics': intrinsics_record(profile.get_stream(rs.stream.depth)),
                            'colorIntrinsics': intrinsics_record(profile.get_stream(rs.stream.color))}
        self.depth_intrinsics = self.source_meta['depthIntrinsics']
        from capture import boot_id
        self.capture_boot_id = boot_id()
        self.last_depth_sdk = None
        if self.observation_recovery:
            self.recovery_runtime = RecoveryRuntime(sensor=profile.get_device().first_depth_sensor(),
                rs=rs,intrinsics=self.depth_intrinsics,scale=self.scale,session=self.session,
                epoch=self.epoch,record=self.record,player=self.audio,
                ground_profile=self.near_ground_profile)
            if self.near_ground_profile is not None:
                self.record({'kind':'near_ground_profile','session':self.session,
                             'sourceEpoch':self.epoch,'profile':self.near_ground_profile})

    def open_replay(self):
        src = self.args.replay_source
        report = json.loads((src / 'result.json').read_text(encoding='utf-8'))
        self.original_session = report['session']
        ranges = []
        for part in self.args.replay_ranges.split(','):
            start, end = (int(value) for value in part.split(':'))
            if start < 0 or end < start:
                raise ValueError('回放片段范围无效')
            ranges.extend(range(start, end + 1))
        self.replay_rows = []
        for i in sorted(set(ranges)):
            if i >= len(report['frames']):
                continue
            depth = src / f'{i:04d}.png'
            color = src / f'{i:04d}.jpg'
            if not depth.is_file():
                depth = src / 'depth' / f'{i:04d}.png'
            if not color.is_file():
                color = src / 'rgb' / f'{i:04d}.jpg'
            if depth.is_file() and color.is_file():
                self.replay_rows.append((i, report['frames'][i], depth, color))
        if not self.replay_rows:
            raise ValueError('回放没有成对原彩深文件')
        self.scale = report['depth_scale_m']
        self.record({'kind': 'source', 'session': self.session, 'sourceEpoch': self.epoch,
                     'evidence': 'historical_file_replay', 'originalSession': report['session'],
                     'savedPairs': len(self.replay_rows), 'sourcePath': str(src),
                     'requestedRanges': self.args.replay_ranges})

    def handle_commands(self):
        while True:
            try:
                item = self.commands.get_nowait()
            except queue.Empty:
                break
            action = item['action']
            self.record({'kind': 'control', 'action': action, 'id': item.get('id'), 'boxNs': time.monotonic_ns()})
            if action == 'ping':
                self.last_ping = item.get('receivedNs', time.monotonic_ns())
                if not item.get('pongSent'):
                    emit({'kind': 'pong', 'id': item.get('id'), 'boxNs': self.last_ping})
            elif action in ('stop', 'eof'):
                if self.audio is not None:
                    self.audio.cancel('本轮结束或断连')
                self.close_source()
                if self.audio is not None:
                    if action == 'stop':
                        self.audio.request('ended', self.epoch, self.seq)
                        self.finish_audio('ended')
                self.status('ended', '用户结束' if action == 'stop' else '控制连接断开')
                return False
            elif action == 'pause' and self.state not in ('paused', 'ended', 'error'):
                if self.audio is not None:
                    self.audio.cancel('用户暂停')
                self.close_source()
                self.monitor.display.withdraw('用户暂停')
                if self.audio is not None:
                    self.audio.request('paused', self.epoch, self.seq)
                self.status('paused', '已暂停，旧候选已撤销')
            elif action == 'resume' and self.state == 'paused':
                if self.audio is not None:
                    self.audio.cancel('继续后旧epoch撤销')
                self.epoch += 1
                self.monitor = BoxMonitor(self.session, self.epoch,
                                          recovery_mode=self.args.recovery_votes,
                                          occlusion_exit_mode=self.args.occlusion_exit_trial,
                                          pair_far_mm=getattr(self, 'pair_far_mm', None))
                if self.audio is not None:
                    self.voice = VoiceSemantics(self.audio, self.epoch)
                self.replay_calibration = 0
                self.replay_previous_original_ns = self.replay_target_ns = None
                self.replay_pending = False
                self.status('calibrating', '继续后重新建立参考')
                if self.audio is not None:
                    self.audio.request('resumed', self.epoch, self.seq)
                if self.mode == 'live':
                    self.open_live()
            elif action == 'invalid':
                self.record({'kind': 'rejected_control', 'reason': 'invalid_action'})
        return True

    def frame(self, raw, color_bgr, observed_ns, original, row):
        emitted_ns = time.monotonic_ns()
        valid_until = min(observed_ns + VALID_NS,
                          row.get('decision_deadline_ns', observed_ns + VALID_NS))
        candidate = row['candidate']
        if emitted_ns >= valid_until:
            candidate = None
            self.monitor.display.withdraw('发布前观察过期')
        record = {'kind': 'observation', 'session': self.session, 'seq': self.seq,
                  'sourceEpoch': self.epoch, 'mode': self.mode, 'observedNs': observed_ns,
                  'emittedNs': emitted_ns, 'validUntilNs': valid_until,
                  'original': original, 'state': row['state'], 'text': row['text'],
                  'candidate': candidate, 'pair': row.get('pair'), 'metrics': row.get('metrics'),
                  'recoveryMetrics': row.get('recovery_metrics'),
                  'recoveryTrend': row.get('recovery_trend'),
                  'occlusionExit': row.get('occlusion_exit'),
                  'movementPermission': False}
        if 'gap_evidence' in row and emitted_ns < valid_until:
            record['gapEvidence'] = row['gap_evidence']
        if 'observationRecovery' in row and emitted_ns < valid_until:
            record['observationRecovery'] = row['observationRecovery']
        if emitted_ns < valid_until and self.scale is not None:
            record['rearSurface'] = rear_surface(raw, self.scale, f'{self.session}:epoch{self.epoch}:{self.seq}')
        self.record(record)
        self.audio_observation(row, observed_ns, valid_until)
        # 状态或风险立即送；普通预览至多5Hz，丢弃仅影响展示，不丢本地逐帧记录。
        send = row['state'] != self.last_display_state or emitted_ns - self.last_preview >= PREVIEW_NS
        self.last_display_state = row['state']
        if not send or emitted_ns >= valid_until:
            return
        corridor = row.get('corridor_evidence')
        if (self.mode == 'live' and row['state'] != 'calibrating'
                and getattr(self, 'corridor_profile', None)
                and getattr(self, 'depth_intrinsics', None)):
            corridor = observe_corridor(None, self.scale, self.depth_intrinsics,
                f'{self.session}:epoch{self.epoch}:{self.seq}', self.corridor_profile,
                depth_path=self.out / f'{self.seq:06d}.png',
                frame_context={'evaluation_mode': 'live', 'observed_ns': observed_ns,
                    'boot_id': self.capture_boot_id, 'session_id': self.session})
            self.record({'kind': 'corridor_observation', 'session': self.session,
                         'sourceEpoch': self.epoch, 'seq': self.seq, 'observedNs': observed_ns,
                         'validUntilNs': valid_until, 'evidence': corridor})
        color, depth = preview(raw, color_bgr)
        sent = time.monotonic_ns()
        if sent >= valid_until:
            return
        display = {'kind': 'frame', 'session': self.session, 'seq': self.seq,
                   'mode': self.mode, 'sourceEpoch': self.epoch, 'observedNs': observed_ns,
                   'emittedNs': sent, 'validUntilNs': valid_until, 'original': original,
                   'color': color, 'depth': depth, 'width': 640, 'height': 480,
                   'candidate': ({'span': candidate['image_span'], 'sourceRef': candidate['source_ref']}
                                 if candidate else None), 'text': row['text'], 'state': row['state'],
                   'recordDir': str(self.out)}
        if 'gapEvidence' in record:
            display['gapEvidence'] = record['gapEvidence']
        if 'rearSurface' in record:
            display['rearSurface'] = record['rearSurface']
        if 'observationRecovery' in record:
            display['observationRecovery'] = record['observationRecovery']
        if corridor is not None:
            display['corridorEvidence'] = corridor
        emit(display)
        # 空间检查已占用本次采样时间，按计算起点计节拍，避免额外等待一个周期。
        self.last_preview = emitted_ns if corridor is not None and self.mode == 'live' else sent

    def next_live(self):
        import pyrealsense2 as rs
        poll_ns=time.monotonic_ns()
        previous_poll=getattr(self,'last_live_poll_ns',None)
        after_gap=(getattr(self,'discard_after_poll_gap',False)
                   or previous_poll is not None and poll_ns-previous_poll>=VALID_NS)
        self.discard_after_poll_gap=after_gap
        self.last_live_poll_ns=poll_ns
        group,discarded = latest_live_frames(self.pipe)
        if discarded:
            self.record({'kind':'source_drop','session':self.session,'sourceEpoch':self.epoch,
                         'droppedGroups':discarded,'reason':'仅处理队列最新彩深组'})
            if group is None:
                self.discard_after_poll_gap=True
        if group and after_gap:
            # 长停顿后的残留组不能重新打接收时间当成新取像；等下一独立SDK组。
            dep=group.get_depth_frame()
            if dep:
                number=dep.get_frame_number()
                self.last_depth_sdk=max(getattr(self,'last_depth_sdk',None) or -1,number)
            self.record({'kind':'source_drop','session':self.session,'sourceEpoch':self.epoch,
                         'droppedGroups':1,'reason':'主循环长停顿后撤销残留组，等待独立新帧'})
            self.discard_after_poll_gap=False
            return
        if not group and not discarded:
            self.discard_after_poll_gap=False
        if not group:
            if time.monotonic_ns() - self.last_live_frame_ns >= 2_500_000_000:
                raise TimeoutError('彩深来源连续2.5秒无同步帧')
            time.sleep(.015)
            return
        received = time.monotonic_ns()
        dep, rgb = group.get_depth_frame(), group.get_color_frame()
        if not dep or not rgb:
            if received - self.last_live_frame_ns >= 2_500_000_000:
                raise TimeoutError('彩深来源连续2.5秒未形成完整新帧')
            return
        if getattr(self, 'observation_recovery', False):
            if self.last_depth_sdk is not None and dep.get_frame_number() <= self.last_depth_sdk:
                if received - self.last_live_frame_ns >= 2_500_000_000:
                    raise TimeoutError('深度来源连续2.5秒无新帧')
                return
            self.last_depth_sdk = dep.get_frame_number()
        self.last_live_frame_ns = received
        raw = np.asanyarray(dep.get_data()).copy()
        color = cv2.cvtColor(np.asanyarray(rgb.get_data()), cv2.COLOR_RGB2BGR)
        self.seq += 1
        if (getattr(self, 'recovery_runtime', None)
                and self.recovery_runtime.view_state['moving']):
            row={'state':'unknown','text':'视角变化中，正在重新观察','candidate':None}
        else:
            row = self.monitor.update(raw, self.scale, self.seq, received)
        tag = f'{self.seq:06d}'
        if not cv2.imwrite(str(self.out / (tag + '.png')), raw, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise IOError('原始Z16保存失败')
        if not cv2.imwrite(str(self.out / (tag + '.jpg')), color, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            raise IOError('原始RGB保存失败')
        original = {'depthFrame': dep.get_frame_number(), 'colorFrame': rgb.get_frame_number(),
                    'depthTimestampMs': dep.get_timestamp(), 'colorTimestampMs': rgb.get_timestamp(),
                    'depthClock': str(dep.get_frame_timestamp_domain()),
                    'colorClock': str(rgb.get_frame_timestamp_domain())}
        if self.source_meta is not None:
            self.record({'kind': 'source', 'session': self.session, 'sourceEpoch': self.epoch,
                         **self.source_meta, 'depthClock': original['depthClock'],
                         'colorClock': original['colorClock'], 'firstDepthFrame': original['depthFrame'],
                         'firstColorFrame': original['colorFrame']})
            self.source_meta = None
        if getattr(self, 'recovery_runtime', None):
            recovery = self.recovery_runtime.observe(raw, color, row, seq=self.seq,
                observed_ns=received, sdk_frame=dep.get_frame_number())
            row['observationRecovery'] = recovery
            self.record({'kind':'observation_recovery','session':self.session,'sourceEpoch':self.epoch,
                'seq':self.seq,'observedNs':received,'recovery':recovery})
            if recovery.get('cue'):
                row['text'] = recovery['cue']
            elif row['state'] != 'blocked':
                row['text'] = ('脚前地面待补看，当前局部测距可用' if recovery['localFacts']
                               else '正在补充观察，通路仍待确认')
            if self.recovery_runtime.view_changed:
                self.monitor = BoxMonitor(self.session,self.epoch,pair_far_mm=self.pair_far_mm)
                self.recovery_runtime.view_changed = False
        self.frame(raw, color, received, original, row)
        if self.state == 'calibrating':
            if self.observation_recovery and self.seq >= 3:
                self.status('running', '主动观察已启动，通路待确认')
            elif self.monitor.baseline is not None:
                self.status('running', '可见空隙参考已建立')

    def next_replay(self):
        if self.replay_pos >= len(self.replay_rows):
            self.status('ended', '已存原图回放结束')
            return False
        index, original, depth_path, color_path = self.replay_rows[self.replay_pos]
        source_ns = original['received_ns']
        now = time.monotonic_ns()
        if not self.replay_pending:
            if self.replay_previous_original_ns is None:
                self.replay_target_ns = now
            else:
                delta = source_ns - self.replay_previous_original_ns
                if delta < 0:
                    raise ValueError('原记录时间倒退')
                if delta > 1_000_000_000:
                    self.record({'kind': 'fast_forward', 'fromFrameIndex': self.replay_rows[self.replay_pos-1][0],
                                 'toFrameIndex': index, 'skippedOriginalNs': delta, 'boxNs': now})
                    if self.audio is not None:
                        self.audio.cancel('回放跳段，旧观察撤销', reset_segment=True)
                        self.voice = VoiceSemantics(self.audio, self.epoch)
                    self.replay_calibration = 0
                    # 新片段单独锚定当前播放时钟；片段内不因计算迟到续期。
                    self.replay_target_ns = now + 67_000_000
                else:
                    self.replay_target_ns += delta
            self.replay_pending = True
        if now < self.replay_target_ns:
            time.sleep(min((self.replay_target_ns - now) / 1e9, .02))
            return True
        self.replay_previous_original_ns = source_ns
        self.replay_pending = False
        self.replay_pos += 1
        raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        color = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
        if raw is None or raw.dtype != np.uint16 or color is None or raw.shape != (480, 640) or color.shape[:2] != (480, 640):
            raise ValueError('回放原始彩深帧缺失或格式不符')
        self.seq += 1
        self.replay_calibration += 1
        candidate = original.get('candidate', {}).get('candidate') if isinstance(original.get('candidate'), dict) else None
        if self.replay_calibration <= 10:
            candidate = None
        if candidate and candidate.get('image_span'):
            candidate = {'image_span': candidate['image_span'],
                         'source_ref': f'{self.session}:epoch{self.epoch}:{self.seq}'}
        else:
            candidate = None
        state = 'calibrating' if self.replay_calibration <= 10 else ('candidate' if candidate else original.get('state', 'unknown'))
        row = {'state': state, 'text': ('正在建立可见空隙参考' if state == 'calibrating' else
                                      '可见空隙候选，通路待确认' if state == 'candidate' else
                                      '前方可见空隙出现新遮挡，先停一下' if state == '新增遮挡' else '可见空隙待确认'),
               'candidate': candidate, 'pair': original.get('pair'), 'metrics': None}
        self.frame(raw, color, self.replay_target_ns,
                   {'frameIndex': index, 'receivedNs': source_ns,
                    'session': self.original_session}, row)
        if self.state == 'calibrating' and self.replay_calibration > 10:
            self.status('running', '历史原图播放中；候选非现场许可')
        return True

    def run(self):
        self.status('starting', '会话启动')
        try:
            self.audio = ClassroomAudio(session=self.session, mode=self.mode,
                                        config=self.args.audio_config, emit=self.audio_events.put,
                                        replay_audio=self.args.allow_replay_audio_test)
            self.voice = VoiceSemantics(self.audio, self.epoch)
            if self.mode == 'replay':
                self.open_replay()
            else:
                self.open_live()
            self.status('calibrating', '正在建立可见空隙参考')
            self.audio.request('started', self.epoch, self.seq)
            while True:
                if _transport is not None:
                    _transport.check_error()
                self.drain_audio()
                self.audio.expire(time.monotonic_ns())
                if self.state != 'paused':
                    self.voice.tick(time.monotonic_ns())
                if not self.handle_commands():
                    break
                if time.monotonic_ns() - self.last_ping >= HEARTBEAT_NS:
                    self.audio.cancel('控制心跳超时')
                    self.close_source()
                    self.status('ended', '控制心跳超时，已释放来源')
                    break
                if self.args.max_seconds and (time.monotonic_ns() - self.started_ns) >= self.args.max_seconds * 1e9:
                    self.audio.cancel('测试时长到期')
                    self.close_source()
                    self.status('ended', '显式测试时长到期')
                    break
                if self.state == 'paused':
                    time.sleep(.02)
                    continue
                if self.mode == 'live':
                    self.next_live()
                elif not self.next_replay():
                    break
        except BaseException as error:
            if self.audio is not None:
                self.audio.cancel('来源失败')
            self.close_source()
            self.monitor.display.withdraw('来源失败')
            self.status('error', str(error))
            print(f'{type(error).__name__}: {error}', file=sys.stderr, flush=True)
        finally:
            try:
                self.close_source()
            except Exception as cleanup_error:
                self.status('error', '来源清理失败: ' + str(cleanup_error))
                self.record({'kind':'cleanup_error','message':str(cleanup_error)})
            if self.audio is not None:
                self.audio.close()
                self.drain_audio()
            self.record({'kind': 'end', 'session': self.session, 'reason': self.state,
                         'boxNs': time.monotonic_ns()})
            self.log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('live', 'replay'), required=True)
    parser.add_argument('--start', action='store_true', help='仅页面明确开始时传入；未传不打开设备/文件')
    parser.add_argument('--out-root', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--replay-source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--replay-ranges', default='0:40,936:995,2490:2554',
                        help='原记录闭区间；跳过其他等待但保留原索引与时间')
    parser.add_argument('--max-seconds', type=float, default=None, help='只供显式短测，正式演示无默认上限')
    parser.add_argument('--audio-config', type=Path, help='显式有限WAV配置；默认静音')
    parser.add_argument('--corridor-profile', type=Path, help='固定机位候选空间档案，仅展示观察依据')
    parser.add_argument('--near-ground-profile', type=Path, help='显式固定支架近地试验参数；不授予通行许可')
    parser.add_argument('--observation-recovery',action='store_true',help='启用主动补测与具体补看提示')
    parser.add_argument('--allow-replay-audio-test', action='store_true',
                        help='仅显式历史回放声音测试；回放默认静音')
    parser.add_argument('--recovery-votes', action='store_true',
                        help='仅显式恢复票回放；默认live判断与发布不改变')
    parser.add_argument('--occlusion-exit-trial', action='store_true',
                        help='仅显式固定教室已见遮挡退出试验；默认live仍不启')
    args = parser.parse_args()
    if args.recovery_votes and args.occlusion_exit_trial:
        parser.error('两种恢复试验模式互斥')
    if args.observation_recovery and (args.mode != 'live' or args.occlusion_exit_trial or args.recovery_votes):
        parser.error('主动观察模式使用独立本帧来源，不与旧机位恢复票试验混用')
    if args.near_ground_profile and not args.observation_recovery:
        parser.error('近地试验参数仅用于主动观察模式')
    if not args.start:
        print('就绪；页面开始时传 --start。', file=sys.stderr)
        return
    from classroom_transport import ClassroomTransport
    global _transport
    _transport = ClassroomTransport()
    try:
        Session(args).run()
    finally:
        if not _transport.close(timeout=1.0):
            print('观察输出未能及时排空，本轮已停止', file=sys.stderr, flush=True)
        _transport = None


if __name__ == '__main__':
    main()
