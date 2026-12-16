"""佩戴短验的当前中央近表面停步入口；不生成通行许可。"""

import time

from producer import CandidateObstacleRuntime


class _NoLocalAudio:
    def audio_event(self, _row):
        pass

    def close(self):
        pass


class WearableStopRuntime(CandidateObstacleRuntime):
    def __init__(self, front, *, source, scale, epoch):
        super().__init__(_NoLocalAudio(), source, epoch)
        self.front = front
        self.scale = scale
        self.view_state = {'moving': False, 'changed': False}
        self.view_changed = False
        self.blocked_run = 0
        self.last_blocked = None

    def observe(self, raw, color, row, *, seq, observed_ns, sdk_frame):
        with self.source.lock:
            self.pending_audio_events.clear()  # 完播记忆已在 source 中锁定。
        now_ns = time.monotonic_ns()
        fact = self.front.observe(raw, self.scale, session=self.source.session,
            epoch=self.epoch, seq=seq, sdk_frame=sdk_frame,
            observed_ns=observed_ns, now_ns=now_ns)
        row['front_surface'] = fact
        row['candidate'] = None
        row['gap_evidence'] = None
        status = fact['status']
        previous = self.last_blocked
        if status == 'blocked':
            contiguous = (previous is not None and seq == previous[0] + 1
                          and sdk_frame > previous[1]
                          and 0 < observed_ns - previous[2] < self.front.MAX_AGE_NS)
            self.blocked_run = self.blocked_run + 1 if contiguous else 1
            self.last_blocked = (seq, sdk_frame, observed_ns)
        else:
            self.blocked_run = 0
            self.last_blocked = None
        # 只收敛首次开口，抑制视野边缘一两帧的短促起声；不延长原始风险期限。
        fact['dispatchObservations'] = self.blocked_run
        fact['dispatchReady'] = self.blocked_run >= 3
        if status == 'blocked':
            row.update(state='blocked', text='前方近处有障碍，请停下。')
            if fact['dispatchReady']:
                self.source.bind_frame(row, self.epoch, seq, observed_ns)
                try:
                    self.source.request('front_surface', self.epoch, seq, fact['deadlineNs'])
                finally:
                    self.source.clear_frame()
        elif status == 'clear' and fact.get('clearConfirmed') is True:
            row.update(state='unknown', text='当前近表面已离开，通路仍待确认')
            with self.source.lock:
                self.source.completed_independent.pop('front_surface', None)
            with self.source.lock:
                active = self.source.active_key
            if active is not None and active[0] == 'front_surface':
                self.source.cancel('当前远背景连续确认近表面已离开')
        else:
            row.update(state='unknown', text='前方近表面待确认，请先停下')
            with self.source.lock:
                active = self.source.active_key
            if active is not None and active[0] == 'front_surface':
                if now_ns >= active[3]:
                    self.source.cancel('近表面原期限到期')
                else:
                    self.source.cancel_independent_loss(allow_tail=True)
        return {'frontSurface': fact, 'nearGround': None,
                'state': 'blocked' if status == 'blocked' else 'unknown',
                'stopRequired': True, 'footSpaceConfirmed': False,
                'movementPermission': False, 'localFacts': [], 'cue': None,
                'viewStability': self.view_state,
                'meaning': '仅当前镜头相对近表面停步；无脚前或身体通行许可'}

    def close(self):
        self.front.clear()
        self.blocked_run = 0
        self.last_blocked = None
        super().close()


def make_wearable_runtime(*, source, scale, session, epoch):
    if source.session != session or source.epoch not in (None, epoch):
        raise ValueError('佩戴来源会话或轮次不一致')
    from front_surface import FrontSurface
    source.epoch = epoch
    return WearableStopRuntime(FrontSurface(), source=source, scale=scale, epoch=epoch)
