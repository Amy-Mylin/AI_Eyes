"""未知空间的主动恢复语义；只发停步、补测和补看请求，不产生移动许可。"""

from __future__ import annotations


AGE_NS = 500_000_000


class ObservationRecovery:
    """首代每个未知片段至多请求一次自动补测，具体成像动作由外层完成。"""

    def __init__(self, max_age_ns=AGE_NS):
        self.max_age_ns = max_age_ns
        self.session = None
        self.epoch = None
        self.retired_identities = set()
        self.max_epoch_by_session = {}
        self._reset()

    def _reset(self):
        self.state = 'idle'
        self.last_seq = None
        self.last_observed_ns = None
        self.last_cue_key = None
        self.retry_used = False
        self.pending_request = None
        self.resume_floor = None
        self.ended = False
        self.paused = False
        self.invalidate_ground()

    def invalidate_ground(self):
        """视角对应丢失后，不声称新画面中的空地是旧障碍的恢复。"""
        self.ground_was_blocked = False
        self.ground_cue = None

    def _ground(self, ctx, source_ref, observed_ns, now_ns):
        ground = ctx.get('nearGround')
        if not isinstance(ground, dict):
            return None
        deadline = ground.get('deadlineNs')
        if (ground.get('sourceRef') != source_ref
                or ground.get('observedNs') != observed_ns
                or not isinstance(deadline, int)
                or not observed_ns <= now_ns < deadline <= observed_ns + self.max_age_ns
                or ground.get('status') not in ('clear', 'blocked')):
            return None
        return ground['status']

    def _result(self, *, cue=None, cue_kind=None, request=None, facts=None,
                source_ref=None, deadline_ns=None, stop=True, cancel_request_id=None):
        return {'recoveryState': self.state, 'stopRequired': stop,
                'cue': cue, 'cueKind': cue_kind, 'request': request,
                'localFacts': facts or [], 'sourceRef': source_ref,
                'deadlineNs': deadline_ns, 'cancelRequestId': cancel_request_id}

    def _cue_once(self, key, phrase):
        if self.last_cue_key == key:
            return None
        self.last_cue_key = key
        return phrase

    def _facts(self, facts, now_ns, source_ref, observed_ns):
        fresh = []
        for fact in facts or []:
            if not isinstance(fact, dict) or fact.get('sourceRef') != source_ref:
                continue
            observed = fact.get('observedNs')
            deadline = fact.get('deadlineNs')
            if (not isinstance(observed, int) or not isinstance(deadline, int)
                    or observed != observed_ns or observed > now_ns
                    or deadline > observed + self.max_age_ns
                    or now_ns >= deadline or fact.get('epoch') != self.epoch
                    or fact.get('session') != self.session):
                continue
            # 原事实原样转发，绝不借本帧时间延长其期限。
            fresh.append(dict(fact))
        return fresh

    @staticmethod
    def _look_cue(area):
        if area == 'foot':
            return '脚前地面还没看见，请停下，适当低头补看。'
        if area == 'side':
            return '通道侧边还没看清，请停下，朝缺口方向补看。'
        if area == 'exit':
            return '通道出口还没看见，请停下，朝出口补看。'
        return '前方通路仍未看清，请停下，调整视角补看。'

    def update(self, ctx):
        """处理一个观察或用户命令；同帧重复调用不重复发声/补测。

        `attemptResult` 必须引用本轮 requestId，并带真实新观察的 sourceRef、
        observedNs、status=completed、qualityRecovered=True；仅此可解除画质分支。
        """
        session, epoch = ctx.get('session'), ctx.get('epoch')
        now_ns = ctx.get('nowNs')
        if not isinstance(now_ns, int):
            raise ValueError('缺少整数 nowNs')
        if session is None or epoch is None:
            raise ValueError('缺少 session/epoch')
        if (session, epoch) != (self.session, self.epoch):
            if ((session, epoch) in self.retired_identities
                    or (isinstance(epoch, int)
                        and epoch <= self.max_epoch_by_session.get(session, -1))
                    or (session == self.session and isinstance(epoch, int)
                        and isinstance(self.epoch, int) and epoch < self.epoch)):
                return self._result()
            if self.session is not None:
                self.retired_identities.add((self.session, self.epoch))
            self._reset()
            self.session, self.epoch = session, epoch
            if isinstance(epoch, int):
                self.max_epoch_by_session[session] = epoch

        command = ctx.get('command')
        if command == 'stop':
            cue = None if self.ended else '已结束。'
            cancel = self.pending_request['requestId'] if self.pending_request else None
            self.ended, self.paused = True, False
            self.pending_request = None
            self.state = 'ended'
            return self._result(cue=cue, cue_kind='ended' if cue else None,
                                cancel_request_id=cancel)
        if self.ended:
            return self._result()
        if command == 'pause':
            self.invalidate_ground()
            cue = None if self.paused else '已暂停。'
            cancel = self.pending_request['requestId'] if self.pending_request else None
            self.paused = True
            self.pending_request = None
            self.state = 'paused'
            return self._result(cue=cue, cue_kind='paused' if cue else None,
                                cancel_request_id=cancel)
        if self.paused and command != 'resume':
            return self._result()
        if command == 'resume':
            self.invalidate_ground()
            self.paused = False
            cancel = self.pending_request['requestId'] if self.pending_request else None
            self.pending_request = None
            self.state = 'awaiting_observation'
            self.resume_floor = (self.last_seq, self.last_observed_ns)
            self.last_cue_key = None
            return self._result(cue='正在重新观察，请停下等待。', cue_kind='awaiting_observation',
                                cancel_request_id=cancel)
        # 探杖仅是用户已知悉提示的回执，不会改写空间观察。
        if command == 'cane_ack':
            return self._result()

        seq, observed_ns = ctx.get('seq'), ctx.get('observedNs')
        source_ref = ctx.get('sourceRef')
        fresh = (isinstance(seq, int) and isinstance(observed_ns, int)
                 and observed_ns <= now_ns < observed_ns + self.max_age_ns
                 and (self.last_seq is None or seq > self.last_seq)
                 and (self.last_observed_ns is None or observed_ns > self.last_observed_ns)
                 and isinstance(source_ref, str) and bool(source_ref.strip()))
        if self.resume_floor is not None:
            floor_seq, floor_ns = self.resume_floor
            fresh = fresh and (floor_seq is None or seq > floor_seq) and (floor_ns is None or observed_ns > floor_ns)
        if not fresh:
            # 过期/倒序源不能保留补测请求或借旧依据继续说话。
            expired = not isinstance(observed_ns, int) or now_ns >= observed_ns + self.max_age_ns
            if expired or (isinstance(seq, int) and self.last_seq is not None and seq < self.last_seq):
                cancel = self.pending_request['requestId'] if self.pending_request else None
                self.pending_request = None
                self.state = 'awaiting_observation'
                cue = self._cue_once('stale', '当前观察已过期，请停下等待重新观察。')
                return self._result(cue=cue, cue_kind='stale' if cue else None,
                                    cancel_request_id=cancel)
            return self._result()

        self.last_seq, self.last_observed_ns = seq, observed_ns
        self.resume_floor = None
        deadline_ns = observed_ns + self.max_age_ns
        facts = self._facts(ctx.get('localFacts'), now_ns, source_ref, observed_ns)
        ground_status = self._ground(ctx, source_ref, observed_ns, now_ns)
        if ground_status == 'blocked':
            cancel = self.pending_request['requestId'] if self.pending_request else None
            self.pending_request = None
            self.ground_was_blocked = True
            self.state = 'blocked'
            cue = None if self.ground_cue == 'ground_blocked' else '前下方有凸起，请停下。'
            self.ground_cue = 'ground_blocked'
            return self._result(cue=cue, cue_kind='ground_blocked' if cue else None,
                                facts=facts, source_ref=source_ref, deadline_ns=deadline_ns,
                                cancel_request_id=cancel)
        raw_state = ctx.get('rawState', 'unknown')
        if raw_state == 'held':
            cancel = self.pending_request['requestId'] if self.pending_request else None
            self.pending_request = None
            self.state = 'blocked'
            self.last_cue_key = 'held'
            return self._result(facts=facts, source_ref=source_ref, deadline_ns=deadline_ns,
                                cancel_request_id=cancel)
        blocked = raw_state in ('blocked', 'confirmed_blocked') or bool(ctx.get('rawStopRequired'))
        if blocked:
            cancel = self.pending_request['requestId'] if self.pending_request else None
            self.pending_request = None
            self.state = 'blocked'
            cue = self._cue_once('blocked', '前方确认受阻，请停下。')
            return self._result(cue=cue, cue_kind='blocked' if cue else None,
                                facts=facts, source_ref=source_ref, deadline_ns=deadline_ns,
                                cancel_request_id=cancel)

        if ground_status == 'clear':
            cancel = self.pending_request['requestId'] if self.pending_request else None
            self.pending_request = None
            self.state = 'partial_observation'
            kind = 'ground_restored' if self.ground_was_blocked else 'ground_seen'
            text = ('前下方这段表面重新露出，脚前到那里还没看全。'
                    if self.ground_was_blocked else '前下方看到一段平整表面，脚前到那里还没看全。')
            cue = None if self.ground_cue in ('ground_seen', 'ground_restored') else text
            self.ground_cue = kind if cue else self.ground_cue
            self.ground_was_blocked = False
            # 已确认的仅是有限地面片段，继续保留人体与连接通路缺口。
            return self._result(cue=cue, cue_kind=kind if cue else None, facts=facts,
                                source_ref=source_ref, deadline_ns=deadline_ns,
                                cancel_request_id=cancel)

        reason = ctx.get('lowQualityReason')
        area = ctx.get('missingArea')
        attempt = ctx.get('attemptResult')
        if self.pending_request and isinstance(attempt, dict):
            request_id = self.pending_request['requestId']
            if attempt.get('requestId') == request_id:
                complete = (attempt.get('status') == 'completed'
                            and attempt.get('qualityRecovered') is True
                            and attempt.get('sourceRef') == source_ref
                            and attempt.get('observedNs') == observed_ns
                            and observed_ns > self.pending_request['observedNs']
                            and not reason)
                if complete:
                    self.pending_request = None
                elif attempt.get('status') in ('completed', 'failed', 'reverted',
                                               'unsupported', 'aborted'):
                    self.pending_request = None
                    self.state = 'request_look_down'
                    cue = self._cue_once(('look', area), self._look_cue(area))
                    return self._result(cue=cue, cue_kind='look' if cue else None,
                                        facts=facts, source_ref=source_ref, deadline_ns=deadline_ns)

        if (raw_state in ('clear', 'confirmed_clear') and not self.pending_request
                and not reason and not area):
            self.state = 'idle'
            self.retry_used = False
            self.last_cue_key = None
            return self._result(facts=facts, source_ref=source_ref,
                                deadline_ns=deadline_ns, stop=False)

        if self.pending_request:
            self.state = 'awaiting_observation'
            return self._result(facts=facts, source_ref=source_ref, deadline_ns=deadline_ns)

        if reason and not self.retry_used:
            request_id = f'{session}:{epoch}:{seq}'
            self.pending_request = {'kind': 'automatic_retry', 'requestId': request_id,
                                    'sourceRef': source_ref, 'observedNs': observed_ns,
                                    'reason': reason}
            self.retry_used = True
            self.state = 'automatic_retry'
            cue = self._cue_once('automatic_retry', '画面暂时不清，请停下，正在重新观察。')
            return self._result(cue=cue, cue_kind='automatic_retry' if cue else None,
                                request=dict(self.pending_request), facts=facts,
                                source_ref=source_ref, deadline_ns=deadline_ns)

        self.state = 'request_look_down'
        cue = self._cue_once(('look', area), self._look_cue(area))
        return self._result(cue=cue, cue_kind='look' if cue else None,
                            facts=facts, source_ref=source_ref, deadline_ns=deadline_ns)
