"""S1 只生成 test_fixture 协议消息，模拟队列和回执。没有音频或传输接口。"""
from control import GuidanceControl, NAV_MAX_ATTEMPTS, NAV_RETRY_INTERVAL_MS

RESUME = '通路已重新确认，可以继续。'


class SilentOutput:
    def __init__(self, session):
        self.core = GuidanceControl(instance_id='s1-'+session,fixture_mode=True,clock_id='s1-sim',
                                    task_id=session,single_segment_confirmed=True)
        self.pending = self.previous = None
        self.ordinary = False
        self.ended = False
        self.risk = None
        self.phase = {}
        self.last_observation = (-1,-1.)
        self.last_ack = {}
        self.resume = None
        self.wait_resume = False

    def ack(self, now, event_id, state, *, requested=False):
        c = self.core
        event = c.events.get(event_id)
        if (not event or event_id!=self.pending or now<self.last_ack.get(event_id,0)
                or (state!='cancelled' and now>=event['valid_until'])):
            return dict(id=event_id,state=state,accepted=False)
        data = dict(source_event_id=event_id,utterance_id='sim-'+event_id,segment_index=0,state=state,
                    priority=event['priority'],occurred_mono_ms=now,
                    start_basis='estimated' if state=='started' else None,
                    source_request_id=None,generation=None,reason_code=None)
        before = c.playback.copy()
        c.handle(dict(schema_version='interaction.v0.1',type='playback.status',evidence_mode='synthetic',
                      producer=dict(role='test_fixture',instance_id='silent'),clock_id=c.clock_id,
                      timestamp_mono_ms=now,data=data))
        accepted = before!=c.playback
        if accepted:
            self.last_ack[event_id] = now
            self.phase[event_id] = state
            if self.resume and self.resume['id']==event_id:
                self.resume['state'] = state
                if state=='cancelled' and not requested:
                    self.resume['unexpected_cancel'] = True
                    # 播放端已主动终止，记录未送达。后续不能再拿同一编号补播。
                    event['cancelled'] = True
            if self.risk and self.risk['id']==event_id:
                self.risk['state'] = state
                if state in ('started','completed'):
                    self.risk['started'] = True
                if state in ('failed','cancelled','dropped_stale'):
                    self.risk['closed_ms'] = now
            if state in ('completed','cancelled','failed','dropped_stale') and self.pending==event_id:
                self.pending = None
        result = dict(id=event_id,state=state,accepted=accepted)
        if accepted and not requested and state=='cancelled':
            result['error'] = 'OUTPUT_UNAVAILABLE'
        return result

    def expire(self, ms):
        # 离散事件回放按到期时刻先处理定时器，不把下一帧的到达当成续期。
        if self.pending and self.core.events[self.pending]['valid_until']<=ms:
            return self.cancel(self.core.events[self.pending]['valid_until'],'expired')
        return []

    def cancel(self, ms, reason):
        messages = self.core._cancel_events(ms,reason)
        for msg in messages:
            target = msg['data']['target_event_id']
            msg['simulated_ack'] = self.ack(ms,target,'cancelled',requested=True)
            self.core.handle(dict(schema_version='interaction.v0.1',type='output.cancel.result',
                evidence_mode='synthetic',clock_id=self.core.clock_id,timestamp_mono_ms=ms,
                producer=dict(role='test_fixture',instance_id='silent'),status='ok',
                request_id=msg['request_id'],reply_to=msg['message_id'],
                data=dict(target_event_id=target,device_stopped=True,queue_cleared=True,
                          background_compute_exited=None)))
            msg['simulated_cancel'] = self.core.cancel_requests[msg['request_id']]['ack']
            if reason=='expired':
                self.phase[target] = 'expired'
                if self.resume and self.resume['id']==target:
                    self.resume['state'] = 'expired'
                if self.risk and self.risk['id']==target:
                    self.risk['state'] = 'expired'
        self.pending = None
        return messages

    def step(self,row, *, started=False, ordinary=False):
        ms = round(row['now']*1000)
        old = self.pending
        messages = self.expire(ms)
        self.ordinary |= ordinary
        text = row['proposal']
        if row['reason'] in ('结束','会话已结束'):
            self.ended = True
        if self.ended:
            text = None
        # 暂停确认是一条独立通知，重复暂停不截断正在确认的句子。
        if row['reason']=='主动暂停' and not text:
            text = self.previous
        emergency = bool(text and row['priority']=='emergency')
        seq,t = row['seq'],row['t']
        fresh = (seq>self.last_observation[0] and t>self.last_observation[1] and
                 t<=row['now']<row['deadline']<=t+.500001)
        if fresh:
            self.last_observation = (seq,t)
        until = int(min(row['deadline'],t+.5)*1000)
        # 无新提议不代表撤销恢复句。要求同一来源、通路仍成立且未过原截止。
        key = row.get('key')
        keep = bool(self.resume and self.pending==self.resume['id'] and fresh and
                    row.get('status')=='可通行' and not text and not self.ended and
                    row['priority']=='navigation' and row['reason']!='主动暂停' and
                    key==self.resume['key'] and until>ms)
        if keep:
            original = self.core.events[self.pending]
            original['valid_until'] = min(original['valid_until'],until)
            self.resume['until_ms'] = original['valid_until']
            text = RESUME
        # 同一连续停步风险不随解释文字改变。只允许新观测在上一事件确认终止后重发。
        issue = text!=self.previous
        # 过时的解除包不能清除危险。控制意图单独生效，暂停和结束不等待下一帧。
        control = row['reason'] in ('主动暂停','结束','会话已结束')
        if self.risk and not control and not fresh:
            return dict(old=old,events=messages,current=self.pending,preempted_ordinary=False,
                        risk=dict(self.risk),error='OUTPUT_UNAVAILABLE' if not self.pending else None,
                        ordinary_active=self.ordinary,mode='synthetic_silent')
        hold = None
        if emergency:
            self.wait_resume = False
            # 当前合同默认按危险短句分段。仅测试侧可另传稳定风险标识，不改正式消息。
            cause = row.get('risk_id') or text
            identity = cause
            # 同一坐标段内连续要求停步，受限格从箱边换成墙边不截断同一句。
            # 失跟、外部新危险或紧迫性升级沿用独立身份，仍然抢占。
            if (isinstance(cause,(tuple,list)) and len(cause)>1 and
                    cause[-1] in ('left_wall','right_wall','passage_blocked','space_unknown')):
                # 紧迫性只在同一次停步中上升。降级和再次命中边缘不会来回截断。
                urgency = row.get('urgency','normal')
                high = (*cause[:-1],'stop','body_occupied')
                if self.risk and self.risk['identity']==high and urgency=='normal':
                    urgency = 'body_occupied'
                identity = (*cause[:-1],'stop',urgency)
            if self.risk is None or self.risk['identity']!=identity:
                messages.extend(self.cancel(ms,row['reason']))
                self.risk = dict(id=None,identity=identity,state='waiting',attempts=0,started=False,
                                 closed_ms=-1,issued_ms=-NAV_RETRY_INTERVAL_MS)
            risk = self.risk
            risk['cause'] = cause
            ready,why = self.core._navigation_after_danger_ready(dict(observed_mono_ms=int(t*1000)))
            if risk['attempts'] and not ready:
                hold = 'OUTPUT_UNAVAILABLE' if why=='DANGER_CANCEL_UNCONFIRMED' else why
            issue = (not hold and not self.pending and not risk['started'] and risk['attempts']<NAV_MAX_ATTEMPTS
                     and t*1000>risk['closed_ms'] and ms-risk['issued_ms']>=NAV_RETRY_INTERVAL_MS)
        else:
            if self.risk or issue or self.ended:
                messages.extend(self.cancel(ms,row['reason']))
            self.risk = None
            if control:
                self.wait_resume = False
            else:
                ready,why = self.core._navigation_after_danger_ready(dict(observed_mono_ms=int(t*1000)))
                if not ready:
                    # 取消确认不等于通路恢复。只记待确认状态，不保存待重放的导航事件。
                    self.wait_resume |= text==RESUME
                    hold = why
                    issue = False
                    text = None
                elif self.wait_resume and fresh:
                    if not text and row.get('status')=='可通行':
                        text = RESUME
                        issue = True
                    self.wait_resume = False
        preempt = bool(emergency and self.ordinary)
        if preempt:
            self.ordinary = False
        if text and issue and fresh and until>ms:
            msg = self.core._guidance(ms,text,row['priority'],str(row['seq']),until)
            self.pending = msg['data']['event_id']
            self.last_ack[self.pending] = ms
            if text==RESUME:
                self.resume = dict(id=self.pending,key=key,issued_ms=ms,until_ms=until,state='pending')
            if emergency:
                self.risk.update(id=self.pending,issued_ms=ms,source_seq=seq,
                                 attempts=self.risk['attempts']+1,until_ms=until)
            msg['simulated_ack'] = self.ack(ms,self.pending,'started' if started else 'queued')
            messages.append(msg)
        self.previous = text
        unavailable = bool(self.risk and not self.pending and self.risk['state']!='completed'
                           and (not fresh or self.risk['started'] or self.risk['attempts']>=NAV_MAX_ATTEMPTS))
        if self.resume and (self.resume.get('unexpected_cancel') or
                            self.resume['state'] in ('expired','failed','dropped_stale')):
            if not emergency and not control and row.get('status')=='可通行':
                unavailable = True
        if emergency or control or row.get('status')!='可通行':
            self.resume = None
        return dict(old=old,events=messages,current=self.pending,preempted_ordinary=preempt,
                    resume=dict(self.resume) if self.resume else None,
                    risk=dict(self.risk) if self.risk else None,
                    error='OUTPUT_UNAVAILABLE' if unavailable else hold,
                    ordinary_active=self.ordinary,mode='synthetic_silent')
