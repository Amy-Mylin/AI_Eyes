"""将恢复状态、局部事实及运行中补测接到现有采集与单播放器。"""
import time

import numpy as np

from auto_reobserve import AutoReobserveSession
from local_surface_facts import LocalSurfaceFacts
from observation_recovery import ObservationRecovery
from near_ground import NearGround
from view_stability import ViewStability


class RecoveryRuntime:
    def __init__(self, *, sensor, rs, intrinsics, scale, session, epoch, record, player=None,
                 ground_profile=None):
        self.sensor,self.rs,self.intrinsics,self.scale=sensor,rs,intrinsics,scale
        self.session,self.epoch,self.record,self.player=session,epoch,record,player
        self.machine=ObservationRecovery()
        self.facts=LocalSurfaceFacts()
        self.retry=None
        self.attempt=None
        self.active_phrase=None
        self.queued_phrase=None
        self.completed=set()
        self.failed_audio=set()
        self.fact_announced=False
        self.look_announced=False
        self.view_changed=False
        self.fact_rearm=False
        self.view_stability=ViewStability()
        self.view_state=dict(moving=False,changed=False,settled=False,associationReliable=False)
        self.new_view_received=False
        self.view_sequence_floor=0
        self.ground=NearGround(ground_profile) if ground_profile is not None else None
        self.ground_audio_phrase=None
        self.last_ground_frame=None
        self.ground_risk_latched=False
        self.ground_risk_started=False
        self.ground_risk_attempts=0
        self.ground_risk_start_seq=-1
        self.ground_blocked_streak=0
        self.ground_clear_streak=0

    def audio_event(self, row):
        if row.get('phrase')=='ground_blocked' and row.get('sourceSeq',-1)<self.ground_risk_start_seq:
            return
        if (row.get('phrase') not in ('started','resumed','paused','ended')
                and row.get('phrase')!='ground_blocked'
                and row.get('sourceSeq',-1)<self.view_sequence_floor):
            return
        if row.get('sourceEpoch')==self.epoch and row.get('state')=='completed':
            self.completed.add(row.get('phrase'))
        elif row.get('sourceEpoch')==self.epoch and row.get('state') in ('error','cancelled'):
            self.failed_audio.add(row.get('phrase'))

    def _restore(self):
        if self.retry:
            event=self.retry.end()
            self.record({'kind':'reobserve_control',**event})
            if not event['restoration']['ok']:
                raise RuntimeError('补测参数恢复失败')
            self.retry=None

    def close(self):
        self._restore()
        self.facts.clear()
        if self.ground:
            self.ground.clear()

    def _motion(self, color):
        self.view_state=self.view_stability.observe(color)
        return self.view_state['moving']

    def _speech(self, row, state, facts, seq, deadline):
        if self.player is None:
            return
        reason=(row.get('gap_evidence') or {}).get('reason')
        ground_status=(state.get('nearGround') or {}).get('status')
        if ground_status!='blocked':
            self.ground_blocked_streak=0
        if ground_status=='blocked':
            self.ground_clear_streak=0
            self.ground_blocked_streak+=1
            if not self.ground_risk_latched:
                self.ground_risk_latched=True
                self.ground_risk_started=False
                self.ground_risk_attempts=0
                self.ground_risk_start_seq=seq
                self.completed.discard('ground_blocked')
                self.failed_audio.discard('ground_blocked')
                self.player.rearm('ground_blocked',self.epoch)
            self.queued_phrase=None
            with self.player.lock:
                risk_in_player=any(item and item[0]=='ground_blocked' for item in
                                   (self.player.active_key,self.player.pending,self.player.resolving))
                not_attempted=(hasattr(self.player,'attempted_keys') and
                               ('ground_blocked',self.epoch) not in self.player.attempted_keys)
            if (self.ground_risk_started and not risk_in_player
                    and 'ground_blocked' not in self.completed
                    and ('ground_blocked' in self.failed_audio or not_attempted)
                    and self.ground_risk_attempts<2 and self.ground_blocked_streak>=8
                    and not self.view_state['moving']):
                self.player.rearm('ground_blocked',self.epoch)
                self.ground_risk_started=False
                self.failed_audio.discard('ground_blocked')
            if not self.ground_risk_started or risk_in_player:
                self.player.request('ground_blocked',self.epoch,seq,deadline)
                if not self.ground_risk_started:
                    self.ground_risk_attempts+=1
                    self.ground_risk_start_seq=seq
                self.ground_risk_started=True
                self.active_phrase='ground_blocked'
            return
        if self.ground_risk_latched:
            if ground_status=='clear' and not self.view_state['moving']:
                self.ground_clear_streak+=1
                if self.ground_clear_streak>=5:
                    self.ground_risk_latched=False
                    with self.player.lock:
                        old_ground=any(item and item[0]=='ground_blocked' for item in
                                       (self.player.active_key,self.player.pending,self.player.resolving))
                    if old_ground:
                        self.player.cancel('连续新帧确认凸起已离开',reset_segment=True)
                    self.active_phrase=None
            else:
                self.ground_clear_streak=0
                self.ground_blocked_streak=0
            if (self.ground_risk_latched and not
                    (row['state']=='blocked' and reason in ('narrow','occlusion'))):
                # 未证实解除前只保持停步状态，不用普通提示切断危险句。
                return
        elif ground_status=='clear' and not self.view_state['moving']:
            self.ground_clear_streak+=1
        else:
            self.ground_clear_streak=0
        if row['state']=='blocked':
            self.queued_phrase=None
            if reason in ('narrow','occlusion','near_ground'):
                key=('ground_blocked' if reason=='near_ground' else
                     'narrow' if reason=='narrow' else 'blocked')
                self.player.request(key,self.epoch,seq,deadline)
                self.active_phrase=key
            else:
                self.player.cancel('风险保持，撤普通描述',reset_segment=True)
                self.active_phrase=None
            return
        if self.active_phrase in ('narrow','blocked','ground_blocked'):
            self.player.cancel('当前无新确认风险，撤旧风险音',reset_segment=True)
            self.active_phrase=None
        ground=state.get('nearGround') or {}
        if ground.get('status')=='clear':
            # 有限平整片段只屏显；已有的同帧有效测距可续播，不重开长平整句。
            if self.active_phrase and self.active_phrase.startswith('surface_'):
                if self.active_phrase in {self._fact_phrase(f) for f in facts}:
                    if self.active_phrase not in self.completed | self.failed_audio:
                        self.player.request(self.active_phrase,self.epoch,seq,deadline)
                else:
                    self.player.cancel('当前测距事实已改变或缺失',reset_segment=True)
                    self.active_phrase=None
            return
        if self.active_phrase in ('ground_seen','ground_restored'):
            self.player.cancel('当前近地片段不再完整，撤旧表面描述',reset_segment=True)
            self.active_phrase=None
        if self.queued_phrase in ('ground_seen','ground_restored'):
            self.queued_phrase=None
        kind=state.get('cueKind')
        desired=None
        if kind=='automatic_retry':
            desired='checking'
        elif kind=='look':
            desired='look_down'
            self.look_announced=True
        elif kind in ('view_changing','view_received'):
            desired=kind
        if desired:
            if self.active_phrase and self.active_phrase not in self.completed | self.failed_audio:
                self.queued_phrase=desired
            else:
                self.active_phrase=desired
        # 普通补看句等待启动/继续确认播完，真实风险已在上方立即抢占。
        with self.player.lock:
            controls=[item[0] for item in (self.player.active_key,self.player.pending,self.player.resolving) if item]
        if any(key in ('started','resumed','paused','ended') for key in controls):
            return
        if (self.active_phrase and not self.active_phrase.startswith('surface_')
                and self.active_phrase not in self.completed | self.failed_audio):
            self.player.request(self.active_phrase,self.epoch,seq,deadline)
            return
        if self.active_phrase and self.active_phrase.startswith('surface_'):
            current_keys={self._fact_phrase(f) for f in facts}
            if self.active_phrase not in current_keys:
                self.player.cancel('当前测距事实已改变或缺失',reset_segment=True)
                self.active_phrase=None
                self.fact_announced=False
            elif self.active_phrase not in self.completed | self.failed_audio:
                self.player.request(self.active_phrase,self.epoch,seq,deadline)
                return
        if self.queued_phrase:
            self.active_phrase,self.queued_phrase=self.queued_phrase,None
            if self.active_phrase not in self.completed | self.failed_audio:
                self.player.request(self.active_phrase,self.epoch,seq,deadline)
                return
        if not self.fact_announced and facts:
            fact=min(facts,key=lambda f:f['distanceM'])
            self.active_phrase=self._fact_phrase(fact)
            self.fact_announced=True
            if self.fact_rearm:
                self.completed.discard(self.active_phrase)
                self.player.rearm(self.active_phrase,self.epoch)
                self.fact_rearm=False
        if self.active_phrase and self.active_phrase not in self.completed | self.failed_audio:
            # 原方向的事实必须仍在当前帧，才续播此条距离描述。
            if self.active_phrase in {self._fact_phrase(f) for f in facts}:
                self.player.request(self.active_phrase,self.epoch,seq,deadline)

    @staticmethod
    def _fact_phrase(fact):
        bucket='near' if fact['distanceM']<.9 else str(max(1,min(5,int(fact['distanceM']+.5))))
        return f"surface_{fact['side']}_{bucket}"

    def _abort_retry(self, reason):
        if self.retry:
            retry=self.retry
            if retry.state not in ('baseline','warmup','sampling','accepted','restore_failed'):
                self.retry=None
                return None
            event=retry.end() if retry.state=='accepted' else retry.abort(reason)
            self.record({'kind':'reobserve_event',**event})
            if not event['restoration']['ok']:
                raise RuntimeError('补测参数恢复失败')
            self.retry=None
            return dict(requestId=event['requestId'],status='aborted') if 'attemptResult' in event else None
        return None

    def observe(self, raw, color, row, *, seq, observed_ns, sdk_frame):
        now=time.monotonic_ns()
        ref=f'{self.session}:epoch{self.epoch}:{seq}'
        moving=self._motion(color)
        if moving or self.view_state['settled']:
            # 转动期间只接受当前帧危险；跨姿态不能称为原障碍恢复。
            self.machine.invalidate_ground()
        if self.view_state['changed']:
            self.view_sequence_floor=seq
            self.view_changed=True
            self.attempt=self._abort_retry('观察角度改变或对应不可靠')
            self.facts.clear()
            self.machine.invalidate_ground()
            self.ground_audio_phrase=None
            self.fact_announced=False
            self.fact_rearm=True
            self.completed.difference_update(('view_changing','view_received'))
            self.failed_audio.difference_update(('view_changing','view_received'))
            if self.player:
                self.player.rearm('view_changing',self.epoch)
                self.player.rearm('view_received',self.epoch)
        if moving:
            self.facts.clear()
            row.update(priorViewRawState=row['state'],state='unknown',candidate=None,
                       gap_evidence=None,text='观察角度改变，旧参考已撤，正在重新观察')
        if self.view_state['settled']:
            self.view_changed=True
            self.new_view_received=True
        if (self.last_ground_frame is not None
                and (seq!=self.last_ground_frame[0]+1
                     or observed_ns<=self.last_ground_frame[1]
                     or observed_ns-self.last_ground_frame[1]>=500_000_000)):
            self.machine.invalidate_ground()
            self.ground_audio_phrase=None
            self.ground_blocked_streak=0
        self.last_ground_frame=(seq,observed_ns)
        ground=None
        if self.ground:
            ground=self.ground.observe(raw,self.scale,self.intrinsics,session=self.session,
                epoch=self.epoch,seq=seq,observed_ns=observed_ns,now_ns=now,
                camera_moved=moving or self.view_state['changed'])
        if self.view_state['changed'] and not (ground and ground['status']=='blocked'):
            if self.player:
                self.player.cancel('观察角度改变，撤旧描述',reset_segment=True)
            self.active_phrase=self.queued_phrase=None
        facts=[] if moving else self.facts.observe(raw,self.scale,self.intrinsics,session=self.session,
            epoch=self.epoch,seq=seq,observed_ns=observed_ns,now_ns=now)
        event=None
        if self.retry:
            event=self.retry.feed(raw,source_frame_id=ref,observed_ns=observed_ns,
                                  now_ns=now,source_sequence=sdk_frame)
            if event:
                self.record({'kind':'reobserve_event',**event})
                if event.get('restoration',{}).get('ok') is False:
                    raise RuntimeError('补测参数恢复失败')
        attempt=self.attempt
        self.attempt=None
        if event and event.get('attemptResult') in ('accepted','reverted','failed','aborted'):
            attempt=dict(requestId=event['requestId'],status='completed',
                qualityRecovered=event['attemptResult']=='accepted',sourceRef=ref,observedNs=observed_ns)
        if attempt and not isinstance(attempt,dict):
            raise ValueError('补测结果格式错误')
        valid=(raw>0)&(raw!=65535)&(raw.astype(float)*self.scale>=.1)&(raw.astype(float)*self.scale<8)
        fractions=[float(valid[y0:y1,x0:x1].mean()) for x0,y0,x1,y1 in ((280,180,368,310),(250,350,390,465))]
        quality_bad=min(fractions)<.75  # 触发补测的试验门，非通行判据。
        reason=(row.get('gap_evidence') or {}).get('reason')
        raw_state=('held' if row['state']=='blocked' and reason=='held' else
                   'blocked' if row['state']=='blocked' else 'unknown')
        now=time.monotonic_ns()
        if ground and now>=ground['deadlineNs']:
            ground.update(status='unknown',candidateStatus='unknown',reason='近地检查完成时来源已过期')
            self.ground.clear()
            self.machine.invalidate_ground()
            self.ground_audio_phrase=None
        if now>=observed_ns+500_000_000:
            row.update(state='unknown',candidate=None,gap_evidence=None,
                       text='本次观察已过期，等待新画面')
            raw_state='unknown'
        elif ground and ground['status']=='blocked':
            row.update(state='blocked',candidate=None,text='前下方有凸起，请停下。',
                       gap_evidence={'reason':'near_ground','source_ref':ref})
            raw_state='blocked'
        ctx=dict(session=self.session,epoch=self.epoch,seq=seq,observedNs=observed_ns,
                 nowNs=now,sourceRef=ref,rawState=raw_state,localFacts=facts,
                 nearGround=ground,missingArea='connection' if ground and ground['status']=='clear' else 'foot',
                 lowQualityReason='depth_coverage_incomplete' if quality_bad and not moving and not self.new_view_received else None)
        if attempt:
            ctx['attemptResult']=attempt
        state=self.machine.update(ctx)
        state['nearGround']=ground
        if moving and not (ground and ground['status']=='blocked'):
            state.update(localFacts=[],stopRequired=True,cueKind='view_changing' if self.view_state['changed'] else None,
                         cue='请保持站定，正在重新观察。' if self.view_state['changed'] else None)
            state['request']=None
        elif self.view_state['settled'] and raw_state not in ('blocked','held'):
            state.update(cueKind='view_received',cue='画面已稳定，正在重新检查。',request=None)
        elif self.new_view_received and state.get('cueKind')=='look':
            state.update(cueKind=None,cue=None)
        if state['cancelRequestId'] and self.retry:
            self._abort_retry('风险或状态优先')
        if state['request']:
            self.retry=AutoReobserveSession(self.sensor,self.rs,
                required_rois={'forward':(280,180,368,310),'ground':(250,350,390,465)},
                scale_m=self.scale,request_id=state['request']['requestId'],source_ref=ref)
            start=self.retry.start()
            self.record({'kind':'reobserve_control',**start})
            if start['status']!='started':
                self.attempt=dict(requestId=state['request']['requestId'],status='unsupported')
        if now<observed_ns+500_000_000:
            self._speech(row,state,state['localFacts'],seq,observed_ns+500_000_000)
        elif self.player:
            self.player.cancel('来源已过期，撤销本帧声音',reset_segment=True)
        return dict(state,qualityFractions=fractions,localFacts=state['localFacts'],
                    motionHint=self.view_changed,viewStability=self.view_state,
                    newViewReceived=self.new_view_received,footSpaceConfirmed=False,
                    remainingChecks=(['near_ground'] if not ground or ground['status']!='clear' else [])+
                        ['camera_to_body_reference','near_connection','body_and_head','passage_exit'],
                    meaning='补测和局部信息；无通行许可')
