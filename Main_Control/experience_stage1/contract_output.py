"""复用现有Nuo客户端，将当前事实的原截止交给唯一播放器。"""
import asyncio
import time
import uuid


FAILED_PLAYBACK = frozenset(('cancelled', 'failed', 'dropped_stale', 'not_sent', 'stale'))


def uses_dialogue_source(answer):
    return answer['source'] == 'voice_only' or answer.get('basis') in ('snapshot', 'status')


def _dialogue_fact(key):
    now = time.monotonic_ns()
    return dict(observedNs=now, deadlineNs=now+500_000_000, sourceRef='current_dialogue:'+str(key))


class ContractOutput:
    def __init__(self, client, record, validator=None):
        self.client,self.record=client,record
        self.validator=validator
        self.active=None
        self.sequence=0
        self.terminals={}
        self.dialogue_done={}

    async def maintain_dialogue(self, answer):
        """普通回答由当前问答代次续证，不借用相机事实；终态不自动重播。"""
        key=answer['key']
        if key in self.dialogue_done:return self.dialogue_done[key]
        state=await self.maintain(answer['text'],key,_dialogue_fact(key))
        if state == 'completed' or state in FAILED_PLAYBACK:
            self.dialogue_done[key]=state
        return state

    async def keep_dialogue(self, is_current):
        while True:
            await asyncio.sleep(.1)
            active = self.active
            answer = active.get('scene_answer') if active else None
            if (not answer or not uses_dialogue_source(answer) or not is_current(answer)
                    or active['id'] in self.terminals or active.get('refresh_error')):
                continue
            remaining_ms = active['deadline_ms'] - time.monotonic_ns()//1_000_000
            if 0 < remaining_ms <= 300:
                try:
                    await self._send(active, _dialogue_fact(active['key']))
                except (OSError, RuntimeError, ValueError) as exc:
                    active['refresh_error'] = True
                    self.record(dict(kind='dialogue_refresh_failed', event=active['id'], error=str(exc)))

    async def receipt(self, message):
        self.record(dict(kind='playback',message=message))
        data=message.get('data') or {}
        event_id=data.get('source_event_id')
        state=data.get('state')
        if state == 'started' and self.active and event_id == self.active['id']:
            self.active['playback_started'] = True
        if state in ('cancelled', 'dropped_stale') and self.active and event_id == self.active['id']:
            when = data.get('occurred_mono_ms')
            self.active['expired_at_receipt'] = (
                isinstance(when, int) and when >= self.active['deadline_ms'])
        if state in ('completed','cancelled','failed','dropped_stale'):
            self.terminals[event_id]=state

    def envelope(self, typ, data):
        return dict(schema_version='interaction.v0.1',type=typ,message_id=uuid.uuid4().hex,
                    request_id=None,reply_to=None,session_id=None,
                    producer=dict(role='main_control' if self.client.evidence_mode=='live' else 'test_fixture',
                                  instance_id=self.client.instance_id),
                    clock_id=self.client.clock_id,evidence_mode=self.client.evidence_mode,
                    timestamp_mono_ms=time.monotonic_ns()//1_000_000,data=data)

    async def maintain(self, text, key, fact):
        if self.active and self.active['key']==key and self.active['id'] in self.terminals:
            state=self.terminals[self.active['id']]
            self.active=None
            return state
        deadline=fact.get('deadlineNs')
        if not isinstance(deadline,int) or deadline//1_000_000<=time.monotonic_ns()//1_000_000:
            await self.cancel('evidence_expired')
            self.record(dict(kind='guidance_rejected',source_ref=fact.get('sourceRef'),reason='expired_before_send'))
            return 'stale'
        if self.active and self.active['key']!=key:
            await self.cancel('evidence_changed')
        if self.active and self.active['id'] in self.terminals:
            state=self.terminals[self.active['id']]
            self.active=None
            return state
        if self.active is None and text:
            self.active=dict(id=uuid.uuid4().hex,text=text,key=key,published=False,playback_started=False,
                             issued_ms=fact['observedNs']//1_000_000)
        if self.active is None:return None
        return await self._send(self.active, fact)

    async def _send(self, active, fact):
        self.sequence+=1
        active['deadline_ms'] = fact['deadlineNs']//1_000_000
        data=dict(event_id=active['id'],sequence=self.sequence,priority='information',
                  text=active['text'],state_id=str(active['key']),interrupt_policy='queue',
                  supersedes_event_id=None,
                  issued_mono_ms=active['issued_ms'],
                  valid_until_mono_ms=active['deadline_ms'])
        if active['published']:data['refresh']=True
        message=self.envelope('guidance.event',data)
        if self.validator:self.validator(message)
        await self.client.publish([message])
        never_sent=getattr(self.client,'was_never_dispatched',None)
        if callable(never_sent) and never_sent(active['id'],message['message_id']):
            self.record(dict(kind='guidance_rejected',source_ref=fact['sourceRef'],reason='never_dispatched'))
            if self.active is active:
                self.active=None
            return 'not_sent'
        active['published']=True
        self.record(dict(kind='guidance',source_ref=fact['sourceRef'],message=message))
        return 'pending'

    async def cancel(self, reason):
        active = self.active
        self.active = None
        if active is None:return
        if active['id'] not in self.terminals:
            message=self.envelope('output.cancel',dict(scope='guidance_event',
                target_event_id=active['id'],target_request_id=None,
                old_generation=None,new_generation=None,reason=reason))
            message['request_id']='cancel-'+uuid.uuid4().hex
            message['deadline_mono_ms']=time.monotonic_ns()//1_000_000+500
            if self.validator:self.validator(message)
            await self.client.publish([message])
