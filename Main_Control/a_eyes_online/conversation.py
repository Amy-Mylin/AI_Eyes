"""将盒端完整转写分流到本地工具或千问，工具回执与播放器共用会话状态。"""
import asyncio
import base64
import hashlib
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import json
import re
import time
import traceback
import uuid

from aiohttp import ClientError, ClientSession, ClientTimeout
import target_path
from cloud_voice import CloudError, CloudVoice
from config import MODEL, WORK
from intent import (NEAREST_CHAIR, TARGET_CORRECTION, Intent, IntentRouter, asks_depth, asks_measurable_chair, asks_nearest_chair,
                    asks_obstruction_reason, cancels_distance, chair_context_for, clear_interruption, distance_label,
                    fragment, normalized, pending_chair_mode, same_distance_question, stops_speech, target_name_answer,
                    target_selection, visual_reference)
from input_audio import MicrophoneFilter
from local_speech import LocalSpeech, load_recognizer
from media import MediaError, Player, speech_packet_error
from voice_prompts import PROMPTS, distance_reply, load_prompts
from volume import VolumeTool
from guidance_priority import listen_emergencies

ASR_MODEL = 'paraformer'
ASR_MODELS = WORK/'models'/'asr'
PROMPT_DIR = WORK/'models'/'local_voice'
DISTANCE_FAILURES = ('distance_unknown','distance_edge','chairs_edge_left','chairs_edge_right','chairs_unmeasured')


@lru_cache(maxsize=1)
def resources():
    return load_recognizer(ASR_MODELS/ASR_MODEL, ASR_MODEL), load_prompts(PROMPT_DIR, MODEL)


def obstruction_reason(fact):
    if fact is None:
        return 'reason_evidence'
    if fact.get('target_reason') in ('target_uncertain_data','target_heading','target_changed',*DISTANCE_FAILURES):
        return fact['target_reason']
    if fact.get('reason') == '深度已过期或时间无效':
        return 'reason_stale'
    geometry = fact.get('geometry') or {}
    if not fact.get('valid_fraction'):
        return 'reason_no_depth' if not fact.get('source_ref') or fact.get('valid_fraction') == 0 else 'reason_evidence'
    if geometry.get('central_near_pixels', 0) > 0:
        return 'reason_unstable'
    if geometry.get('central_near_pixels') == 0 and geometry.get('far_votes') == 3:
        return 'reason_no_near'
    return 'reason_evidence'


@dataclass(frozen=True)
class MeasuredTarget:
    subject: str
    reference: tuple
    turn: int
    expires_at: float


class Conversation:
    def __init__(self, media, notify, *, fixture=False):
        self.media, self.notify, self.fixture = media, notify, fixture
        self.vision = True
        self.visual_turn = False
        self.active_id = self.cloud = self.player = None
        self.query = None
        self.jobs = set()
        self.discard = set()
        self.turn = self.generation = 0
        self.overlap = self.ignoring = False
        self.local_id = None
        self.depth_claim = None
        self.target_claim = None
        self.target_claim_measures = False
        self.last_unknown = None
        self.priority_until = 0
        self.last_picture_stamp = 0
        self.visual_subject = ''
        self.visual_reference = None
        self.measured_target = None
        self.awaiting_target = None
        self.target_choice_prompt = 'target_which'
        self.cloud_state = 'idle'
        self.health = None
        self.router = IntentRouter()
        self.problem = None
        self.capture_mode = getattr(media, 'capture_mode', 'sample' if fixture else 'live')
        self.audio_source = getattr(media,'audio_source','box_headset')
        self.run_id = self.capture_mode + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:6]
        self.log = None
        self.drop_bytes = 0
        self.device_check = False
        self.check_mic_bytes = 0

    async def event(self, kind, **data):
        if self.log:
            entry = {'type': kind, 'mono': time.monotonic(), **data}
            self.log.write(json.dumps(entry, ensure_ascii=False) + '\n')
            self.log.flush()
        await self.notify(dict(type=kind, **data))

    async def interrupt(self, manual=True, reason=None):
        if manual or reason in ('guidance_emergency', 'depth_changed', 'voice_stop'):
            self.last_unknown = None
            self.router.distance_until = 0.0
            self.measured_target = None
        if reason in ('guidance_emergency', 'depth_changed', 'voice_stop'):
            self.clear_target_context()
        self.generation += 1
        rid = self.active_id
        if rid:
            self.discard.add(rid)
        if self.player:
            self.player.clear()
        if self.query and not self.query.done() and not self.query.cancelling():
            self.query.cancel()
        self.local_id = self.active_id = self.depth_claim = None
        self.target_claim = None
        self.visual_turn = False
        await self.event('interrupt', id=rid, manual=manual, reason=reason)

    async def preempt(self, event_id, deadline_ms):
        active = time.monotonic() < self.priority_until
        self.priority_until = max(self.priority_until, deadline_ms / 1000)
        if not active or self.active_id:
            await self.interrupt(manual=False, reason='guidance_emergency')
            await self.event('guidance_preempted', event_id=event_id, valid_until_ms=deadline_ms)

    def may_speak(self, generation):
        return generation == self.generation and time.monotonic() >= self.priority_until

    def clear_target_context(self):
        self.router.distance_until = 0.0
        self.awaiting_target = self.visual_reference = None
        self.visual_subject = ''
        self.measured_target = None
        self.target_choice_prompt = 'target_which'

    async def set_vision(self, enabled):
        if self.vision != enabled:
            self.vision = enabled
            self.clear_target_context()
            if self.visual_turn:
                await self.interrupt(manual=False, reason='camera_changed')

    async def speak_local(self, prompt, turn, generation, from_asr, *, query_obstruction=False, correction=False,
                          prefix=None, suffix=None, target_claim=None, distance_m=None):
        if not self.may_speak(generation):
            return
        rid = f'local_{turn}_{generation}'
        self.local_id = self.active_id = rid
        await self.event('response', id=rid, turn=turn, source='local')
        if not self.may_speak(generation):
            return
        if query_obstruction:
            # 在控制消息完成后取一次当前事实，直到将 PCM 入队都不等待网络。
            fact = self.media.obstruction()
            prompt = 'obstruction_' + fact['status']
            if fact['status'] in ('clear', 'blocked'):
                self.depth_claim = (rid, fact['status'], turn, correction)
        if target_claim and not self.target_supported(target_claim, measure=distance_m is not None):
            prompt,prefix,suffix,target_claim='target_changed',None,None,None
            distance_m = None
            self.clear_target_context()
        self.target_claim = target_claim
        self.target_claim_measures = distance_m is not None
        if distance_m is not None:
            answer, pcm = distance_reply(distance_m, self.prompts, prefix)
            if suffix:
                answer += PROMPTS[suffix]
                pcm += self.prompts[suffix]
        else:
            answer = (PROMPTS[prefix] if prefix else '') + PROMPTS[prompt]
            pcm = (self.prompts[prefix] if prefix else b'') + self.prompts[prompt]
        first_ms = round((time.monotonic()-from_asr)*1000)
        # 同一播放器负责千问语音与固定回执。切换由会话代次控制。
        for offset in range(0,len(pcm),9600):
            self.player.push(rid, pcm[offset:offset+9600])
        self.player.finish(rid)
        target_reason=prompt if prompt in DISTANCE_FAILURES else {
            'target_uncertain':'target_uncertain_data','target_side':'target_heading','target_changed':'target_changed'}.get(prompt)
        if target_reason:
            self.last_unknown=(turn,rid,{'target_reason':target_reason})
        if query_obstruction:
            self.last_unknown = (turn, rid, fact) if fact['status'] == 'unknown' else None
            await self.event('obstruction_result', id=rid, turn=turn, **fact)
        elif correction:
            self.last_unknown = (turn, rid, None)
        if not self.may_speak(generation):
            return
        if distance_m is not None or (prompt in DISTANCE_FAILURES and self.visual_subject):
            # 对象仍明确时，缺深度的回执也可接续“现在呢”，下轮重新取帧。
            self.router.distance_until = time.monotonic() + 30
        if distance_m is not None and self.visual_subject and self.visual_reference is not None:
            # 聊天可以打断看景话题，但显式深度指令还能短暂接上刚测过的物体。
            self.measured_target = MeasuredTarget(self.visual_subject,self.visual_reference,turn,self.router.distance_until)
        await self.event('first_audio', id=rid, turn=turn, source='local', after_vad_ms=first_ms)
        if not self.may_speak(generation):
            return
        await self.event('answer', id=rid, text=answer, turn=turn, source='local')
        if self.may_speak(generation):
            await self.event('response_done', id=rid, status='completed', turn=turn, source='local')

    async def listen(self):
        answering_generation = None
        cleaner = MicrophoneFilter()
        def transcribe(pcm):
            return self.speech.accept(cleaner.process(pcm))

        async for pcm in self.media.chunks():
            speech_events = await asyncio.to_thread(transcribe, pcm)
            if self.device_check:
                # 限时设备检查走原收音、转写和监控，候选语句不记日志、不出盒。
                self.check_mic_bytes += len(pcm)
                continue
            for kind, value in speech_events:
                if kind == 'onset':
                    self.ignoring = self.local_id is not None
                    self.overlap = self.player.rid is not None
                    busy = self.active_id is not None or (self.query and not self.query.done())
                    answering_generation = self.generation if busy and not self.ignoring else None
                    if not self.ignoring and answering_generation is None:
                        await self.interrupt(manual=False)
                        self.turn += 1
                        await self.event('speech_started', turn=self.turn)
                elif kind == 'partial' and not self.ignoring and answering_generation is None:
                    await self.notify(dict(type='partial_text', text=value))
                elif kind == 'final':
                    if answering_generation is not None:
                        previous_generation, answering_generation = answering_generation, None
                        if (not self.may_speak(previous_generation)
                                or not clear_interruption(value.text,time.monotonic()<self.router.volume_until)):
                            await self.event('input_ignored',reason='unclear_overlap')
                            continue
                        if not stops_speech(value.text,during_playback=self.overlap):
                            await self.interrupt(manual=False, reason='user_interruption')
                            if not self.may_speak(previous_generation+1):
                                continue
                        self.turn+=1
                        await self.handle_turn(value)
                        continue
                    followup = self.ignoring and (
                        (self.last_unknown and asks_obstruction_reason(value.text))
                        or asks_measurable_chair(value.text,chair_context=chair_context_for(self.visual_subject))
                        or asks_nearest_chair(value.text)
                        or (self.last_unknown and self.visual_subject and time.monotonic()<self.router.distance_until
                            and same_distance_question(value.text))
                        or (self.awaiting_target and target_name_answer(value.text,self.visual_subject))
                        or (self.awaiting_target==Intent.LOCAL_DISTANCE and cancels_distance(value.text)))
                    repeat = (self.ignoring and self.target_claim_measures and self.visual_subject
                              and time.monotonic() < self.router.distance_until
                              and (same_distance_question(value.text) or cancels_distance(value.text)
                                   or (TARGET_CORRECTION.match(normalized(value.text))
                                       and target_name_answer(value.text,self.visual_subject))))
                    if followup or repeat:
                        await self.interrupt(manual=False, reason='distance_followup' if repeat else 'reason_followup')
                    if self.ignoring and (followup or repeat or stops_speech(value.text, during_playback=self.overlap)):
                        self.turn += 1
                        await self.handle_turn(value)
                    elif not self.ignoring:
                        await self.handle_turn(value)
                    self.ignoring = False
        raise MediaError('麦克风输入已结束。')

    async def handle_turn(self, utterance):
        turn, generation = self.turn, self.generation
        text = utterance.text.strip()
        if fragment(text):
            await self.event('input_ignored',reason='unfinished')
            await self.event('notice',text='这句没听完整，请再说一遍。')
            if self.awaiting_target==Intent.LOCAL_DISTANCE or time.monotonic()<self.router.distance_until:
                await self.speak_local('distance_clarify',turn,generation,utterance.final_at)
            return
        if getattr(utterance, 'first_pass', ''):
            await self.event('asr_tail_recovered',turn=turn,first=utterance.first_pass,final=text,
                             finalization_ms=getattr(utterance,'finalization_ms',None))
        decision_at = time.monotonic()
        previous = self.last_unknown
        self.last_unknown = None
        if self.measured_target and decision_at >= self.measured_target.expires_at:
            self.measured_target = None
        depth_request = asks_depth(text)
        saved_target = self.measured_target if depth_request and not self.visual_subject and self.vision else None
        decision = self.router.choose(text, during_playback=self.overlap,
                                      obstruction_context=previous is not None,
                                      chair_context=chair_context_for(self.visual_subject),
                                      target_context=bool(self.visual_subject or saved_target))
        stop_measuring = ((self.awaiting_target==Intent.LOCAL_DISTANCE or time.monotonic()<self.router.distance_until
                           or self.measured_target is not None)
                          and cancels_distance(text))
        if stop_measuring:
            decision = replace(decision, intent=Intent.STOP_SPEECH, tool=None, step=0)
        classify_ms = round((time.monotonic()-decision_at)*1000,3)
        if decision.intent == Intent.STOP_SPEECH:
            await self.interrupt(reason='voice_stop')
        await self.event('speech_stopped', turn=turn, speech_ms=utterance.speech_ms)
        if getattr(utterance,'finalization_ms',0):
            await self.event('asr_finalized',turn=turn,finalization_ms=utterance.finalization_ms)
        audio_window = getattr(utterance,'uncertain_audio_window',None)
        if (self.audio_source=='box_headset' and audio_window and decision.intent==Intent.CLOUD_CHAT
                and await speech_packet_error(audio_window)):
            await self.event('input_ignored',turn=turn,reason='uncertain_asr_with_sco_error')
            await self.speak_local('speech_retry',turn,generation,utterance.final_at)
            return
        if not text or not normalized(text):
            await self.event('notice', text='这句没听清，请再说一遍。')
            return
        if decision.intent == Intent.STOP_SPEECH:
            self.router.update(decision)
            await self.event('user_text', text=text, turn=turn)
            await self.event('intent_selected', turn=turn, route=str(decision.intent), tool=None,
                             during_playback=self.overlap, classify_ms=classify_ms)
            if stop_measuring:
                await self.event('notice',text='这次测距已结束，可以接着聊天。')
            return
        if self.overlap and decision.tool is not None:
            # 上一段云语音尚在耳机播放，防止回声直接修改音量。
            decision = replace(decision, intent=Intent.CLARIFY_VOLUME, tool=None, step=0)
        route = decision.intent
        group_deadline = self.router.distance_until
        # 只有已经在检查多椅、仍在追问期限内且未要求选定具体物体时，才能接续原组。
        had_chair_group = (not self.awaiting_target and self.visual_reference is None and
                          decision_at < group_deadline and bool(pending_chair_mode(self.visual_subject)))
        correction = (time.monotonic() < self.router.distance_until and self.visual_subject
                      and TARGET_CORRECTION.match(normalized(text)))
        selected = target_selection(text,self.visual_subject) if self.awaiting_target or correction else None
        if self.awaiting_target and self.target_choice_prompt=='target_chair_where' and selected:
            if not selected[1]:
                selected = (selected[0]+'椅子','椅子')
            elif selected[0] in target_path.CHAIR_NAMES:
                selected = None
        unclear_short = (route==Intent.CLOUD_CHAT and len(normalized(text)) <= 6 and not clear_interruption(text)
                         and normalized(text) not in ('你好','谢谢','再见','结束对话'))
        unnamed_repeat = (route==Intent.LOCAL_DISTANCE or self.awaiting_target==Intent.LOCAL_DISTANCE) and same_distance_question(text)
        if self.awaiting_target and self.target_choice_prompt=='distance_clarify' and decision_at>=group_deadline:
            self.target_choice_prompt='target_which'
        resume_group = (unnamed_repeat and route==Intent.LOCAL_DISTANCE and self.target_choice_prompt=='distance_clarify'
                        and decision_at < group_deadline and bool(pending_chair_mode(self.visual_subject)))
        if self.awaiting_target and not selected and (unclear_short or unnamed_repeat) and not resume_group:
            if unnamed_repeat and route==Intent.LOCAL_DISTANCE:
                self.awaiting_target = route
            await self.event('user_text',turn=turn,text=text)
            await self.event('intent_selected',turn=turn,route='clarify_target',tool=None)
            await self.speak_local(self.target_choice_prompt,turn,generation,utterance.final_at)
            return
        if selected and route in (Intent.CLOUD_CHAT,Intent.CLOUD_VISION):
            route = self.awaiting_target or Intent.LOCAL_DISTANCE
        self.visual_turn = route in (Intent.CLOUD_VISION,Intent.TARGET_PATH,Intent.LOCAL_DISTANCE,Intent.LOCAL_OBSTRUCTION)
        self.awaiting_target = None
        subject, self.visual_subject = self.visual_subject, ''
        reference, self.visual_reference = self.visual_reference, None
        if route != Intent.CLOUD_CHAT:
            self.measured_target = None
        if saved_target and route == Intent.LOCAL_DISTANCE:
            subject, reference = saved_target.subject, saved_target.reference
            await self.event('distance_context_restored',turn=turn,source_turn=saved_target.turn,target=subject)
        await self.event('user_text', text=text, turn=turn)
        tool = 'obstruction' if route == Intent.LOCAL_OBSTRUCTION else decision.tool
        await self.event('intent_selected', turn=turn, route=str(route), tool=tool,
                         classify_ms=classify_ms)
        if not self.may_speak(generation):
            return
        if route in (Intent.TARGET_PATH, Intent.LOCAL_DISTANCE):
            self.router.update(decision)
            question = selected[0] if selected else text
            self.query = asyncio.create_task(self.ask_target(question,subject,reference,turn,generation,
                                                            utterance.final_at,route,requested_name=selected[1] if selected else ''))
            self.jobs.add(self.query)
            self.query.add_done_callback(self.jobs.discard)
        elif route == Intent.CLARIFY_DISTANCE:
            self.router.update(decision)
            self.awaiting_target = Intent.LOCAL_DISTANCE
            self.target_choice_prompt = 'target_which'
            if had_chair_group and not depth_request and not re.search(
                    r'[左右]|[上下前后](?:边|面|方)|[这那](?:一)?把|靠|旁|色|第|另一|换',normalized(text)):
                # 问法没听清和物体尚待选择是两种澄清。允许再问距离，也仍可明确改选物体。
                self.target_choice_prompt = 'distance_clarify'
                self.router.distance_until = group_deadline
            self.visual_subject = subject
            self.visual_reference = reference
            await self.speak_local('target_which' if depth_request else 'distance_clarify',turn,generation,utterance.final_at)
        elif route == Intent.EXPLAIN_OBSTRUCTION:
            self.router.update(decision)
            source_turn, source_id, fact = previous
            prompt = obstruction_reason(fact)
            if prompt in DISTANCE_FAILURES:
                self.visual_subject, self.visual_reference = subject, reference
            await self.event('obstruction_explanation', turn=turn, source_turn=source_turn,
                             source_id=source_id, depth_seq=(fact or {}).get('depth_seq'), prompt=prompt)
            await self.speak_local(prompt, turn, generation, utterance.final_at)
        elif decision.tool:
            if self.audio_source=='computer':
                await self.event('notice',text='这轮用电脑播放，请在 Windows 里调整音量。')
                return
            tool_started=time.monotonic()
            result = await self.tools[decision.tool].execute(decision.step)
            await self.event('tool_result', turn=turn, id=f'{self.run_id}:{turn}',
                             tool=decision.tool, elapsed_ms=round((time.monotonic()-tool_started)*1000,1),
                             **asdict(result))
            self.router.update(decision, result.status in ('completed','at_min','at_max'))
            await self.speak_local(result.prompt, turn, generation, utterance.final_at)
        elif route in (Intent.CLARIFY_VOLUME,Intent.CLARIFY_ACTION,Intent.KEEP_VOLUME,Intent.CLARIFY_SAFETY):
            self.router.update(decision)
            await self.speak_local(str(route), turn, generation, utterance.final_at)
        elif route in (Intent.LOCAL_OBSTRUCTION, Intent.LOCAL_PASSAGE):
            self.router.update(decision)
            await self.speak_local('passage_unknown', turn, generation, utterance.final_at,
                                   query_obstruction=route == Intent.LOCAL_OBSTRUCTION)
        else:
            self.router.update(decision)
            previous = False
            take_picture = None
            prior_subject = ''
            if route == Intent.CLOUD_VISION:
                view_kind = visual_reference(text)
                previous = view_kind == 'history' or (view_kind == 'referent' and self.cloud.picture is not None)
                if previous and re.match(r'^(?:那(?:么)?)?[它他她](?:是|有|在|的|什么|长什么)',normalized(text)):
                    prior_subject = subject
                elif previous and reference is not None:
                    # 沿用旧图但改问另一物体，原图仍可核对，旧物体的框不能带过去。
                    reference = (reference[0],None)
                if previous and self.cloud.picture is None:
                    await self.speak_local('history_unavailable', turn, generation, utterance.final_at)
                    return
                if not previous:
                    if not self.vision or self.fresh_frame() is None:
                        prompt = 'frame_unavailable' if self.vision else 'vision_unavailable'
                        await self.speak_local(prompt, turn, generation, utterance.final_at)
                        return
                    take_picture = self.take_picture
            self.query = asyncio.create_task(self.cloud_turn(utterance, take_picture, previous, turn, generation, route,
                                                             prior_view=reference,prior_subject=prior_subject))
            self.jobs.add(self.query)
            self.query.add_done_callback(self.jobs.discard)

    def target_supported(self,claim, *, measure=False):
        camera=getattr(self.media,'rgbd',None) if self.vision else None
        return target_path.still_supported(claim,camera.target_frames() if camera else None,measure=measure)

    async def target_snapshot(self):
        if not self.vision:
            return None
        camera = getattr(self.media,'rgbd',None)
        batch = camera.target_frames() if camera else None
        if batch:
            return await asyncio.to_thread(target_path.snapshot,batch)
        frame = self.fresh_frame()
        if frame:
            return target_path.color_snapshot(frame, camera.session if camera else 'color')
        return None

    async def ask_target(self,text,subject,reference,turn,generation,started,route,*,requested_name=''):
        first = current = None
        measure = route == Intent.LOCAL_DISTANCE
        focus = ''
        target_label = ''
        reason = None
        checked_depth_seq = None
        depth_measurement = None
        comparison = None
        chair_mode = ''
        async def take_image():
            nonlocal first
            first=await self.target_snapshot()
            if (not self.vision or not self.may_speak(generation) or not first
                    or not 0<=time.monotonic_ns()-first['stamp']<500_000_000):
                raise target_path.MissingFrame()
            if measure and (first['depth_seq'] is None or ('raw' in first and not first['raw'].any())):
                raise target_path.MissingDepth()
            return first['jpeg']
        async def image_sent():
            await self.event('frame_sent',turn=turn,route=str(route),bytes=len(first['jpeg']),
                             observed_mono=first['stamp']/1e9,depth_seq=first['depth_seq'],
                             sha256=hashlib.sha256(first['jpeg']).hexdigest())
        try:
            clause = normalized(text)
            implicit = (same_distance_question(text) if measure else
                        bool(re.match(r'^(?:那|那么)?[它他她](?:会|是不是|会不会)?(?:挡|拦|离|距|有|多|几)',clause)))
            if measure and asks_measurable_chair(text,chair_context=chair_context_for(subject)):
                chair_mode = 'available'
                requested_name = '办公椅' if '办公椅' in clause else '椅子'
            elif measure and asks_nearest_chair(text):
                chair_mode = 'nearest'
                requested_name = '办公椅' if '办公椅' in clause else '椅子'
            elif measure and implicit:
                clause = '它离我多远'
                chair_mode = pending_chair_mode(subject) if reference is None else ''
                if chair_mode:
                    requested_name = '办公椅' if '办公椅' in subject else '椅子'
                    clause = subject
            elif measure:
                # “离我最近”描述对象。只从后面的“离我多远”等问距部分拆出名称。
                parts = re.split(r'(?:现在|目前)?(?:(?:距离?|离)(?:我|镜头|相机)(?!最[近远])|还有|在我前面)',
                                 clause,maxsplit=1)
                label = parts[0] if len(parts)==2 else re.sub(r'(?:多远|几米|多少米)(?:了|呢|啊|呀|吗)?$','',clause)
                label = distance_label(label)
                named = (label,requested_name) if requested_name else target_selection(
                    label,subject,explicitly_named=len(parts)==2)
                if not named:
                    self.awaiting_target = route
                    self.target_choice_prompt = 'target_which'
                    self.visual_subject,self.visual_reference = subject,reference
                    await self.event('target_clarification',turn=turn,reason='unresolved_name')
                    await self.speak_local('target_which',turn,generation,started)
                    return
                target_label,requested_name = named
                if NEAREST_CHAIR.fullmatch(target_label):
                    chair_mode = 'nearest'
                if target_label != label:
                    clause=clause.replace(label,target_label,1)
                    await self.event('distance_target_normalized',turn=turn,transcript=label,target=requested_name)
            if not subject and implicit:
                self.awaiting_target = route
                self.target_choice_prompt = 'target_which'
                await self.event('target_clarification',turn=turn,reason='no_prior_target')
                await self.speak_local('target_which',turn,generation,started)
                return
            if measure and requested_name in target_path.CHAIR_NAMES and target_path.bare_chair_question(clause) and re.search(
                    r'(?:两|二|三|四|五|几|多|[2-9])把[^，。；、]{0,8}椅',subject):
                self.awaiting_target = route
                self.target_choice_prompt = 'target_chair_where'
                self.visual_subject,self.visual_reference = subject,reference
                await self.event('target_clarification',turn=turn,reason='multiple_chairs_in_context')
                await self.speak_local(self.target_choice_prompt,turn,generation,started)
                return
            if self.fresh_frame() is None:
                await self.speak_local('frame_unavailable',turn,generation,started)
                return
            if implicit and not chair_mode:
                focus = target_path.main_subject(subject)
                if reference is not None and reference[1] is not None:
                    focus = subject
                elif not focus and target_path.parallel_targets(subject):
                    self.awaiting_target = route
                    self.target_choice_prompt = 'target_left_right'
                    self.visual_subject,self.visual_reference = subject,reference
                    await self.event('target_clarification',turn=turn,reason='parallel_targets',reference=subject)
                    await self.speak_local('target_left_right',turn,generation,started)
                    return
            if measure:
                # 深度已缺失时先在盒内答复。连接后取图时还要检查一次，覆盖中途断流。
                camera = getattr(self.media,'rgbd',None)
                batch = camera.target_frames() if camera else None
                latest = batch[1][-1] if batch and batch[1] else None
                checked_depth_seq = latest['depth_frame'] if latest else None
                if latest is None or not latest['raw'].any():
                    raise target_path.MissingDepth()
            await self.event('target_locating',turn=turn)
            options = {'chair_group':True} if chair_mode else {}
            selection = await target_path.locate(self.cloud.http,take_image,clause,subject,image_sent,focus=focus,**options)
            current = await self.target_snapshot()
            if chair_mode:
                comparison = await asyncio.to_thread(target_path.measure_chairs,first,current,selection,chair_mode,requested_name)
                selection,prompt = comparison['selection'],comparison['prompt']
            else:
                prompt = target_path.decide(first,current,selection,measure=measure)
            if prompt == 'target_which':
                reason = 'ambiguous_in_frame'
            elif prompt in ('target_center','target_side','target_uncertain','distance_measured','distance_unknown'):
                expected = requested_name or focus
                if expected and not target_path.matches_subject(selection['name'],expected,named=bool(requested_name)):
                    reason = 'requested_name_mismatch' if requested_name else 'focus_mismatch'
                    prompt = 'target_which'
                elif measure and prompt == 'target_uncertain':
                    prompt = 'distance_unknown'
            if (measure and implicit and not chair_mode and selection['state']=='found'
                    and prompt in ('distance_measured','distance_unknown')):
                if reference is None or not target_path.same_appearance(reference,first['rgb'],selection['box']):
                    prompt,reason='target_which','appearance_mismatch'
                elif (reference[1] is not None and target_path.object_noun(selection['name']) in target_path.CHAIR_NAMES
                      and target_path.overlap(reference[1],selection['box'])<.20):
                    # 位置是多椅场景的重要区分依据，颜色相近不能把另一把当作刚选中的椅子。
                    prompt,reason='target_which','chair_reference_mismatch'
            if (measure and prompt=='distance_unknown' and selection['state']=='found'
                  and current is not None and current['depth_seq'] is not None):
                depth_measurement = await asyncio.to_thread(target_path.target_depth_measurement,first,current,selection['box'])
                if depth_measurement is not None:
                    prompt = 'distance_measured'
                elif target_path.horizontal_edge(selection['box'],current['rgb']):
                    reason = 'frame_edge'
        except target_path.MissingFrame:
            prompt,selection='frame_unavailable',{}
        except target_path.MissingDepth:
            prompt,selection='distance_unknown',dict(state='depth_unavailable')
        except (CloudError, ClientError, OSError, TimeoutError, KeyError):
            prompt,selection='cloud_unavailable',{}
        except (ValueError,TypeError):
            prompt,selection='target_uncertain_data',{}
        if not self.may_speak(generation):
            return
        self.awaiting_target = route if prompt=='target_which' else None
        name=selection.get('name','')
        supported=selection.get('state')=='found' and prompt in ('target_center','target_side','target_uncertain','distance_measured','distance_unknown')
        retain = prompt=='target_which' or (selection.get('state')=='depth_unavailable' and implicit)
        # 保存用户用来区分椅子的位置，后面的“离我多远”才会指回同一把。
        chair_label = target_label if requested_name in target_path.CHAIR_NAMES and not target_path.bare_chair_question(target_label) else ''
        self.visual_subject=(focus or chair_label or name) if supported else (subject if retain else '')
        self.visual_reference=(current['rgb'],selection['box']) if supported and current else (
            reference if retain else None)
        if comparison and comparison['prefix']:
            self.visual_subject=PROMPTS[comparison['prefix']].rstrip('。')
        elif chair_mode and prompt in ('distance_edge','chairs_unmeasured','distance_unknown'):
            self.visual_subject = ('离我最近的那把' + requested_name if chair_mode=='nearest'
                                   else '哪把' + requested_name + '能测出距离')
            self.visual_reference = None
        claim=None
        distance_m=None
        if prompt in ('target_center','target_side','distance_measured'):
            item = comparison['surface'] if comparison else (depth_measurement or target_path.unique_surface(
                selection['box'],current['candidates'],target_path.TARGET_OVERLAP))
            claim=(current,item)
            if measure:
                distance_m=claim[1]['range_m']
        choices = selection.get('choices', [])
        spoken = target_path.choice_prompt(subject,focus,choices) if reason=='ambiguous_in_frame' else prompt
        if reason=='ambiguous_in_frame' and requested_name in target_path.CHAIR_NAMES and spoken=='target_which':
            spoken = 'target_chair_where'
        if reason=='requested_name_mismatch':
            spoken = target_path.choice_prompt(requested_name+'、'+name,'',[])
        if reason=='chair_reference_mismatch':
            spoken = 'target_chair_where'
        if reason=='frame_edge':
            spoken = (target_path.chair_edge_prompt([selection['box']],current['rgb'].shape[1])
                      if target_path.object_noun(name) in target_path.CHAIR_NAMES else 'distance_edge')
        if comparison and prompt in ('distance_edge','chairs_unmeasured'):
            checks = comparison['checks']
            if checks and all(c.get('reason') in ('frame_edge','depth_unmatched') for c in checks):
                spoken = target_path.chair_edge_prompt([c['box'] for c in checks],current['rgb'].shape[1],prompt)
        if prompt=='target_which':
            self.target_choice_prompt = spoken
        await self.event('target_result',turn=turn,object_name=name, prompt=prompt, focus=focus,
                         spoken_prompt=spoken, choices=choices,
                         selection_state=selection.get('state'), clarification_reason=reason,
                         initial_surface=target_path.surface_evidence(first,selection.get('box')),
                         current_surface=target_path.surface_evidence(current,selection.get('box')),
                         reference=subject, requested_name=requested_name, box=selection.get('box'),
                         depth_seq=first.get('depth_seq') if first else checked_depth_seq,
                         verified_depth_seq=current.get('depth_seq') if claim else None, distance_m=distance_m,
                         distance_method=(comparison['method'] if comparison else
                                          ('target_depth' if depth_measurement else 'floor_surface')) if distance_m is not None else None,
                         chair_comparison=({'mode':chair_mode,'checks':comparison['checks'],
                                           'ranking_confirmed':comparison['ranking_confirmed']} if comparison else None))
        noun = target_path.object_noun(name)
        carton = noun.endswith(('纸箱','纸盒','纸箱子')) or (noun == '箱子' and '纸箱' in (subject+text))
        prefix = 'target_carton' if carton else ('target_chair' if noun in target_path.CHAIR_NAMES else None)
        await self.speak_local(spoken,turn,generation,started,target_claim=claim,distance_m=distance_m,
                               prefix=comparison['prefix'] if comparison else (prefix if supported else None),
                               suffix=comparison['suffix'] if comparison else None)

    def fresh_frame(self):
        frame = self.media.frame() if self.vision else None
        if frame and 0 <= time.monotonic() - frame[0] < .8 and 0 < len(frame[1]) <= 192 * 1024:
            return frame
        return None

    async def take_picture(self):
        until = time.monotonic() + .4
        while self.vision:
            frame = self.fresh_frame()
            if frame and frame[0] > self.last_picture_stamp:
                return frame
            if time.monotonic() >= until:
                break
            await asyncio.sleep(.04)
        return None

    async def cloud_turn(self, utterance, take_picture, previous, turn, generation, route, *,
                         prior_view=None, prior_subject=''):
        rid = None
        first = True
        description = ''
        picture_frame = None
        supplied_until = None
        longest_gap = 0.0
        packet_count = 0

        async def capture_view():
            nonlocal picture_frame
            picture_frame=await take_picture()
            return picture_frame

        async def handle(reply, *, cancelled=False):
            nonlocal rid, first, description, supplied_until, longest_gap, packet_count
            kind = reply['type']
            if cancelled:
                r = reply['response']
                await self.event('response_done', id=r['id'], status=r.get('status'), turn=turn, source='cloud')
                return
            if not self.may_speak(generation):
                return
            if kind == 'routed_to_cloud':
                self.cloud_state = 'connected'
                picture = reply.get('picture')
                if picture:
                    self.last_picture_stamp = picture['observed_mono']
                await self.event('cloud_routed', turn=turn, route=str(route), audio_bytes=len(utterance.pcm))
                if picture:
                    await self.event('frame_sent', turn=turn, **picture)
                elif reply.get('previous'):
                    await self.event('frame_reused', turn=turn, **reply['previous'])
            elif kind == 'response.created':
                rid = self.active_id = reply['response']['id']
                await self.event('response', id=rid, turn=turn, source='cloud')
            elif kind == 'response.audio.delta':
                raw = base64.b64decode(reply['delta'], validate=True)
                if reply.get('response_id') != rid or rid in self.discard or rid is None:
                    self.drop_bytes += len(raw)
                    return
                if first:
                    first=False
                    await self.event('first_audio',id=rid,turn=turn,source='cloud',
                                     after_vad_ms=round((time.monotonic()-utterance.final_at)*1000))
                if self.may_speak(generation) and self.active_id == rid:
                    now = time.monotonic()
                    if supplied_until is not None:
                        longest_gap = max(longest_gap, now-supplied_until)
                    supplied_until = max(now,supplied_until or now) + len(raw)/48000
                    packet_count += 1
                    self.player.push(rid,raw)
                else:
                    self.drop_bytes += len(raw)
            elif kind == 'response.audio_transcript.done' and reply.get('response_id') == rid:
                description = reply.get('transcript','')
                await self.event('answer', id=rid, text=reply.get('transcript',''), turn=turn, source='cloud')
            elif kind == 'response.done':
                r = reply['response']
                status=r.get('status')
                if status != 'completed':
                    raise CloudError(status or 'response_incomplete')
                if route == Intent.CLOUD_VISION and self.cloud.picture:
                    self.visual_subject = prior_subject if previous and prior_subject else description[:350]
                    if picture_frame:
                        captured=target_path.color_snapshot(picture_frame,'conversation')
                        self.visual_reference=(captured['rgb'],None) if captured else None
                    elif previous:
                        self.visual_reference=prior_view
                self.player.finish(r['id'])
                await self.event('response_done', id=r['id'], status=status, turn=turn,
                                 usage=r.get('usage') or {}, source='cloud')

        try:
            self.cloud_state = 'connecting'
            sent = await self.cloud.ask(utterance.pcm, capture_view if take_picture else None, previous, handle)
            if not sent:
                self.cloud_state = 'idle'
                await self.speak_local('history_unavailable' if previous else 'frame_unavailable',
                                       turn, generation, utterance.final_at)
        except CloudError as error:
            if generation == self.generation:
                self.cloud_state = 'unavailable'
                self.player.clear()
                await self.event('cloud_error', turn=turn, reason=str(error))
                await self.speak_local('cloud_unavailable',turn,generation,utterance.final_at)
        except (MediaError,ValueError) as error:
            self.problem=MediaError(str(error))
        finally:
            if packet_count:
                await self.event('cloud_audio_supply',turn=turn,id=rid,packets=packet_count,
                                 max_supply_gap_ms=round(longest_gap*1000,1))

    async def correct_obstruction(self, turn, generation, repeated):
        # 先撤回，再给深度最多三帧的时间分清新遮挡和暂时失效。
        if not repeated:
            until = time.monotonic() + .25
            while self.may_speak(generation) and self.media.obstruction()['status'] == 'unknown' and time.monotonic() < until:
                await asyncio.sleep(.04)
        await self.speak_local('obstruction_unknown', turn, generation, time.monotonic(),
                               query_obstruction=not repeated, correction=True)

    async def guard_audio(self):
        while True:
            await self.media.guard()
            await asyncio.sleep(.3)

    async def monitor(self):
        while True:
            await asyncio.sleep(.04)
            if self.problem:
                raise self.problem
            if self.audio_source=='computer':
                await self.player.flush()
            receipt = self.player.poll()
            if receipt:
                if receipt['id'] == self.local_id:
                    self.local_id = self.depth_claim = None
                    self.target_claim = None
                if receipt['id'] == self.active_id:
                    self.active_id = None
                await self.event('playback_drained', **receipt)
            if self.vision:
                self.media.frame()
            if self.target_claim and not self.target_supported(self.target_claim,measure=self.target_claim_measures):
                self.visual_subject=''
                self.visual_reference=None
                generation=self.generation+1
                await self.interrupt(manual=False,reason='depth_changed')
                await self.speak_local('target_changed',self.turn,generation,time.monotonic())
            if self.depth_claim:
                rid, status, turn, repeated = self.depth_claim
                fact = self.media.obstruction()
                if fact['status'] != status:
                    next_generation = self.generation + 1
                    await self.interrupt(manual=False, reason='depth_changed')
                    await self.event('obstruction_revoked', id=rid, turn=turn, prior=status, **fact)
                    job = asyncio.create_task(self.correct_obstruction(turn, next_generation, repeated))
                    self.jobs.add(job)
                    job.add_done_callback(self.jobs.discard)
            depth = self.media.depth_health() if self.vision and hasattr(self.media, 'depth_health') else 'off'
            cloud = self.cloud_state
            if cloud == 'connected' and (not self.cloud.ws or self.cloud.ws.closed or self.cloud.reader.done()):
                cloud = 'unavailable'
            if self.health != (depth, cloud):
                self.health = depth, cloud
                await self.event('capabilities', local='ready', depth=depth, cloud=cloud)

    async def run(self, vision):
        self.vision = vision
        folder = WORK/'results'/self.run_id
        folder.mkdir(mode=0o700, parents=True)
        self.log = (folder/'events.jsonl').open('x', encoding='utf-8')
        tasks = []
        stage = '本地转写模型和固定语音加载'
        exit_reason = 'completed'
        try:
            await self.event('starting',run_id=self.run_id,model=MODEL,mode=self.capture_mode,vision=vision,
                             device_check=self.device_check,audio_source=self.audio_source)
            recognizer, self.prompts = await asyncio.to_thread(resources)
            stage = '语音活动检测初始化'
            self.speech = await asyncio.to_thread(LocalSpeech, recognizer, ASR_MODEL, ASR_MODELS/'silero_vad.onnx')
            stage = '电脑音频与相机初始化' if self.audio_source=='computer' else '耳机和相机初始化'
            device_start = time.monotonic()
            if self.device_check:
                await asyncio.wait_for(self.media.start(vision), timeout=8)
            else:
                await self.media.start(vision)
            if not self.fixture and self.audio_source=='box_headset':
                await self.event('headset_ready', **self.media.transport)
            stage = '盒端播放器初始化'
            sink = self.media.routes.get('Audio/Sink')
            self.tools = {'volume': VolumeTool(sink)}
            self.player = self.media.player if self.audio_source=='computer' else Player(sink, muted=self.fixture)
            async with ClientSession(timeout=ClientTimeout(total=None, sock_connect=6)) as http:
                self.cloud = CloudVoice(http)
                tasks = [asyncio.create_task(self.listen(), name='麦克风收音与转写'),
                         asyncio.create_task(self.monitor(), name='播放器和深度状态检查'),
                         asyncio.create_task(self.guard_audio(), name='设备占用和耳机连接检查')]
                if not self.fixture:
                    tasks.append(asyncio.create_task(listen_emergencies(self.preempt), name='紧急播报监听'))
                try:
                    stage = '对话就绪通知'
                    await self.event('ready', model=MODEL, run_id=self.run_id, asr=ASR_MODEL)
                    limit = max(0, 8 - (time.monotonic()-device_start)) if self.device_check else 600
                    done, _ = await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED,timeout=limit)
                    for task in tasks:
                        if task in done:
                            stage = task.get_name()
                            task.result()
                    if not done and self.device_check:
                        exit_reason = 'device_check_complete'
                        await self.event('device_check_complete', mic_bytes=self.check_mic_bytes,
                                         run_id=self.run_id, depth=self.health[0] if self.health else 'unavailable')
                    elif not done:
                        exit_reason = 'time_limit'
                        await self.event('notice',text='本轮已到十分钟，点击开始可继续。')
                finally:
                    for task in tasks:
                        task.cancel()
                    self.player.clear()
                    self.media.close()
                    jobs = list(self.jobs)
                    for job in jobs:
                        if not job.done() and not job.cancelling():
                            job.cancel()
                    await asyncio.gather(*tasks,*jobs,return_exceptions=True)
                    await self.cloud.close()
        except asyncio.CancelledError:
            exit_reason = 'cancelled'
            raise
        except Exception as error:
            exit_reason = 'error'
            # 只记录代码位置和错误分类。标识符可对上网页报错，不需要录制现场音视频。
            frames = traceback.extract_tb(error.__traceback__)
            where = [f'{Path(f.filename).name}:{f.lineno}:{f.name}' for f in frames]
            kind = type(error).__name__
            code = getattr(error,'errno',None)
            reference = self.run_id.rsplit('_',1)[-1]
            await self.event('session_error', stage=stage, error_type=kind, errno=code,
                             where=where, reference=reference, vision=vision)
            if isinstance(error,MediaError):
                await self.event('device_error',message=str(error))
                raise
            raise MediaError(f'{stage}失败（{kind}，记录 {reference}）。') from error
        finally:
            if self.player:
                self.player.clear()
            self.media.close()
            try:
                await self.event('ended',run_id=self.run_id,reason=exit_reason,
                                 discarded_bytes=self.drop_bytes,raw_media_saved=False,
                                 consumer_busy_max_ms=getattr(self.media,'capture_busy_max_ms',None))
            finally:
                self.log.close()
                self.log=None
