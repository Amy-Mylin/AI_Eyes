"""原图回答的依据与实际交付内容不能被当前相机期限或旧名称替代。"""
import asyncio
from concurrent.futures import Future
import time
import types
import unittest
from pathlib import Path
import sys

import numpy as np
from acceptance_runtime import AcceptanceRun
from contract_output import ContractOutput
from policy import NoticePolicy
from scene_question import SceneQuestion

app_dir = Path(__file__).resolve().parents[1] / 'a_eyes'
sys.path.insert(0, str(app_dir if app_dir.is_dir() else Path('/home/mylin/Desktop/A_Eyes')))
from dialogue import Dialogue
from question_answer import QuestionAnswer, local_reply, spatial_reply, spoken_chat_reply, spoken_overview, uses_camera


class Client:
    instance_id='delivery-test'
    clock_id='clock'
    evidence_mode='replay'
    def __init__(self):self.sent=[]
    async def publish(self,messages):self.sent.extend(messages)


class Scene:
    def __init__(self):self.history=[];self.cancelled=False;self.begun=[]
    def begin_delivery(self,answer):self.begun.append(answer)
    def lost_delivery_source(self,answer,started):return False
    def remember_completed(self,answer):self.history.append(answer['text'])
    def cancel(self):self.cancelled=True


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    def test_current_weather_answers_immediately_without_camera_or_model(self):
        scene = QuestionAnswer.__new__(QuestionAnswer)
        SceneQuestion.__init__(scene, None, '')
        self.addCleanup(scene.executor.shutdown)
        for question in ('今天天气怎么样', '明天会下雨吗', '现在气温多少度？', '帮我查一下今天的天气预报'):
            scene.ask(question)
            answer = scene.update(None, None)
            self.assertEqual(answer['text'], '我现在查不到实时天气。')
            self.assertEqual(answer['source'], 'voice_only')
            self.assertIsNone(scene.future)
        for question in ('为什么雨后会有彩虹', '天气预报是怎么做出来的', '把今天天气怎么样翻译成英文'):
            self.assertIsNone(local_reply(question))

    def test_open_chat_and_revisions_require_no_image(self):
        for text in ('帮我想一句简短的自我介绍', '再短一点', '换个更口语的说法',
                     '把刚才的描述再说一次', '比较一下北京和上海', '今天几号',
                     '一个月多少钱', '帮我找个合适的说法', '你看看这个点子行不行',
                     '前方是什么意思？', '太阳是什么颜色'):
            self.assertFalse(uses_camera(text), text)
        for text in ('前方有什么', '前方有没有椅子', '请告诉我前面有什么东西',
                     '这是什么', '墙壁是什么颜色', '那个背包是什么颜色',
                     '我说的是画面左边那个是什么', '请读一下这块牌子的字', '读一下牌子',
                     '这两张照片有什么区别', '帮我看看这个标签'):
            self.assertTrue(uses_camera(text), text)

    async def test_chat_answer_can_start_without_a_camera_frame(self):
        calls = []
        def complete(prompt, *, images, **options):
            calls.append((prompt, images))
            return '大家好，我是林晓。'
        scene = QuestionAnswer.__new__(QuestionAnswer)
        SceneQuestion.__init__(scene, types.SimpleNamespace(complete=complete), '')
        self.addCleanup(scene.executor.shutdown)
        scene.chat = types.SimpleNamespace(build_prompt=lambda question: question)
        question = '换个更口语的说法'
        scene.ask(question)
        scene.update(None, None)
        scene.future.result(timeout=1)
        answer = scene.update(None, None)
        self.assertEqual(calls, [(question, [])])
        self.assertEqual(answer['source'], 'voice_only')
        self.assertEqual(answer['text'], '大家好，我是林晓。')

    async def test_model_retry_is_consumed_once_without_sending_audio_or_history(self):
        scene = QuestionAnswer.__new__(QuestionAnswer)
        SceneQuestion.__init__(scene, None, '')
        self.addCleanup(scene.executor.shutdown)
        client = Client()
        output = ContractOutput(client, lambda value: None)
        run = AcceptanceRun()
        voice = types.SimpleNamespace(dialogue=Dialogue())
        for text in ('[NO_REPLY]', '刚才没听清，请再说一次。', '刚才没听清，请重新说一遍！'):
            scene.current = dict(id='q',question='残句',visual=False,source='voice_only')
            scene.future = Future()
            scene.future.set_result(text)
            voice.dialogue.question('残句')
            self.assertIsNone(await run.update_answer(output,scene,voice,None,None))
            self.assertIsNone(await run.update_answer(output,scene,voice,None,None))
            self.assertIsNone(scene.current)
            self.assertFalse(client.sent)
            self.assertEqual(voice.dialogue.accept('这是什么'), dict(action='ask', question='这是什么'))
        for text in ('当前看不清前方。','你是想问前方有什么吗？','前方有障碍物。','我是小鹿。'):
            self.assertEqual(spoken_chat_reply(text), text)
        self.assertEqual(spoken_chat_reply('我是小鹿。刚才没听清，请再说一次。'), '我是小鹿。')

    def test_spoken_overview_compacts_valid_names_and_preserves_uncertainty(self):
        self.assertEqual(spoken_overview('["黑色显示器","显示器","米色背包"]', uncertain=False),
                         '画面里有黑色显示器和米色背包。')
        self.assertEqual(spoken_overview('["楼梯"]', uncertain=True), '画面里好像有楼梯。')
        self.assertEqual(spoken_overview('["画面里有书包"]', uncertain=False), '画面里有书包。')
        for raw in ('不是JSON', '["看不清"]', '["场地是室内","路面是白色墙壁"]',
                    '["可以通行"]', '["红色","米色"]'):
            self.assertEqual(spoken_overview(raw, uncertain=False), '当前看不清是什么。')

    async def test_only_the_current_non_live_answer_is_renewed_during_frame_gap(self):
        client = Client()
        output = ContractOutput(client, lambda value: None)
        run = AcceptanceRun()
        scene = Scene()
        answer = dict(text='刚才画面里有椅子。', key=('scene','one','snapshot'),
                      basis='snapshot', source='original')
        authorized = True
        worker = asyncio.create_task(output.keep_dialogue(lambda current: authorized and current is answer))
        try:
            await run.deliver_answer(output, scene, None, answer, {})
            await asyncio.sleep(1.2)
            messages = [item['data'] for item in client.sent]
            self.assertGreater(len(messages), 2)
            self.assertEqual(len({d['event_id'] for d in messages}), 1)
            self.assertTrue(all(b['valid_until_mono_ms']-a['valid_until_mono_ms'] < 500
                                for a,b in zip(messages, messages[1:])))
            authorized = False
            count = len(client.sent)
            await asyncio.sleep(.35)
            self.assertEqual(len(client.sent), count)
            await output.cancel('user_pause')
            authorized = True
            stamp = time.monotonic_ns()
            fact = dict(sourceRef='live-frame', observedNs=stamp, deadlineNs=stamp+500_000_000)
            await output.maintain('前方有障碍物。', ('observation','box'), fact)
            count = len(client.sent)
            await asyncio.sleep(.55)
            self.assertEqual(len(client.sent), count)
            self.assertEqual(client.sent[-1]['data']['valid_until_mono_ms'], fact['deadlineNs']//1_000_000)
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

    async def test_expired_current_description_gets_one_status_after_started(self):
        run = AcceptanceRun()
        scene = SceneQuestion(types.SimpleNamespace(complete=lambda *a, **k: '["椅子"]'), '')
        self.addCleanup(scene.executor.shutdown)
        output = ContractOutput(Client(), lambda value: None)
        scene.ask('前方有什么')
        stamp = time.monotonic_ns()
        frame = dict(observed_ns=stamp, rgb=np.zeros((64,64,3), np.uint8))
        scene.update(frame, 'old')
        scene.future.result(timeout=1)
        answer = scene.update(frame, 'old')
        deadline = stamp+500_000_000
        await run.deliver_answer(output, scene, None, answer,
                                 dict(sourceRef='old', observedNs=stamp, deadlineNs=deadline))
        event = output.active['id']
        await output.receipt(dict(data=dict(source_event_id=event, state='started')))
        await output.receipt(dict(data=dict(source_event_id=event, state='cancelled',
                                            occurred_mono_ms=deadline//1_000_000+1)))
        notice = await run.update_answer(output, scene, None, None, None)
        self.assertEqual(notice['text'], '画面已变化，请重新观察。')
        self.assertEqual(notice['basis'], 'status')
        await run.deliver_answer(output, scene, None, notice, {})
        await output.receipt(dict(data=dict(source_event_id=output.active['id'], state='completed')))
        self.assertIsNone(await run.update_answer(output, scene, None, None, None))
        self.assertIsNone(scene.current)

    async def test_snapshot_plays_once_and_records_what_was_actually_said(self):
        client=Client();output=ContractOutput(client,lambda x:None)
        run=AcceptanceRun();scene=Scene()
        completed=[]
        voice=types.SimpleNamespace(dialogue=types.SimpleNamespace(completed=completed.append))
        now=time.monotonic_ns()
        old=dict(observedNs=now-2_000_000_000,deadlineNs=now-1_500_000_000,sourceRef='expired_camera')
        answer=dict(text='刚才画面里有椅子。',key=('scene','q1','snapshot'),source='original',basis='snapshot')
        self.assertEqual(await run.deliver_answer(output,scene,voice,answer,old),'pending')
        event=output.active['id']
        await output.receipt(dict(data=dict(source_event_id=event,state='completed')))
        self.assertEqual(await run.deliver_answer(output,scene,voice,answer,old),'completed')
        self.assertEqual(scene.history,['刚才画面里有椅子。'])
        self.assertEqual(completed,['answer'])
        self.assertTrue(scene.cancelled)
        self.assertEqual(len([m for m in client.sent if m['type']=='guidance.event']),1)

    async def test_current_visual_answer_still_rejects_expired_observation(self):
        client=Client();output=ContractOutput(client,lambda x:None)
        run=AcceptanceRun();scene=Scene()
        now=time.monotonic_ns()
        old=dict(observedNs=now-2_000_000_000,deadlineNs=now-1_500_000_000,sourceRef='expired')
        answer=dict(text='我看到椅子。',key=('scene','q2','current'),source='original',basis='current_view')
        self.assertEqual(await run.deliver_answer(output,scene,None,answer,old),'stale')
        self.assertFalse(scene.history)
        self.assertFalse(client.sent)

    async def test_spatial_questions_bypass_model_and_camera(self):
        class NoModel:
            def complete(self, *args, **kwargs):
                raise AssertionError('固定答复不应调用模型')

        scene = QuestionAnswer.__new__(QuestionAnswer)
        SceneQuestion.__init__(scene, NoModel(), '')
        self.addCleanup(scene.executor.shutdown)
        for question in ('现在我能走吗', '前面能过去吗', '前面安全吗', '我该往哪边绕',
                         '我能从左边过去吗', '前方有什么，能走吗', '能过吗'):
            scene.ask(question)
            self.assertEqual(scene.update(None, None)['text'], '我还不能判断这里能否通行。')
        for question in ('这个箱子离我多远', '这个障碍离我几米', '多远？'):
            scene.ask(question)
            self.assertEqual(scene.update(None, None)['text'], '现在还不能确认距离。')
        self.assertIsNone(spatial_reply('前方有什么'))
        self.assertIsNone(spatial_reply('你叫什么名字'))

    async def test_view_change_before_or_after_playback_receipt(self):
        async def scenario(receipt):
            run = AcceptanceRun()
            scene = SceneQuestion(types.SimpleNamespace(complete=lambda *a, **k: '["椅子"]'), '')
            self.addCleanup(scene.executor.shutdown)
            output = ContractOutput(Client(), lambda value: None)
            scene.ask()
            stamp = time.monotonic_ns()
            frame = dict(observed_ns=stamp, rgb=np.zeros((64, 64, 3), np.uint8))
            scene.update(frame, 'old')
            scene.future.result(timeout=1)
            answer = scene.update(frame, 'old')
            fact = dict(sourceRef='old', observedNs=stamp, deadlineNs=stamp+500_000_000)
            self.assertEqual(await run.deliver_answer(output, scene, None, answer, fact), 'pending')
            if receipt:
                await output.receipt(dict(data=dict(source_event_id=output.active['id'], state=receipt)))
            changed = dict(frame, rgb=np.full_like(frame['rgb'], 255))
            return await run.update_answer(output, scene, None, changed, 'new')

        self.assertEqual((await scenario('queued'))['basis'], 'snapshot')
        self.assertEqual((await scenario('started'))['text'], '画面已变化，请重新观察。')
        self.assertIsNone(await scenario('completed'))

    async def test_notice_at_reply_boundary_uses_current_target_and_plays_once(self):
        run = AcceptanceRun()
        client = Client()
        output = ContractOutput(client, lambda value: None)
        core = types.SimpleNamespace(policy=NoticePolicy())
        voice = types.SimpleNamespace(dialogue=types.SimpleNamespace(
            status=lambda: 'listening', completed=lambda kind: None))
        scene = Scene()
        answer = dict(text='我是小鹿。', source='voice_only', key=('scene', 'question', '我是小鹿。'))

        async def frame(object_id, answer=None):
            stamp = max(time.monotonic_ns(), core.policy.last_time + 1)
            fact = dict(session='test', sourceEpoch=1, sourceRef='fresh', observedNs=stamp,
                        deadlineNs=stamp+500_000_000, status='blocked' if object_id else 'clear')
            decision = core.policy.update(fact, object_id=object_id, now_ns=stamp)
            return await run.deliver_observation(output, core, scene, voice, answer,
                                                 fact, decision, decision['text'])

        self.assertEqual((await frame(None, answer))[1], 'pending')
        reply_id = output.active['id']
        await frame('brief-obstacle', answer)
        self.assertEqual(output.active['id'], reply_id)
        await output.receipt(dict(data=dict(source_event_id=reply_id, state='completed')))
        scene.update = lambda *_: None
        await run.update_answer(output, scene, voice, None, None)
        self.assertEqual(await frame(None), (None, None))
        self.assertEqual(await frame('new-box'), ('前方有障碍物。', 'pending'))
        notice_id = output.active['id']
        await output.receipt(dict(data=dict(source_event_id=notice_id, state='completed')))
        self.assertEqual((await frame('new-box'))[1], 'completed')
        self.assertEqual(await frame('new-box'), (None, None))

    async def test_round_reset_discards_commands_and_ui_state(self):
        run = AcceptanceRun(foundation=True)
        run.commands.put_nowait('end')
        run.query_text = '上轮回答'
        run.epoch = 5
        run.state['completed_count'] = 3
        run.reset_round()
        self.assertTrue(run.commands.empty())
        self.assertIsNone(run.query_text)
        self.assertNotIn('completed_count', run.state)
        self.assertEqual(run.epoch, 1)
        self.assertTrue(run.foundation)


if __name__=='__main__':unittest.main()
