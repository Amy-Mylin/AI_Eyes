"""欢迎、完整唤醒证据、同句保留、免唤醒窗口和播报回声的回归。"""
from pathlib import Path
import sys
import unittest
import tempfile
import types

local=Path(__file__).resolve().parents[1]/'a_eyes'
sys.path.insert(0,str(local if local.exists() else Path('/home/mylin/Desktop/A_Eyes')))
from dialogue import Dialogue
from voice_session import VoiceSession
from voice_input import IntentDelivery


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.now=[20.0]
        self.gate=Dialogue(lambda:self.now[0])

    def test_welcome_must_finish(self):
        self.assertIsNone(self.gate.accept('小鹿',keyword_hit=True))
        self.gate.completed('welcome')
        self.assertEqual(self.gate.accept('小鹿',keyword_hit=True)['action'],'wake_ack')

    def test_short_asr_omission_needs_independent_keyword(self):
        self.gate.completed('welcome')
        self.assertIsNone(self.gate.accept('小'))
        self.assertEqual(self.gate.accept('小',keyword_hit=True)['action'],'wake_ack')

    def test_double_is_one_wake(self):
        self.gate.completed('welcome')
        self.assertEqual(self.gate.accept('小鹿小鹿',keyword_hit=True),dict(action='wake_ack'))

    def test_real_double_wake_truncation_survives_a_missed_keyword(self):
        for text in ('小鹿小', '小鹿小鹿'):
            self.gate.completed('welcome')
            self.assertIsNone(self.gate.accept(text, own_speech=True))
            self.assertEqual(self.gate.accept(text), dict(action='wake_ack'))
        self.gate.completed('welcome')
        self.assertIsNone(self.gate.accept('不要叫小鹿小鹿'))
        self.assertIsNone(self.gate.accept('小鹿小鹿前方有什么'))

    def test_standalone_alias_wakes_in_standby_and_after_followup_expiry(self):
        self.assertIsNone(self.gate.accept('小度小度'))
        self.gate.completed('welcome')
        self.assertIsNone(self.gate.accept('小度小度', own_speech=True))
        self.assertEqual(self.gate.accept('小度小度'), dict(action='wake_ack'))
        self.gate.completed('ack')
        self.assertIsNone(self.gate.accept('小度小度', own_speech=True))
        self.assertEqual(self.gate.accept('小度小度'), dict(action='wake_ack'))
        self.gate.completed('ack')
        self.now[0] += 10.1
        self.assertEqual(self.gate.accept('小度小度', speech_start=self.now[0]), dict(action='wake_ack'))

    def test_same_sentence_keeps_question(self):
        self.gate.completed('welcome')
        self.assertEqual(self.gate.accept('小路，前方有什么',keyword_hit=True),dict(action='ask',question='前方有什么'))

    def test_road_mention_and_echo_rejected(self):
        self.gate.completed('welcome')
        self.assertIsNone(self.gate.accept('这条小路怎么走',keyword_hit=True))
        self.assertIsNone(self.gate.accept('小鹿',keyword_hit=True,own_speech=True))

    def test_followup_expires(self):
        self.gate.completed('ack')
        self.assertEqual(self.gate.accept('前方有什么')['action'],'ask')
        self.gate.completed('answer')
        self.now[0]+=11
        self.assertIsNone(self.gate.accept('前方有什么'))

    def test_followup_uses_the_start_of_the_recorded_speech(self):
        self.gate.completed('answer')
        self.now[0] += 10.439
        self.assertEqual(self.gate.status(), 'waiting')
        self.assertIsNone(self.gate.accept('墙壁是什么颜色', speech_start=30.01))
        self.assertIsNone(self.gate.accept('墙壁是什么颜色', speech_start=19.8))
        self.assertEqual(self.gate.accept('墙壁是什么颜色', speech_start=28.347),
                         dict(action='ask', question='墙壁是什么颜色'))

    def test_wake_prefix_requires_sound_and_preserves_the_question(self):
        self.gate.completed('welcome')
        self.assertIsNone(self.gate.accept('小度小度前方有什么'))
        self.assertIsNone(self.gate.accept('不要叫小度小度', keyword_hit=True))
        self.assertEqual(self.gate.accept('小度小度', keyword_hit=True)['action'], 'wake_ack')
        self.assertEqual(self.gate.accept('小度小度前方有什么', keyword_hit=True),
                         dict(action='ask', question='前方有什么'))

    def test_mixed_repeated_call_consumes_both_names(self):
        for words in ('小路小度', '小路，小度', '小度小鹿'):
            self.gate.completed('welcome')
            self.assertEqual(self.gate.accept(words, keyword_hit=True), dict(action='wake_ack'))
            self.assertEqual(self.gate.accept(words+'，前方有什么', keyword_hit=True),
                             dict(action='ask', question='前方有什么'))

    def test_relaxed_standby_requires_the_entire_alias(self):
        self.gate.completed('welcome')
        for words in ('小度','小路','小路小度','我说小度小度','不要叫小度小度','小度小度在说话'):
            self.assertIsNone(self.gate.accept(words))
        self.assertEqual(self.gate.accept('小度，小度！'), dict(action='wake_ack'))

    def test_single_homophone_is_a_repeat_only_in_the_window_after_a_wake(self):
        self.gate.completed('welcome')
        self.assertIsNone(self.gate.accept('小路'))
        self.gate.accept('小度小度')
        self.gate.completed('ack')
        self.assertIsNone(self.gate.accept('小路', own_speech=True))
        self.assertEqual(self.gate.accept('小路'), dict(action='wake_ack'))
        self.gate.completed('ack')
        self.now[0] += 11
        self.assertIsNone(self.gate.accept('小路', speech_start=self.now[0]))
        self.gate.completed('answer')
        self.assertIsNone(self.gate.accept('小路'))

    def test_question_can_lead_the_ack_without_reopening_after_pause(self):
        self.gate.completed('welcome')
        self.gate.accept('小鹿', keyword_hit=True, speech_end=19.99)
        self.assertEqual(self.gate.accept('这是什么', speech_start=20.01)['action'], 'ask')
        self.gate.completed('answer')
        self.gate.accept('暂停', own_speech=True)
        self.assertIsNone(self.gate.accept('前方有什么', speech_start=20.02))

    def test_stop_available_during_output(self):
        self.assertEqual(self.gate.accept('结束',own_speech=True),dict(action='end'))
        self.gate.completed('welcome')
        self.assertIsNone(self.gate.accept('不要结束',keyword_hit=False))

    def test_live_wake_fragment_with_keyword_is_ack_not_chat(self):
        self.gate.completed('welcome')
        self.assertEqual(self.gate.accept('享路小',keyword_hit=True),dict(action='wake_ack'))

    def test_repeated_wake_leaves_no_fragment_question(self):
        self.gate.completed('welcome')
        for text in ('小路小路小','小鹿小鹿小鹿'):
            self.assertEqual(self.gate.accept(text,keyword_hit=True),dict(action='wake_ack'))

    def test_unclear_live_fragments_never_become_chat(self):
        for text in ('小','享路小','加度小度','假路','小度小','那个小'):
            self.gate.completed('ack');self.now[0]+=4
            self.assertIsNone(self.gate.accept(text))
            self.assertEqual(self.gate.status(), 'listening')

    def test_unclear_speech_is_quiet_and_the_next_question_is_kept(self):
        self.gate.completed('ack')
        expires = self.gate.until
        self.assertIsNone(self.gate.accept('小'))
        self.now[0] += 1
        self.assertIsNone(self.gate.accept('小'))
        self.assertEqual(self.gate.until, expires)
        self.assertEqual(self.gate.accept('前方有什么'),dict(action='ask',question='前方有什么'))

    def test_non_wake_mentions_and_negations_stay_rejected(self):
        self.gate.completed('welcome')
        for text in ('这条小路怎么走','不要叫小鹿','别结束','小王是谁'):
            self.assertIsNone(self.gate.accept(text,keyword_hit=True))

    def test_real_partial_query_requires_confirmation(self):
        self.gate.completed('welcome')
        decision=self.gate.accept('小路前前方有什',keyword_hit=True)
        self.assertEqual(decision['action'],'confirm_scene')
        self.assertEqual(decision['prompt'],'你是想问前方有什么吗？')
        self.gate.completed('confirm')
        self.assertEqual(self.gate.accept('是的'),dict(action='ask',question='前方有什么'))

    def test_negative_and_expired_confirmation_never_ask_scene(self):
        self.gate.completed('ack')
        self.gate.accept('前方有什');self.gate.completed('confirm')
        self.assertEqual(self.gate.accept('不是'),dict(action='listen'))
        self.assertIsNone(self.gate.pending_question)
        self.assertEqual(self.gate.accept('前方有什么'), dict(action='ask',question='前方有什么'))
        self.gate.completed('ack')
        self.gate.accept('前方有什');self.gate.completed('confirm')
        self.now[0]+=11
        self.assertIsNone(self.gate.accept('是'))

    def test_confirmation_does_not_expand_other_intents_or_negations(self):
        self.gate.completed('ack')
        for text in ('前方有危险吗','不要问前方有什','向前走','前方有什么'):
            self.gate.completed('ack')
            self.assertEqual(self.gate.accept(text),dict(action='ask',question=text))

    def test_new_question_and_stop_clear_pending_confirmation(self):
        self.gate.completed('ack')
        self.gate.accept('前方有什');self.gate.completed('confirm')
        self.assertEqual(self.gate.accept('你叫什么名字')['action'],'ask')
        self.assertIsNone(self.gate.pending_question)
        self.gate.completed('ack')
        self.gate.accept('前方有什');self.gate.completed('confirm')
        self.assertEqual(self.gate.accept('结束',own_speech=True)['action'],'end')
        self.assertIsNone(self.gate.pending_question)


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_keeps_next_utterance_and_never_resends(self):
        calls=[]
        async def sender(message,socket):
            calls.append(message['request_id'])
            if len(calls)==1:raise TimeoutError('实际失效类型')
            return dict(request_id=message['request_id'],status='ok')
        delivery=IntentDelivery(sender)
        first=await delivery.submit(dict(request_id='first'),'private.sock')
        self.assertEqual(first['status'],'unknown')
        self.assertFalse(first['retry_sent'])
        self.assertEqual(delivery.failures,1)
        self.assertEqual((await delivery.submit(dict(request_id='second'),'private.sock'))['status'],'ok')
        self.assertEqual(delivery.failures,0)
        self.assertEqual(calls,['first','second'])

    async def test_socket_errors_are_counted_without_killing_capture(self):
        async def sender(*args):raise ConnectionResetError('失联')
        delivery=IntentDelivery(sender)
        for index in range(3):
            self.assertEqual((await delivery.submit(dict(request_id=str(index)),'sock'))['status'],'unknown')
        self.assertEqual(delivery.failures,3)


class BootTests(unittest.IsolatedAsyncioTestCase):
    async def test_ack_tail_discards_its_own_words_and_keeps_scene_suffix(self):
        with tempfile.TemporaryDirectory() as folder:
            run=types.SimpleNamespace(run_dir=Path(folder),state={},stop_requested=False)
            output=types.SimpleNamespace(active=dict(id='ack',key='wake_ack'))
            voice=VoiceSession(run,output,'clock')
            voice.playback(dict(data=dict(source_event_id='ack', state='started', occurred_mono_ms=1000)))
            voice.playback(dict(data=dict(source_event_id='ack', state='completed', occurred_mono_ms=1650)))
            self.assertEqual(voice.remove_ack_echo('我在',1664,2000,False), ('',False))
            self.assertEqual(voice.remove_ack_echo('我在前方有什',1550,2500,True), ('前方有什',False))
            self.assertEqual(voice.remove_ack_echo('我在学校',1664,2300,False), ('我在学校',False))
            self.assertEqual(voice.remove_ack_echo('我在暂停',1664,2300,True), ('我在暂停',True))
            self.assertEqual(voice.remove_ack_echo('我在',2100,2400,False), ('我在',False))

    async def test_scene_confirmation_during_boot_opens_confirmation_window(self):
        with tempfile.TemporaryDirectory() as folder:
            run=types.SimpleNamespace(run_dir=Path(folder),state={},stop_requested=False)
            class Output:
                def __init__(self):self.texts=[]
                async def cancel(self,reason):pass
                async def maintain(self,text,key,fact):
                    self.texts.append(text)
                    return 'completed'
            output=Output();voice=VoiceSession(run,output,'clock')
            voice.dialogue.completed('welcome')
            voice.pending_confirmation=voice.dialogue.accept('小路前前方有什',keyword_hit=True)
            voice.done_boot=True
            await voice.boot_driver()
            self.assertIn('你是想问前方有什么吗？',output.texts)
            self.assertEqual(voice.dialogue.accept('对'),dict(action='ask',question='前方有什么'))

    async def test_pause_during_preparation_is_confirmed_once(self):
        with tempfile.TemporaryDirectory() as folder:
            run=types.SimpleNamespace(run_dir=Path(folder),state={},stop_requested=False)
            class Output:
                def __init__(self):self.texts=[]
                async def cancel(self,reason):pass
                async def maintain(self,text,key,fact):
                    self.texts.append(text)
                    return 'completed'
            output=Output()
            voice=VoiceSession(run,output,'clock')
            voice.pending_control='pause';voice.paused=True;voice.done_boot=True
            await voice.boot_driver()
            self.assertEqual(output.texts,['已暂停。'])
            self.assertFalse(voice.welcome_completed)
            self.assertEqual(voice.dialogue.status(),'waiting')


if __name__=='__main__':unittest.main()
