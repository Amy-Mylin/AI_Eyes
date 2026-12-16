"""有限播放状态机使用假PipeWire/子进程，绝不调用实际声卡。"""

import json
from pathlib import Path
import queue
import tempfile
import threading
import time
import unittest
import wave

from classroom_audio import ClassroomAudio, VoiceSemantics, bluetooth_sink
from classroom_runner import Session


MAC = '41:AA:00:FD:41:18'


class FakeProcess:
    def __init__(self):
        self.code = None
        self.terminated = 0

    def poll(self):
        return self.code

    def terminate(self):
        self.terminated += 1
        self.code = -15

    def kill(self):
        self.code = -9

    def wait(self, timeout=None):
        return self.code


class AudioTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        assets = root / 'assets'
        assets.mkdir()
        phrases = {key: key for key in ('started', 'narrow', 'blocked', 'unknown',
                    'candidate', 'restored', 'paused', 'resumed', 'ended')}
        (assets/'phrases.json').write_text(json.dumps(phrases), encoding='utf-8')
        for key in phrases:
            with wave.open(str(assets/(key+'.wav')), 'wb') as sound:
                sound.setnchannels(1)
                sound.setsampwidth(2)
                sound.setframerate(8_000)
                sound.writeframes(b'\x00\x00' * 80)
        self.config = root/'audio.json'
        self.config.write_text(json.dumps({'schema': 'classroom-audio.v1',
            'bluetooth_mac': MAC, 'volume': .9, 'assets_dir': str(assets)}), encoding='utf-8')
        self.now = 1_000
        self.events = []
        self.processes = []

    def adapter(self, resolve=None):
        def spawn(argv, **kwargs):
            self.assertEqual(argv[:3], ['pw-play', '--target', '311'])
            self.assertIn('{ node.dont-fallback=true node.dont-reconnect=true }', argv)
            self.assertIn('--volume', argv)
            self.assertEqual(argv[argv.index('--volume')+1], '0.9')
            process = FakeProcess()
            self.processes.append(process)
            return process
        player = ClassroomAudio(session='s', mode='live', config=self.config,
            emit=self.events.append, clock=lambda: self.now,
            resolve=resolve or (lambda mac: '311'), spawn=spawn)
        self.addCleanup(player.close)
        return player

    def await_event(self, state, phrase):
        until = time.monotonic() + 1
        while time.monotonic() < until:
            found = next((e for e in self.events if e['state'] == state and e['phrase'] == phrase), None)
            if found:
                return found
            time.sleep(.005)
        self.fail(f'未收到 {state}:{phrase}')

    def test_unique_a2dp_sink_only(self):
        node = {'type': 'PipeWire:Interface:Node', 'info': {'props': {
            'media.class': 'Audio/Sink', 'api.bluez5.address': MAC,
            'api.bluez5.profile': 'a2dp-sink', 'object.serial': 311}}}
        self.assertEqual(bluetooth_sink(MAC, [node]), '311')
        for changed in ({'api.bluez5.profile': 'headset-head-unit'},
                        {'media.class': 'Audio/Source'}, {'api.bluez5.address': '11:22:33:44:55:66'}):
            wrong = {'info': {'props': {**node['info']['props'], **changed}}}
            with self.assertRaises(ValueError):
                bluetooth_sink(MAC, [wrong])
        with self.assertRaises(ValueError):
            bluetooth_sink(MAC, [node, node])

    def test_same_state_refresh_switch_and_exact_expiry(self):
        audio = self.adapter()
        audio.request('candidate', 1, 1, self.now + 500)
        self.await_event('started', 'candidate')
        audio.request('candidate', 1, 1, self.now + 700)  # 同帧不能续期。
        self.assertEqual(audio.active_key[3], 1_500)
        audio.request('candidate', 1, 2, self.now + 700)
        self.assertEqual(audio.active_key[3], 1_700)
        self.assertEqual(len(self.processes), 1)
        self.now = 1_500  # 已越过首帧原截止，第二原帧仍维持同一实际进程。
        audio.expire(self.now)
        self.assertIsNone(self.processes[0].poll())
        self.assertEqual(len([e for e in self.events if e['state'] == 'started']), 1)
        audio.request('blocked', 1, 3, self.now + 700)
        self.await_event('cancelled', 'candidate')
        self.await_event('started', 'blocked')
        self.assertEqual(len(self.processes), 2)
        self.now = 2_200
        audio.expire(self.now)
        self.await_event('cancelled', 'blocked')
        audio.request('blocked', 1, 4, self.now + 500)
        time.sleep(.03)
        self.assertEqual(len(self.processes), 2)

    def test_narrow_held_expiry_and_new_occlusion_sound(self):
        audio = self.adapter()
        voice = VoiceSemantics(audio, 1)
        origin = 1_000_000_000

        def observe(seq, offset_ns, reason, text):
            observed = origin + offset_ns
            self.now = observed
            voice.observe(state='blocked', text=text, epoch=1, seq=seq,
                          observed_ns=observed, now_ns=observed,
                          deadline_ns=observed + 500_000_000,
                          source_deadline_ns=observed + 500_000_000,
                          gap_evidence={'reason': reason})

        observe(1, 0, 'narrow', '前方可见空隙变窄，先停一下')
        self.assertEqual(self.await_event('started', 'narrow')['sourceSeq'], 1)
        original_deadline = audio.active_key[3]
        observe(2, 100_000_000, 'held', '前方可见空隙出现新遮挡，先停一下')
        observe(3, 200_000_000, 'held', '先停一下，等待重新确认')
        self.assertEqual(audio.active_key[3], original_deadline)
        self.assertEqual(len(self.processes), 1)
        self.now = original_deadline
        voice.tick(self.now)
        audio.expire(self.now)
        self.assertEqual(self.await_event('cancelled', 'narrow')['sourceSeq'], 1)
        self.assertTrue(voice.had_risk)
        observe(4, 600_000_000, 'narrow', '前方可见空隙变窄，先停一下')
        limit = time.monotonic() + 1
        while len([e for e in self.events if e['state'] == 'started' and e['phrase'] == 'narrow']) < 2 and time.monotonic() < limit:
            time.sleep(.005)
        self.assertEqual(len(self.processes), 2)
        observe(5, 650_000_000, 'held', '先停一下，等待重新确认')
        observe(6, 700_000_000, 'occlusion', '前方可见空隙出现新遮挡，先停一下')
        self.assertEqual(self.await_event('started', 'blocked')['sourceSeq'], 6)
        self.assertEqual(len(self.processes), 3)

    def test_pause_once_epoch_and_route_error(self):
        audio = self.adapter()
        audio.request('paused', 1, 1)
        self.await_event('started', 'paused')
        audio.request('paused', 1, 2)
        self.assertEqual(len(self.processes), 1)
        audio.request('resumed', 2, 3)
        self.await_event('cancelled', 'paused')
        self.await_event('started', 'resumed')
        audio.request('blocked', 1, 4)
        time.sleep(.03)
        self.assertEqual(len(self.processes), 2)
        other = self.adapter(resolve=lambda mac: (_ for _ in ()).throw(ValueError('无唯一A2DP')))
        other.request('candidate', 1, 1, 2_000)
        self.await_event('error', 'candidate')
        self.assertEqual(len(self.processes), 2)

    def test_pause_cancels_restore_and_old_epoch_cannot_restart(self):
        audio = self.adapter()
        audio.request('restored', 1, 1, self.now + 500)
        self.await_event('started', 'restored')
        audio.cancel('用户暂停')
        cancelled = self.await_event('cancelled', 'restored')
        self.assertEqual(cancelled['reason'], '用户暂停')
        self.assertEqual(cancelled['sourceSeq'], 1)
        audio.request('restored', 1, 2, self.now + 500)
        time.sleep(.03)
        self.assertEqual(len(self.processes), 1)
        audio.request('resumed', 2, 3)
        self.await_event('started', 'resumed')
        audio.request('restored', 1, 4, self.now + 500)
        time.sleep(.03)
        self.assertEqual(len(self.processes), 2)

    def test_new_candidate_segment_after_one_unknown_frame_can_speak(self):
        audio = self.adapter()
        audio.request('candidate', 1, 1, 1_500)
        self.await_event('started', 'candidate')
        audio.cancel('单帧轮廓丢失', reset_segment=True)
        self.await_event('cancelled', 'candidate')
        audio.request('candidate', 1, 2, 1_600)
        until = time.monotonic() + 1
        while len(self.processes) < 2 and time.monotonic() < until:
            time.sleep(.005)
        self.assertEqual(len(self.processes), 2)
        self.assertEqual(len([e for e in self.events if e['state'] == 'started'
                              and e['phrase'] == 'candidate']), 2)

    def test_worker_kills_hung_playback_at_wav_bound(self):
        audio = self.adapter()
        audio.request('paused', 1, 1)
        self.await_event('started', 'paused')
        self.now = audio.active_timeout_ns
        event = self.await_event('error', 'paused')
        self.assertEqual(event['reason'], '播放超时')
        self.assertEqual(self.processes[0].terminated, 1)

    def test_voice_unknown_latch_two_second_candidate_and_real_risk(self):
        calls = []
        class Sink:
            def request(self, *args):
                calls.append(('request', args[0]))
            def cancel(self, reason, **kwargs):
                calls.append(('cancel', reason))
        voice = VoiceSemantics(Sink(), 1)
        seq = 0
        def observe(state, ms, text=''):
            nonlocal seq
            seq += 1
            observed = 1_000_000_000 + ms * 1_000_000
            voice.observe(state=state, text=text, epoch=1, seq=seq,
                          observed_ns=observed, now_ns=observed,
                          deadline_ns=observed + 500_000_000)
        observe('unknown', 0)
        observe('unknown', 100)
        self.assertFalse(any(v == ('request', 'unknown') for v in calls))
        observe('unknown', 200)
        self.assertIn(('request', 'unknown'), calls)
        for ms in (300, 700, 1100, 1500, 1900, 2299):
            observe('candidate', ms)
        self.assertFalse(any(v == ('request', 'candidate') for v in calls))
        self.assertTrue(voice.unknown_latched)  # 候选跨度1.999秒仍锁存未知。
        observe('candidate', 2300)
        self.assertFalse(voice.unknown_latched)
        self.assertFalse(any(v == ('request', 'candidate') for v in calls))
        observe('blocked', 2400, '前方可见空隙变窄，先停一下')
        self.assertEqual([v for v in calls if v[0] == 'request'][-1], ('request', 'narrow'))
        observe('unknown', 2500)
        self.assertEqual(calls[-1][0], 'cancel')
        for ms in (2600, 3000, 3400, 3800, 4200, 4600):
            observe('candidate', ms)
        self.assertEqual([v for v in calls if v[0] == 'request'][-1], ('request', 'restored'))

    def test_voice_duplicate_and_exact_500ms_gap_cannot_build_candidate_span(self):
        calls = []
        class Sink:
            def request(self, phrase, *args): calls.append(('request', phrase))
            def cancel(self, reason, **kwargs): calls.append(('cancel', reason))
        voice = VoiceSemantics(Sink(), 1)
        def feed(seq, observed, now=None):
            voice.observe(state='candidate', text='候选', epoch=1, seq=seq,
                          observed_ns=observed, now_ns=observed if now is None else now,
                          deadline_ns=observed + 500_000_000)
        feed(1, 1_000_000_000)
        feed(1, 1_000_000_000, 1_100_000_000)
        self.assertEqual(voice.last_seq, 1)
        feed(2, 1_500_000_000)  # 恰好500ms，上一候选已过期。
        self.assertEqual(voice.candidate_start_ns, 1_500_000_000)
        feed(3, 2_000_000_000)
        self.assertEqual(voice.candidate_start_ns, 2_000_000_000)
        self.assertFalse(any(k == 'request' for k, _ in calls))

    def test_confirmed_blocked_immediately_replaces_unknown(self):
        calls = []
        class Sink:
            def request(self, phrase, *args): calls.append(phrase)
            def cancel(self, reason, **kwargs): calls.append('cancel')
        voice = VoiceSemantics(Sink(), 1)
        for seq, state in ((1, 'unknown'), (2, 'unknown'), (3, 'unknown'), (4, 'blocked')):
            t = 1_000_000_000 + seq * 100_000_000
            voice.observe(state=state, text='新增遮挡', epoch=1, seq=seq,
                          observed_ns=t, now_ns=t, deadline_ns=t + 500_000_000)
        self.assertEqual(calls[-2:], ['unknown', 'blocked'])

    def test_unknown_confirmation_requires_consecutive_frames(self):
        calls = []
        class Sink:
            def request(self, phrase, *args): calls.append(phrase)
            def cancel(self, reason, **kwargs): pass
        voice = VoiceSemantics(Sink(), 1)
        for seq, state in enumerate(('unknown', 'unknown', 'candidate',
                                      'unknown', 'unknown'), 1):
            t = 1_000_000_000 + seq * 100_000_000
            voice.observe(state=state, text='', epoch=1, seq=seq,
                          observed_ns=t, now_ns=t, deadline_ns=t + 500_000_000)
        self.assertNotIn('unknown', calls)
        t = 1_600_000_000
        voice.observe(state='unknown', text='', epoch=1, seq=6,
                      observed_ns=t, now_ns=t, deadline_ns=t + 500_000_000)
        self.assertEqual(calls.count('unknown'), 1)

    def test_shorter_aggregated_deadline_allowed_but_longer_rejected(self):
        calls = []
        class Sink:
            def request(self, phrase, epoch, seq, deadline): calls.append(('request', phrase, deadline))
            def cancel(self, reason, **kwargs): calls.append(('cancel', reason))
        voice = VoiceSemantics(Sink(), 1)
        for seq in range(1, 4):
            observed = 1_000_000_000 + seq * 50_000_000
            voice.observe(state='unknown', text='', epoch=1, seq=seq,
                          observed_ns=observed, now_ns=observed,
                          deadline_ns=observed + 300_000_000)
        self.assertEqual(calls[-1], ('request', 'unknown', 1_650_000_000))
        voice.tick(1_450_000_000)
        self.assertEqual(calls[-1][0], 'request')  # 旧正向截止不截断未知音。
        voice.tick(1_650_000_000)
        self.assertEqual(calls[-1][0], 'cancel')
        voice.observe(state='unknown', text='', epoch=1, seq=4,
                      observed_ns=1_500_000_000, now_ns=1_500_000_000,
                      deadline_ns=2_000_000_001)
        self.assertEqual(calls[-1][0], 'cancel')

    def test_recovery_voice_first_request_only_on_fresh_new_ready_vote(self):
        calls = []
        class Sink:
            def request(self, phrase, *args): calls.append(('request', phrase))
            def cancel(self, reason, **kwargs): calls.append(('cancel', reason))
        voice = VoiceSemantics(Sink(), 2)
        trend = {'ready_new_vote': False}
        for seq in (1, 2):
            t = 1_000_000_000 + seq * 100_000_000
            voice.observe(state='candidate', text='', epoch=2, seq=seq,
                          observed_ns=t, now_ns=t,
                          deadline_ns=t + 300_000_000, recovery_trend=trend)
        self.assertFalse(any(item == ('request', 'restored') for item in calls))
        t = 1_300_000_000
        voice.observe(state='candidate', text='', epoch=2, seq=3,
                      observed_ns=t, now_ns=t, deadline_ns=t + 300_000_000,
                      recovery_trend={'ready_new_vote': True})
        self.assertEqual(calls.count(('request', 'restored')), 1)
        voice.observe(state='candidate', text='', epoch=2, seq=4,
                      observed_ns=1_400_000_000, now_ns=1_400_000_000,
                      deadline_ns=1_500_000_000,
                      recovery_trend={'ready_new_vote': False})
        self.assertEqual(calls.count(('request', 'restored')), 1)
        voice.tick(1_600_000_000)
        voice.observe(state='candidate', text='', epoch=2, seq=5,
                      observed_ns=1_650_000_000, now_ns=1_650_000_000,
                      deadline_ns=1_950_000_000,
                      recovery_trend={'ready_new_vote': True})
        self.assertEqual(calls.count(('request', 'restored')), 1)

    def test_unknown_survives_short_proof_deadlines_on_fresh_raw_stream(self):
        calls = []
        class Sink:
            def request(self, phrase, *args): calls.append(('request', phrase))
            def cancel(self, reason, **kwargs): calls.append(('cancel', reason))
        voice = VoiceSemantics(Sink(), 1)
        for seq, observed in enumerate((1_000_000_000, 1_100_000_000,
                                        1_200_000_000), 1):
            voice.observe(state='unknown', text='', epoch=1, seq=seq,
                          observed_ns=observed, now_ns=observed,
                          deadline_ns=observed + 250_000_000,
                          source_deadline_ns=observed + 500_000_000,
                          recovery_trend={'ready_new_vote': False})
        voice.tick(1_450_000_000)  # 第三帧短proof到期，raw仍到1.7秒。
        self.assertTrue(voice.unknown_latched)
        self.assertEqual(sum(k == 'cancel' for k, _ in calls), 1)  # 只含首帧撤旧。
        voice.observe(state='unknown', text='', epoch=1, seq=4,
                      observed_ns=1_500_000_000, now_ns=1_500_000_000,
                      deadline_ns=1_600_000_000,
                      source_deadline_ns=2_000_000_000,
                      recovery_trend={'ready_new_vote': False})
        self.assertTrue(voice.unknown_latched)
        self.assertEqual(sum(k == 'cancel' for k, _ in calls), 1)
        voice.tick(2_000_000_000)  # 真raw恰到期才撤。
        self.assertFalse(voice.unknown_latched)
        self.assertEqual(sum(k == 'cancel' for k, _ in calls), 2)

    def test_slow_route_uses_latest_new_frame_or_expires_without_one(self):
        entered, release = threading.Event(), threading.Event()
        def slow(mac):
            entered.set()
            release.wait(1)
            return '311'
        audio = self.adapter(resolve=slow)
        audio.request('candidate', 1, 1, 1_500)
        self.assertTrue(entered.wait(.5))
        self.now = 1_450
        audio.request('candidate', 1, 2, 1_950)
        self.now = 1_600  # 路由完成时首帧已过期，新原帧尚有效。
        release.set()
        self.await_event('started', 'candidate')
        self.assertEqual(audio.active_key[3], 1_950)
        self.assertEqual(len(self.processes), 1)
        self.now = 1_950  # 不调用主循环 expire，worker 独立撤旧音。
        self.await_event('cancelled', 'candidate')

        entered2, release2 = threading.Event(), threading.Event()
        def slow2(mac):
            entered2.set()
            release2.wait(1)
            return '311'
        other = self.adapter(resolve=slow2)
        self.now = 2_000
        other.request('blocked', 1, 1, 2_500)
        self.assertTrue(entered2.wait(.5))
        self.now = 2_500
        release2.set()
        time.sleep(.05)
        self.assertFalse(any(e['state'] == 'started' and e['phrase'] == 'blocked'
                             for e in self.events))

    def test_pause_and_stop_cancel_before_source_release(self):
        order = []
        class Sink:
            def cancel(self, reason): order.append('cancel')
            def request(self, phrase, *args): order.append('phrase:'+phrase)
        class Display:
            def withdraw(self, reason): order.append('withdraw')
        session = object.__new__(Session)
        session.audio = Sink()
        session.commands = queue.Queue()
        session.record = lambda row: None
        session.close_source = lambda: order.append('release')
        session.status = lambda state, message: order.append('status:'+state)
        session.finish_audio = lambda phrase: None
        session.monitor = type('Monitor', (), {'display': Display()})()
        session.state = 'running'
        session.epoch = 1
        session.seq = 4
        session.commands.put({'action': 'pause'})
        self.assertTrue(session.handle_commands())
        self.assertLess(order.index('cancel'), order.index('release'))
        self.assertEqual(order.count('phrase:paused'), 1)
        self.assertEqual(order.count('status:paused'), 1)
        order.clear()
        session.commands.put({'action': 'stop'})
        self.assertFalse(session.handle_commands())
        self.assertLess(order.index('cancel'), order.index('release'))
        self.assertEqual(order.count('phrase:ended'), 1)
        self.assertEqual(order.count('status:ended'), 1)


if __name__ == '__main__':
    unittest.main()
