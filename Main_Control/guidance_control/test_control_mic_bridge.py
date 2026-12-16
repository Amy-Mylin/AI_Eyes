"""模拟最终ASR短句到主控Unix意图信封；不打开麦克风。"""

import asyncio
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import wave

import serve_control_mic as mic


async def run():
    cfg = mic.load_config(mic.DEFAULT_CONFIG)
    sys.path.insert(0, cfg['receiver_src'])
    import aieyes.clock as clock
    events = []
    original_clock = clock.mono_ms
    clock.mono_ms = lambda: (events.append('final_clock') or 200)
    try:
        FinalAsr = mic.make_final_asr_class()
    finally:
        clock.mono_ms = original_clock
    asr = FinalAsr(model_dir=cfg['asr_model_dir'])
    class Stream:
        def input_finished(self):
            events.append('input_finished')
        def set_option(self, key, value):
            assert (key, value) == ('is_final', '1')
            events.append('is_final')
    class Recognizer:
        ready = True
        def is_ready(self, stream):
            answer = self.ready
            self.ready = False
            return answer
        def decode_stream(self, stream):
            events.append('decode_last')
        def get_result(self, stream):
            events.append('get_result')
            return '暂停'
    asr._stream, asr._recognizer = Stream(), Recognizer()
    asr._t_start_ms, asr._t_end_ms = 10, 50
    final = asr.finalize()
    assert final.text == '暂停' and final.t_final_ms == 200
    assert events == ['input_finished', 'is_final', 'decode_last', 'get_result', 'final_clock']
    frozen = Path('/home/mylin/Desktop/Eyes/control_stack/results/mic_control_candidate_20261115/bluetooth_after_hfp.json')
    if frozen.is_file():
        snapshot = json.loads(frozen.read_text(encoding='utf-8'))
        hfp = {'source_kind': 'bluetooth', 'bluetooth_mac': '41:AA:00:FD:41:18',
               'source_node_name': 'bluez_input.41_AA_00_FD_41_18.0',
               'source_profile': 'headset-head-unit'}
        source = mic.resolve_source(hfp, snapshot)
        assert source['id'] == 114 and source['profile'] == 'headset-head-unit'
        try:
            mic.resolve_source({**hfp, 'bluetooth_mac': '00:11:22:33:44:55'}, snapshot)
        except RuntimeError:
            pass
        else:
            raise AssertionError('错误蓝牙MAC不得接管任何输入')
    positive = {
        '暂停': 'pause_guidance', '暂停引导。': 'pause_guidance',
        '继续': 'resume_guidance', '恢复引导': 'resume_guidance',
        '结束引导': 'end_guidance', '停止引导。': 'end_guidance',
        '重复提示': 'repeat_guidance', '再说一遍': 'repeat_guidance',
    }
    negative = ('不要暂停', '不是让你结束', '继续比较', '暂停是什么意思',
                '结束了吗', '再说一遍那个故事', '今天走一走', '我说的是重复')
    for text, action in positive.items():
        assert mic.classify_final(text) == action
    for text in negative:
        assert mic.classify_final(text) is None
    received = []
    with tempfile.TemporaryDirectory() as folder:
        run1 = mic.create_run_dir(folder, 'mic-first')
        clip, length = mic.save_vad_clip(SimpleNamespace(samples=np.ones(16000, dtype=np.float32) * .1),
                                          1, run1 / 'utterances', 0, 0)
        assert clip['state'] == 'saved' and length == 32000
        (run1 / 'level_summary.jsonl').write_text('first-run-level\n')
        first_bytes = Path(clip['path']).read_bytes()
        run2 = mic.create_run_dir(folder, 'mic-second')
        clip2, _ = mic.save_vad_clip(SimpleNamespace(samples=np.ones(16000, dtype=np.float32) * .2),
                                     1, run2 / 'utterances', 0, 0)
        assert clip2['path'] != clip['path'] and Path(clip['path']).read_bytes() == first_bytes
        assert (run1 / 'level_summary.jsonl').read_text() == 'first-run-level\n'
        try:
            mic.create_run_dir(folder, 'mic-first')
        except FileExistsError:
            pass
        else:
            raise AssertionError('同名run不得覆盖既有证据')
        with wave.open(clip['path'], 'rb') as audio:
            assert audio.getnchannels() == 1 and audio.getframerate() == 16000
            assert audio.getnframes() == 16000
        skipped, _ = mic.save_vad_clip(SimpleNamespace(samples=np.ones(16000, dtype=np.float32)),
                                       2, run1 / 'utterances', 0, mic.MAX_CLIPS)
        assert skipped['state'] == 'capacity_limit'
        socket = str(Path(folder) / 'intent.sock')
        async def handle(reader, writer):
            line = await reader.readline()
            message = json.loads(line)
            received.append(message)
            reply = {'schema_version': 'interaction.v0.1', 'type': 'control.result',
                     'request_id': message['request_id'], 'status': 'ok',
                     'data': {'accepted': True, 'operation_state': 'completed',
                              'actual_mode': 'paused'}}
            writer.write((json.dumps(reply) + '\n').encode())
            await writer.drain()
            writer.close()
            await writer.wait_closed()
        server = await asyncio.start_unix_server(handle, socket)
        try:
            for number, (text, action) in enumerate(positive.items(), start=1):
                message = mic.build_intent(text, session_id='recorded-real-task',
                    clock_id='aieyes-monotonic-boot', instance_id='mic-mock',
                    number=number, now_ms=10000 + number)
                assert message['data']['action'] == action
                assert message['data']['source_kind'] == 'final_asr'
                assert message['data']['asr_stage'] == 'final'
                assert message['producer']['role'] == 'interaction'
                assert message['evidence_mode'] == 'live'
                assert message['session_id'] == 'recorded-real-task'
                response = await mic.send_intent(message, socket)
                assert response['request_id'] == message['request_id']
            assert len(received) == len(positive)
            assert len({m['data']['utterance_id'] for m in received}) == len(positive)
        finally:
            server.close()
            await server.wait_closed()
    return {'status': 'pass', 'mockFinalPositive': len(positive),
            'negativeRejected': len(negative), 'unixMessages': len(received),
            'mockVadClipSaved': True, 'capacityBounded': True,
            'perRunEvidenceIsolated': True,
            'finalTimestampAfterLastBlock': True,
            'microphoneStarted': False, 'liveAudioRecorded': False}


if __name__ == '__main__':
    print(asyncio.run(run()))
