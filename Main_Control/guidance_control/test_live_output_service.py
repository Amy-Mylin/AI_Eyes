"""输出服务无设备定向测试；只读PipeWire配置，假流不打开声卡。"""

import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serve_live_output as service
import output_guard


def run():
    cfg = service.load_config(Path(os.environ.get('EYES_OUTPUT_TEST_CONFIG',
                                                 service.DEFAULT_CONFIG)))
    sys.path.insert(0, cfg['receiver_src'])
    checked = service.preflight(cfg)
    assert checked['audioStreamOpened'] is False
    assert checked['microphoneStarted'] is False
    assert checked['contractListening'] is False
    sink = checked['sink']
    assert sink['mac'] == cfg['bluetooth_mac'] and sink['profile'] == cfg.get('sink_profile', 'a2dp-sink')
    selected = service.resolve_sink(cfg['bluetooth_mac'], service.pipewire_dump(),
                                    cfg.get('sink_profile', 'a2dp-sink'))
    assert selected == sink
    try:
        service.resolve_sink('00:11:22:33:44:55', service.pipewire_dump(),
                             cfg.get('sink_profile', 'a2dp-sink'))
    except RuntimeError:
        pass
    else:
        raise AssertionError('错误MAC不能回落到默认输出')
    if cfg.get('sink_profile') == 'headset-head-unit':
        frozen = Path('/home/mylin/Desktop/Eyes/control_stack/results/mic_control_candidate_20261115/bluetooth_after_hfp.json')
        snapshot = json.loads(frozen.read_text(encoding='utf-8'))
        assert service.resolve_sink(cfg['bluetooth_mac'], snapshot, 'headset-head-unit')['id'] == sink['id']
        try:
            service.resolve_sink(cfg['bluetooth_mac'], snapshot, 'a2dp-sink')
        except RuntimeError:
            pass
        else:
            raise AssertionError('HFP输出不能被A2DP配置误接')
    fake = [
        {'id': 31, 'type': 'PipeWire:Interface:Node', 'info': {'props': {
            'media.class': 'Stream/Output/Audio', 'application.process.id': '123'}}},
        {'id': 32, 'type': 'PipeWire:Interface:Link', 'info': {'state': 'active', 'props': {
            'link.output.node': 31, 'link.input.node': sink['id']}}},
    ]
    assert service.check_route(123, sink['id'], fake)['verified'] is True
    fake[1]['info']['props']['link.input.node'] = 999
    assert service.check_route(123, sink['id'], fake)['verified'] is False
    with tempfile.TemporaryDirectory() as folder:
        ready_path = Path(folder) / 'ready.json'
        ready_path.write_text(json.dumps({'instance_id': 'one', 'status': 'listening',
                                          'contractListening': True, 'routeVerified': True}))
        assert service.invalidate_ready(ready_path, 'other', 'wrong link') is False
        assert service.invalidate_ready(ready_path, 'one', 'wrong link') is True
        invalid = json.loads(ready_path.read_text())
        assert invalid['status'] == 'route_lost' and invalid['contractListening'] is False
        assert invalid['routeVerified'] is False
    assert output_guard.should_kill(current_starttime='100', expected_starttime='100',
        command='python serve_live_output.py', status='route_lost', elapsed_s=.3,
        grace_s=.2)
    assert not output_guard.should_kill(current_starttime='101', expected_starttime='100',
        command='python serve_live_output.py', status='route_lost', elapsed_s=.3,
        grace_s=.2)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        child_script = folder / 'serve_live_output.py'
        child_script.write_text('import time\ntime.sleep(5)\n')
        ready = folder / 'ready.json'
        stderr_log = folder / 'stderr.log'
        stderr_log.write_bytes(b'')
        ready.write_text(json.dumps({'instance_id': 'mock', 'status': 'listening'}))
        child = subprocess.Popen([sys.executable, '-B', str(child_script)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            starttime, _ = output_guard.process_identity(child.pid)
            guard = subprocess.Popen([sys.executable, '-B', str(Path(output_guard.__file__)),
                '--pid', str(child.pid), '--starttime', starttime,
                '--ready', str(ready), '--instance', 'mock', '--grace-ms', '200',
                '--stderr-log', str(stderr_log), '--max-stderr-bytes', '100000'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(.1)
            ready.write_text(json.dumps({'instance_id': 'mock', 'status': 'route_lost'}))
            child.wait(timeout=1.5)
            guard.wait(timeout=1.5)
            assert child.returncode == -signal.SIGKILL
            action = json.loads((folder / 'guard_stop.json').read_text())
            assert action['pid'] == child.pid and action['instance_id'] == 'mock'
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
        ready.write_text(json.dumps({'instance_id': 'mock2', 'status': 'listening'}))
        stderr_log.write_bytes(b'')
        child2 = subprocess.Popen([sys.executable, '-B', str(child_script)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            starttime2, _ = output_guard.process_identity(child2.pid)
            guard2 = subprocess.Popen([sys.executable, '-B', str(Path(output_guard.__file__)),
                '--pid', str(child2.pid), '--starttime', starttime2,
                '--ready', str(ready), '--instance', 'mock2', '--grace-ms', '200',
                '--stderr-log', str(stderr_log), '--max-stderr-bytes', '100000'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            stderr_log.write_bytes(b'x' * 100001)
            child2.wait(timeout=1.5)
            guard2.wait(timeout=1.5)
            assert child2.returncode == -signal.SIGKILL
            assert json.loads(ready.read_text())['status'] == 'error'
        finally:
            if child2.poll() is None:
                child2.kill()
                child2.wait()
    zero_probe = Path(cfg['results_dir']) / 'zero_route_probe.json'
    if zero_probe.is_file():
        snapshot = __import__('json').loads(zero_probe.read_text(encoding='utf-8'))
        evidence = [{'id': item['id'], 'type': item['type'],
                     'info': {'state': item['state'], 'props': item['props']}}
                    for item in snapshot['objects']]
        assert service.check_route(snapshot['processId'], snapshot['target']['id'], evidence)['verified'] is True
    cached, _, _ = service.cached_phrases(cfg['assets_dir'])
    tts = service.CachedPiperTts(cfg, cached)
    prompt = '前下方有凸起，请停下。'
    audio = tts.synth(prompt)
    assert audio.pcm.size > 0 and audio.text == prompt
    assert tts.piper.ready is False  # 缓存命中不加载动态模型。
    dynamic = tts.synth('我在')
    assert dynamic.pcm.size > 0 and tts.piper.ready is True
    from aieyes.config import AppConfig
    from aieyes.events import EventBus
    from aieyes.audio.output import AudioSink
    streams = []
    class ManualStream:
        def __init__(self, callback, rate, block):
            self.callback, self.block, self.active = callback, block, False
            self.latency = 0.0
        def start(self):
            self.active = True
        def stop(self):
            self.active = False
        def close(self):
            self.active = False
        def pump(self):
            out = np.ones((self.block, 1), dtype=np.float32)
            self.callback(out, self.block, None, None)
            return out
    def factory(callback, rate, block):
        stream = ManualStream(callback, rate, block)
        streams.append(stream)
        return stream
    mock_sink = AudioSink(stream_factory=factory)
    mock_sink.play(np.ones(16000, dtype=np.float32), piece_id='no-device')
    token = mock_sink.cancel_write_silence()
    assert token is not None and not mock_sink.wait_write_silence(token, 0)
    assert np.all(streams[-1].pump() == 0)
    assert mock_sink.wait_write_silence(token, 0)
    mock_sink.stop()
    loop = asyncio.new_event_loop()
    engine = service.make_output_engine_class()(cfg=AppConfig(), bus=EventBus(loop=loop),
        frontend=service.DisabledFrontend(), sink=AudioSink(stream_factory=lambda *_: None),
        tts=tts, chat=service.DisabledChat())
    caps = engine.contract_capabilities()['capabilities']
    assert caps['guidance_events'] and caps['output_cancel']
    assert caps['guidance_refresh'] and caps['guidance_single_segment']
    assert not caps['voice_wake'] and not caps['voice_loop'] and not caps['control_intent']
    try:
        engine.frontend.start()
    except RuntimeError:
        pass
    else:
        raise AssertionError('禁用前端不能启动假麦克风')
    loop.close()
    return {'status': 'pass', 'route': sink['node_name'], 'cachePhrases': len(cached),
            'cachedSamples': int(audio.pcm.size), 'dynamicSamples': int(dynamic.pcm.size),
            'voiceInput': False, 'audioStreamOpened': False}


if __name__ == '__main__':
    print(run())
