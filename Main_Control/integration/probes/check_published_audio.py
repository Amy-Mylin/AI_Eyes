"""用发布缓存WAV及实际TCP核对播报；出口按PCM时长计时，不打开任何声卡。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def run(receiver, guidance, assets, output_script, *, ready=None, lifetime_s=900,
              memory_stop_ack=False):
    sys.path[:0] = [str(receiver / 'src'), str(guidance)]
    from nuo_client import NuoClient, mono_ms

    f = load_module('cached_audio_fixture',
                    receiver / 'tests/integration/test_contract_engine.py')
    output = load_module('published_output', output_script)
    loaded = output.cached_phrases(assets)
    audio, cache_bytes, phrase_sha = loaded[:3]
    asset_manifest = json.loads((assets / 'manifest.json').read_text(encoding='utf8'))
    audio_manifest_sha = (loaded[3] if len(loaded) > 3 else
        hashlib.sha256((assets / 'manifest.json').read_bytes()).hexdigest())
    voice_id = asset_manifest.get('voice_id', asset_manifest.get('model'))
    phrases = json.loads((assets / 'phrases.json').read_text(encoding='utf8'))
    cache_info = {}
    for key, text in phrases.items():
        pcm = audio[text.strip()]
        cache_info[text.strip()] = {
            'key': key, 'duration_ms': len(pcm.pcm) * 1000 / pcm.sample_rate,
            'wav_sha256': hashlib.sha256((assets / (key + '.wav')).read_bytes()).hexdigest()}

    class Handle:
        def __init__(self, pcm, rate):
            self.done = threading.Event()
            self._done = self.done
            self.cancelled = False
            self.end_ns = None
            self.end_lock = threading.Lock()
            self.started = time.monotonic()
            self.duration_s = len(pcm) / rate
            self.total_ms = round(self.duration_s * 1000)
            self.timer = threading.Timer(self.duration_s, self.finish)
            self.timer.start()

        def finish(self, cancelled=False):
            with self.end_lock:
                if self.done.is_set():
                    return
                self.cancelled = cancelled
                self.end_ns = time.monotonic_ns()
                self.done.set()

        def cancel(self):
            self.timer.cancel()
            self.finish(cancelled=True)

        def wait(self, timeout=None):
            self.done.wait(timeout)
            return not self.cancelled

    class Sink(f.FakeSink):
        def __init__(self):
            super().__init__()
            self.rows = []
            self.event_handles = {}

        def play(self, pcm, sample_rate, *, piece_id='', text=''):
            overlap = self.is_playing
            self.playing = Handle(pcm, sample_rate)
            meta = engine._playback_priority or {}
            event_id = meta.get('source_event_id')
            epoch = getattr(getattr(link, 'server', None), 'epoch', None)
            if event_id is not None and epoch is not None:
                self.event_handles[(epoch, event_id)] = self.playing
            details = cache_info.get(text.strip()) or {
                'key': 'piper_fallback',
                'duration_ms': len(pcm) * 1000 / sample_rate,
                'pcm_sha256': hashlib.sha256(pcm.tobytes()).hexdigest()}
            self.rows.append({'text': text, 'piece_id': piece_id,
                              'start_ms': mono_ms(), 'overlap': overlap,
                              **details})
            return self.playing

    class Tts:
        fallback = None

        def synth(self, text):
            if text.strip() in audio:
                return audio[text.strip()]
            if ready is not None:
                from aieyes.speech.tts import PiperTts
                from aieyes.config import TtsConfig
                if self.fallback is None:
                    model = Path('/home/mylin/Desktop/Eyes/control_stack/models/tts/piper-zh_CN-huayan-medium')
                    self.fallback = PiperTts(TtsConfig(), model_dir=model,
                        voice_path=str(model / 'zh_CN-huayan-medium.onnx'))
                return self.fallback.synth(text)
            # 测试前端不会触发唤醒；接收端预热的问候词不属于发布引导缓存。
            if text == '我在':
                return f.FakeTts().synth(text)
            return audio[text.strip()]

        def prewarm(self, texts):
            return None

        def close(self):
            return None

    sink = Sink()
    cfg = f._cfg(f._free_port())
    class TimedEvidence(f.JsonlEvidenceLogger):
        def write(self, record):
            stamp = time.monotonic_ns()
            super().write({**record, 'receiver_mono_ns': stamp,
                           'receiver_mono_ms': stamp // 1_000_000})
    evidence = TimedEvidence(ready.parent / 'engine.jsonl') if ready else None

    class SyntheticMemoryEngine(f.InteractionEngine):
        """只在隔离夹具中确认具体PCM计时句柄已结束，不声称硬件写零。"""
        async def contract_cancel(self, request):
            data = getattr(request, 'data', None) or {}
            event_id = data.get('target_event_id')
            epoch = getattr(getattr(self.contract, 'server', None), 'epoch', None)
            handle = sink.event_handles.get((epoch, event_id))
            result = await super().contract_cancel(request)
            record = self._guidance_records.get(event_id)
            pending = self._guidance_pending or {}
            self._record('contract', 'synthetic_memory_ack_check', 0,
                event_id=event_id, epoch=epoch, mode=str(self.cfg.evidence_mode),
                handle_keys=[list(key) for key in sink.event_handles],
                handle_found=handle is not None,
                handle_done=bool(handle and handle.done.is_set()),
                handle_end_ns=handle.end_ns if handle else None,
                record_epoch=(record or {}).get('epoch'),
                record_state=(record or {}).get('state'),
                queue_cleared=result.get('queue_cleared'),
                pending_id=pending.get('source_event_id'),
                sink_playing=sink.is_playing,
                speech_task_none=self._speech_task is None)
            if (self.cfg.evidence_mode == 'synthetic'
                    and data.get('scope') == 'guidance_event'
                    and handle is not None and handle.done.is_set()
                    and handle.end_ns is not None
                    and record is not None and record.get('epoch') == epoch
                    and record.get('state') != 'active'
                    and result.get('queue_cleared') is True
                    and pending.get('source_event_id') != event_id
                    and not sink.is_playing and self._speech_task is None):
                result = {**result, 'device_stopped': True, 'basis': 'estimated'}
                self._record('contract', 'synthetic_memory_stop_confirmed', 0,
                    event_id=event_id, epoch=epoch,
                    actual_handle_end_ns=handle.end_ns,
                    retained_terminal_state=record.get('state'),
                    stop_kind='synthetic_memory_verified', basis='estimated')
            return result

    if memory_stop_ack and ready is None:
        raise ValueError('内存停止适配只可用于显式私有服务')
    engine_class = SyntheticMemoryEngine if memory_stop_ack else f.InteractionEngine
    engine = engine_class(cfg=cfg, bus=f.EventBus(),
        frontend=f.FakeFrontend(), sink=sink, tts=Tts(), chat=f.FakeChat(), evidence=evidence)
    link = f.ContractLink(cfg, engine=engine, record=engine._record)
    engine.attach_contract(link)
    receipts = []

    async def receive(message):
        receipts.append({**message, 'received_ms': mono_ms()})

    client = NuoClient('127.0.0.1', cfg.contract.port,
        instance_id='published-cache-probe', clock_id=f.CLOCK_ID,
        evidence_mode='synthetic', guidance_refresh=True, on_receipt=receive)
    serial = 0
    issued = {}

    def message(event_id, text, *, priority='navigation', refresh=False):
        nonlocal serial
        serial += 1
        issued.setdefault(event_id, mono_ms())
        payload = {'event_id': event_id, 'sequence': serial, 'priority': priority,
            'issued_mono_ms': issued[event_id], 'valid_until_mono_ms': mono_ms() + 400,
            'state_id': event_id, 'text': text, 'supersedes_event_id': None,
            'interrupt_policy': 'preempt_ordinary' if priority == 'emergency' else 'replace_navigation'}
        if refresh:
            payload['refresh'] = True
        return client._envelope('guidance.event', payload)

    def states(event_id):
        return [item['data']['state'] for item in receipts
                if item.get('type') == 'playback.status'
                and item.get('data', {}).get('source_event_id') == event_id]

    reports = []
    right = phrases['bypass_right']
    left = phrases['bypass_left']
    look = phrases['look_right_body']
    stop = phrases['stop_immediate']
    try:
        sink.start()
        await engine.start()
        await link.start()
        if ready is not None:
            ready.parent.mkdir(parents=True, exist_ok=True)
            stop = ready.with_suffix('.stop')
            if stop.exists():
                raise FileExistsError('此隔离运行目录已有停止标记，请另用新目录')
            info = {'host': '127.0.0.1', 'port': cfg.contract.port,
                'clock_id': f.CLOCK_ID, 'evidence_mode': 'synthetic',
                'pid': os.getpid(), 'sound_device_opened': False,
                'microphone_opened': False, 'sink': 'timed_memory_actual_published_pcm',
                'stop_kind': ('synthetic_memory_verified' if memory_stop_ack else 'no_device_write_witness'),
                'phrases_sha256': phrase_sha,
                'voice_id': voice_id, 'audio_manifest_sha256': audio_manifest_sha,
                'engine_sha256': hashlib.sha256(
                    (receiver / 'src/aieyes/interaction/engine.py').read_bytes()).hexdigest(),
                'engine_events': str(ready.parent / 'engine.jsonl'),
                'stop_file': str(stop), 'lifetime_s': lifetime_s}
            temporary = ready.with_suffix('.tmp')
            temporary.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf8')
            temporary.replace(ready)
            print(json.dumps({'ready': str(ready), **info}, ensure_ascii=False), flush=True)
            until = time.monotonic() + lifetime_s
            while time.monotonic() < until and not stop.exists():
                await asyncio.sleep(.2)
            return {'schema': 'published-cache-silent-receiver.v1', **info,
                    'sink_starts': sink.rows, 'ended_ms': mono_ms()}
        await client.connect()
        for event_id, text, priority in [('right', right, 'navigation'),
                                         ('look', look, 'information')]:
            await client.publish([message(event_id, text, priority=priority)])
            await f._wait_for(lambda: 'started' in states(event_id))
            limit = mono_ms() + 7000
            while 'completed' not in states(event_id) and mono_ms() < limit:
                await asyncio.sleep(.08)
                await client.publish([message(event_id, text, priority=priority, refresh=True)])
            assert states(event_id).count('started') == 1, states(event_id)
            assert states(event_id).count('completed') == 1, states(event_id)
            # 已完成的同事件刷新不应再次起声。
            before = len(sink.rows)
            for _ in range(5):
                await client.publish([message(event_id, text, priority=priority, refresh=True)])
                await asyncio.sleep(.08)
            assert len(sink.rows) == before
            reports.append({'case': event_id, 'states': states(event_id),
                            'cache': cache_info[text.strip()], 'restarted_after_completion': False})

        await client.publish([message('expired', left)])
        await f._wait_for(lambda: 'started' in states('expired'))
        await f._wait_for(lambda: 'cancelled' in states('expired'), timeout_s=2)
        assert 'completed' not in states('expired')
        await f._wait_for(lambda: engine.state is f.InteractionState.LISTENING)
        reports.append({'case': 'source_expired', 'states': states('expired')})

        await client.publish([message('ordinary', right)])
        await f._wait_for(lambda: 'started' in states('ordinary'))
        risk_at = mono_ms()
        await client.publish([message('urgent', stop, priority='emergency')])
        await f._wait_for(lambda: 'cancelled' in states('ordinary') and 'started' in states('urgent'))
        reports.append({'case': 'new_risk_preempt', 'ordinary': states('ordinary'),
                        'urgent': states('urgent'), 'observed_latency_ms': mono_ms() - risk_at})
        assert not any(item['overlap'] for item in sink.rows), sink.rows
        return {'schema': 'published-cache-tcp-probe.v1', 'evidence_mode': 'synthetic',
            'sound_device_opened': False, 'microphone_opened': False,
            'sink': '内存计时出口，按发布PCM样本数计时；不代表耳机实听',
            'receiver_engine_sha256': hashlib.sha256(
                (receiver / 'src/aieyes/interaction/engine.py').read_bytes()).hexdigest(),
            'phrases_sha256': phrase_sha, 'cache_bytes': cache_bytes,
            'cases': reports, 'sink_starts': sink.rows, 'receipts': receipts,
            'all_passed': True}
    finally:
        if ready is not None and ready.exists():
            if json.loads(ready.read_text(encoding='utf8')).get('pid') == os.getpid():
                ready.unlink()
        await client.close()
        await link.stop()
        await engine.stop()
        sink.close()
        if evidence is not None:
            evidence.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--receiver', type=Path, required=True)
    parser.add_argument('--guidance', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--output-script', type=Path, required=True)
    parser.add_argument('--serve-ready', type=Path)
    parser.add_argument('--lifetime-s', type=int, default=900)
    parser.add_argument('--memory-stop-ack', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(run(args.receiver, args.guidance, args.assets, args.output_script,
                            ready=args.serve_ready, lifetime_s=args.lifetime_s,
                            memory_stop_ack=args.memory_stop_ack))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({key: value for key, value in result.items() if key != 'receipts'},
                     ensure_ascii=False))
