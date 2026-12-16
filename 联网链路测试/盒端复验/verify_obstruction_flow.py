"""保存的语音和真实 Z16 深度走联网入口。测试只用静音播放器。"""
import argparse
import asyncio
from collections import deque
import hashlib
import json
from pathlib import Path
import platform
from queue import Queue
import sys
import time
import wave
from zipfile import ZipFile


BOX_WORK = Path('/home/mylin/Desktop/Eyes')
ONLINE = BOX_WORK / 'online_realtime'
ARCHIVE = BOX_WORK / 'spatial_check/results/recovery_ground_20261114/ground/frozen225_z16.zip'
EMPTY = BOX_WORK / 'spatial_check/results/wall_floor_20261113_105907/empty'
SAMPLES = ONLINE / 'tests/obstruction_candidate_20261119/audio'
SCENE = BOX_WORK / 'cloud_image_trial/数据/自制场景.png'
SCENE_HASH = 'ed51d83bac0d4226325c8b0f1924f445ebec120d73f4a6bdb44f7e6fb9a06c1b'


async def verify(runtime, report_path, prompts):
    assert platform.machine() == 'aarch64' and platform.node() == 'ai-eyes'
    sys.path.insert(0, str(runtime))
    import server
    from aiohttp import ClientSession, ClientTimeout, web
    import cv2
    import numpy as np

    from config import PORT
    import conversation
    import cloud_voice
    from conversation import Conversation
    from cloud_voice import CloudVoice
    import media
    from rgbd import RgbdCamera

    if prompts is not None:
        conversation.PROMPT_DIR = prompts

    def decode(data, mode):
        return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), mode)

    def load_pcm(name):
        with wave.open(str(SAMPLES / name), 'rb') as f:
            assert (f.getframerate(), f.getsampwidth(), f.getnchannels()) == (16000, 2, 1)
            return f.readframes(f.getnframes())

    original = SCENE.read_bytes()
    assert hashlib.sha256(original).hexdigest() == SCENE_HASH
    rgb = cv2.cvtColor(cv2.resize(decode(original, cv2.IMREAD_COLOR), (640, 480)), cv2.COLOR_BGR2RGB)
    with ZipFile(ARCHIVE) as z:
        blocked_png = [z.read(f'{seq:06}.png') for seq in range(3155, 3158)]
    empty_manifest = json.loads((EMPTY/'manifest.json').read_text('utf-8'))
    empty_rows = empty_manifest['stages'][0]['frames'][17:20]
    empty_png = [(EMPTY/'00_空地'/row['file']).read_bytes() for row in empty_rows]
    scale = empty_manifest['depth']['scale_m']
    assert .00099 < scale < .00101
    empty_end = empty_rows[-1]['host_monotonic_ns']
    offsets = [row['host_monotonic_ns'] - empty_end for row in empty_rows]
    blocked = [decode(data, cv2.IMREAD_UNCHANGED) for data in blocked_png]
    clear = [decode(data, cv2.IMREAD_UNCHANGED) for data in empty_png]
    voices = {name: load_pcm(name) for name in ('obstruction.wav','passage.wav','5.wav')}
    for name, path in [('history.wav',SCENE.parent/'realtime_inputs/3.wav'),
                       ('current.wav',Path(__file__).resolve().parent/'current.wav')]:
        with wave.open(str(path)) as f:
            assert (f.getframerate(),f.getsampwidth(),f.getnchannels()) == (16000,2,1)
            voices[name] = f.readframes(f.getnframes())
    calls, pending = [], deque()

    class SavedCamera:
        def __init__(self):
            self.frames = Queue(maxsize=1)
            self.scale = scale
            self.error = None
            self.running = False
            self.seq = 0

        def start(self):
            self.running = True

        def close(self):
            self.running = False

    # 只在本进程更换输入和输出。产品接口不提供回放模式。
    media.RgbdCamera = lambda: RgbdCamera(SavedCamera())

    class SavedMedia(media.Media):
        last = None
        capture_mode = 'obstruction_replay'

        def __init__(self):
            super().__init__()
            SavedMedia.last = self
            self.input = b''
            self.scene_mode = None

        async def start(self, vision):
            assert await self.vision(vision)

        async def guard(self):
            return

        def frame(self):
            if self.scene_mode == 'no_picture':
                return None
            if self.scene_mode in ('picture','picture_again'):
                # 云端用例来自自制静态图，单独模拟持续彩色取流，不给保存深度续期。
                return (time.monotonic(), scene_jpegs[self.scene_mode])
            return super().frame()

        async def chunks(self):
            while True:
                part, self.input = self.input[:3200], self.input[3200:]
                yield part.ljust(3200, b'\0')
                await asyncio.sleep(.10)

        def feed(self, label):
            capture = self.rgbd.source
            capture.error = None
            self.scene_mode = label if label in ('no_picture','picture','picture_again') else None
            if self.scene_mode:
                return
            if label == 'missing':
                capture.error = '验证用例：深度源已失效'
                return
            if label == 'clear':
                frames, times = clear, offsets
            else:
                frames, times = blocked, [-133_333_334, -66_666_667, 0]
            now = time.monotonic_ns()
            for a, offset in zip(frames, times):
                capture.seq += 1
                capture.frames.put_nowait(dict(raw=a, rgb=rgb, observed_ns=now+offset,
                                               depth_frame=capture.seq))
                self.frame()

    class SampleConversation(Conversation):
        def __init__(self, source, notify):
            super().__init__(source, notify, fixture=True)

        async def event(self, kind, **data):
            if kind == 'speech_stopped' and pending:
                label = pending.popleft()
                self.media.feed('blocked' if label == 'stale' else label)
                if label == 'stale':
                    # 先形成已有的确认结果，在最终决定播报前让它超过有效期。
                    await asyncio.sleep(.55)
            await super().event(kind, **data)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    scene_jpegs = {name:cv2.imencode('.jpg',img)[1].tobytes()
                   for name,img in [('picture',bgr),('picture_again',cv2.flip(bgr,1))]}
    real_ask = CloudVoice.ask
    real_credentials = cloud_voice.credentials
    real_connect = CloudVoice._connect

    def missing_key():
        raise KeyError('test_missing_key')

    async def no_network(self):
        raise OSError('test_no_network')

    async def count_ask(self, pcm, take_picture, require_context, handle):
        calls.append((len(pcm), take_picture is not None))
        return await real_ask(self, pcm, take_picture, require_context, handle)

    CloudVoice.ask = count_ask
    server.configured = lambda: False
    cloud_voice.credentials = missing_key
    server.Media, server.Conversation = SavedMedia, SampleConversation
    runner = web.AppRunner(server.app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    await site.start()
    base = f'http://127.0.0.1:{runner.addresses[0][1]}'
    headers = {'Host':f'127.0.0.1:{PORT}','Origin':f'http://127.0.0.1:{PORT}'}
    report = dict(
        capture='real_z16_files_and_synthetic_mandarin',
        physical_device_opened=False, audio_output='GStreamer timed fakesink',
        depth_evidence={
            'blocked': {'archive':str(ARCHIVE), 'frames':[3155,3156,3157],
                        'sha256':[hashlib.sha256(b).hexdigest() for b in blocked_png]},
            'clear': {'capture':str(EMPTY), 'frames':[r['file'] for r in empty_rows],
                      'sha256':[hashlib.sha256(b).hexdigest() for b in empty_png]},
        }, cases=[], pass_all=False)

    try:
        async with ClientSession(timeout=ClientTimeout(total=90)) as http:
            async with http.ws_connect(base+'/control', headers=headers) as ws:
                events = []

                async def until(kind, seconds=27):
                    async with asyncio.timeout(seconds):
                        while True:
                            event = await ws.receive_json()
                            events.append(event)
                            if event['type'] == 'error':
                                raise RuntimeError(event['text'])
                            if event['type'] == kind:
                                return event

                assert (await until('panel'))['configured'] is False
                await ws.send_json(dict(type='start', vision=True))
                report['run_id'] = (await until('ready'))['run_id']
                case_inputs = (
                    ('blocked', 'obstruction.wav', 'local_obstruction', 'blocked'),
                    ('clear', 'obstruction.wav', 'local_obstruction', 'clear'),
                    ('stale', 'obstruction.wav', 'local_obstruction', 'unknown'),
                    ('missing', 'obstruction.wav', 'local_obstruction', 'unknown'),
                    ('clear', 'passage.wav', 'local_passage', None),
                    ('missing_key', '5.wav', 'cloud_vision', None),
                    ('network_down', '5.wav', 'cloud_vision', None),
                    ('picture', '5.wav', 'cloud_vision', None),
                    ('history', 'history.wav', 'cloud_vision', None),
                    ('current_missing', 'current.wav', 'cloud_vision', None),
                    ('picture_again', 'current.wav', 'cloud_vision', None),
                )
                for scene, wav, route, status in case_inputs:
                    events.clear()
                    if scene == 'network_down':
                        cloud_voice.credentials = real_credentials
                        CloudVoice._connect = no_network
                    if scene == 'picture':
                        CloudVoice._connect = real_connect
                    feed = {'missing_key':'picture','network_down':'picture','history':'no_picture','current_missing':'no_picture'}
                    pending.append(feed.get(scene,scene))
                    SavedMedia.last.input = voices[wav]
                    receipt = await until('playback_drained')
                    intention = next(e for e in events if e['type'] == 'intent_selected')
                    text = next(e['text'] for e in events if e['type'] == 'user_text')
                    result = next((e for e in events if e['type'] == 'obstruction_result'), None)
                    answer = next(e for e in events if e['type'] == 'answer')
                    done = next(e for e in events if e['type'] == 'response_done')
                    if status in ('blocked','clear'):
                        revoked = next(e for e in events if e['type'] == 'obstruction_revoked')
                        assert revoked['id'] == result['id'] and revoked['status'] == 'unknown'
                        correction = next(e for e in events if e['type'] == 'answer' and e['id'] == receipt['id'])
                        assert correction['text'] == '目前无法确认。'
                    case = dict(scene=scene, input=wav, transcript=text, route=intention['route'],
                                answer=answer['text'], source=answer['source'], depth=result,
                                playback_bytes=receipt['rendered_bytes'], cloud_calls_to_date=len(calls),
                                depth_sample_ns=result.get('observed_ns') if result else None)
                    report['cases'].append(case)
                    if status in ('blocked','clear'):
                        case['after_source_stopped'] = dict(revoked=revoked['id'], drained=correction['text'])
                    print(scene, text, intention['route'], status, answer['source'], flush=True)
                    assert intention['route'] == route and receipt['bytes'] == receipt['rendered_bytes'] > 0, case
                    if status is not None:
                        assert intention['tool'] == 'obstruction' and result['status'] == status, case
                        assert answer['source'] == 'local' and not calls, case
                        if scene == 'stale':
                            assert '过期' in result['reason'], case
                        if scene == 'missing':
                            assert '失效' in result['reason'], case
                    elif route == 'local_passage':
                        assert answer['text'] == '目前无法确认能否通行。' and not calls, case
                    elif scene in ('missing_key','network_down'):
                        assert answer['source'] == 'local' and '连不上千问' in answer['text']
                        assert any(e['type'] == 'cloud_error' for e in events)
                    elif scene == 'history':
                        history = next(e for e in events if e['type']=='frame_reused')
                        assert history['sha256']==report['first_picture'] and answer['source']=='cloud' and len(calls)==4
                        assert not any(e['type']=='frame_sent' for e in events)
                        case['reference_sha256']=history['sha256']
                    elif scene == 'current_missing':
                        assert answer['source']=='local' and '没有取得当前画面' in answer['text'] and len(calls)==4
                    else:
                        vision_tokens = done['usage']['input_tokens_details'].get('video_tokens',0)
                        assert answer['source'] == 'cloud' and vision_tokens > 0 and len(calls) == (3 if scene=='picture' else 5), case
                        case['vision_tokens'] = vision_tokens
                        frame=next(e for e in events if e['type']=='frame_sent')
                        case['current_sha256'],case['age_ms']=frame['sha256'],frame['age_ms']
                        if scene=='picture':
                            report['first_picture']=frame['sha256']
                        else:
                            assert frame['sha256']!=report['first_picture'] and frame['age_ms']<800
                await ws.send_json(dict(type='end'))
                await until('ended')
                await until('stopped')
                assert SavedMedia.last.rgbd is None
                report['pass_all'] = True
    finally:
        await runner.cleanup()
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', 'utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runtime', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--prompts', type=Path)
    args = ap.parse_args()
    asyncio.run(verify(args.runtime, args.report, args.prompts))
