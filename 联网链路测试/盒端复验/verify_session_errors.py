"""从盒端网页协议反复启动与结束，检查就绪后的错误能否定位到实际任务。"""
import argparse
import asyncio
import errno
import json
from pathlib import Path
import sys


async def verify(runtime):
    sys.path.insert(0, str(runtime))
    import server
    import conversation
    from aiohttp import ClientSession, web
    from config import PORT, WORK

    class SoftwareMedia:
        capture_mode = 'startup_replay'
        routes = {'Audio/Sink': 'startup-replay'}
        transport = {'physical': False}
        def __init__(self):
            self.closed = False
        async def start(self, vision):
            pass
        async def guard(self):
            if fault == 'guard':
                raise TimeoutError()
        def frame(self):
            if fault == 'monitor':
                raise ValueError('injected invalid first frame')
        async def chunks(self):
            while True:
                if fault == 'listen':
                    raise OSError(errno.EIO, 'injected input error')
                yield bytes(3200)
                await asyncio.sleep(.1)
        def close(self):
            self.closed = True

    async def priority(_):
        if fault == 'priority':
            raise OSError(errno.EADDRINUSE, 'injected busy notification channel')
        await asyncio.Event().wait()

    server.Media = SoftwareMedia
    conversation.listen_emergencies = priority
    app = web.AppRunner(server.app, access_log=None)
    await app.setup()
    site = web.TCPSite(app, '127.0.0.1', 0)
    await site.start()
    headers = {'Host': f'127.0.0.1:{PORT}', 'Origin': f'http://127.0.0.1:{PORT}'}
    result = []
    cases = [('normal',None), ('listen','麦克风收音与转写'), ('monitor','播放器和深度状态检查'),
             ('guard','设备占用和耳机连接检查'), ('priority','紧急播报监听'), ('normal',None), ('check',None)]
    try:
        async with ClientSession() as http:
            for fault, expected in cases:
                # 每轮释放网页所有权后才能再次打开。
                async with asyncio.timeout(3):
                    while server.owner is not None:
                        await asyncio.sleep(.01)
                async with http.ws_connect(f'http://127.0.0.1:{app.addresses[0][1]}/control', headers=headers) as ws:
                    assert (await ws.receive_json())['type'] == 'panel'
                    media = server.owner.media
                    await ws.send_json({'type':'start','vision':True,'device_check':fault=='check'})
                    events = []
                    async with asyncio.timeout(15):
                        while True:
                            e = await ws.receive_json()
                            events.append(e)
                            if e['type'] == 'capabilities' and fault == 'normal':
                                await ws.send_json({'type':'end'})
                            if e['type'] in ('error','stopped'):
                                break
                    assert media.closed and any(e['type']=='ready' for e in events)
                    run_id = next(e['run_id'] for e in events if e['type']=='starting')
                    log = (WORK/'results'/run_id/'events.jsonl').read_text().splitlines()
                    recorded = [json.loads(line) for line in log]
                    assert recorded[-1]['type']=='ended' and recorded[-1]['raw_media_saved'] is False
                    row = dict(case=fault, run_id=run_id, ended=recorded[-1]['reason'])
                    if fault == 'check':
                        summary = next(e for e in events if e['type']=='device_check_complete')
                        assert summary['mic_bytes'] > 0 and row['ended']=='device_check_complete'
                        assert not any(e['type'] in ('partial_text','user_text','cloud_routed','frame_sent','answer') for e in events)
                    elif expected is None:
                        assert row['ended']=='cancelled' and events[-1]['type']=='stopped'
                    else:
                        failed = next(e for e in recorded if e['type']=='session_error')
                        assert row['ended']=='error' and failed['stage']==expected and failed['where']
                        assert expected in events[-1]['text'] and failed['reference'] in events[-1]['text']
                        row.update(stage=failed['stage'], error=failed['error_type'], where=failed['where'][-1])
                    result.append(row)
    finally:
        await app.cleanup()
    return dict(cases=result, physical_devices=False, pass_all=True)


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    args=ap.parse_args()
    result=asyncio.run(verify(args.runtime))
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
    print(json.dumps(result,ensure_ascii=False))
