"""从同一网页启动路径对照旧版和修复版。声卡为私有测试图，相机只读已存彩深。"""
import argparse
import asyncio
import contextvars
import json
from pathlib import Path
import sys
import time

import check_media


async def run(folder, runtime, inject):
    import os
    assert Path(os.environ['PIPEWIRE_RUNTIME_DIR'])==folder
    sys.path.insert(0,str(runtime))
    import server
    import media
    import conversation
    from config import PORT, WORK
    from rgbd import RgbdCamera
    from aiohttp import ClientSession, web
    sys.path.append(str(WORK.parent/'experience_stage1'))
    from file_camera import FileCamera

    real_command=media.command
    inside_guard=contextvars.ContextVar('inside_private_audio_guard',default=False)
    injected=False
    async def command(*args,**kwargs):
        nonlocal injected
        raw=await real_command(*args,**kwargs)
        if inject and not injected and inside_guard.get() and args[0]=='pw-dump':
            injected=True
            # 实际盒端观察到的顺序是先删除一个对象，再输出完整图。
            return b'[{"id":9999,"info":null}]\n'+raw
        return raw
    media.command=command
    def routes(rows):
        pair={}
        for row in rows:
            props=(row.get('info') or {}).get('props') or {}
            if props.get('node.name') in ('eyes-test-source','eyes-test-sink'):
                pair[props['media.class']]=str(props['object.serial'])
        return pair
    media.headset_nodes=routes
    n=0
    async def transport():
        nonlocal n
        n+=22
        return True,n
    media.voice_transport=transport
    media.RgbdCamera=lambda:RgbdCamera(FileCamera(WORK.parent/'experience_stage1/data'))
    async def reserved(_):await asyncio.Event().wait()
    conversation.listen_emergencies=reserved
    class PrivateMedia(media.Media):
        capture_mode='controlled_graph_replay'
        async def guard(self):
            token=inside_guard.set(True)
            try:await super().guard()
            finally:inside_guard.reset(token)
    server.Media=PrivateMedia
    _,graph=await media.audio_nodes()
    names={(item.get('info') or {}).get('props',{}).get('node.name') for item in graph
           if item.get('type','').endswith(':Node')}
    assert {'eyes-test-source','eyes-test-sink'}<=names<={'eyes-test-source','eyes-test-sink','Dummy-Driver'}
    runner=web.AppRunner(server.app,access_log=None)
    await runner.setup()
    await web.TCPSite(runner,'127.0.0.1',0).start()
    url=f'http://127.0.0.1:{runner.addresses[0][1]}'
    headers={'Host':f'127.0.0.1:{PORT}','Origin':f'http://127.0.0.1:{PORT}'}
    result={'saw_depth':False}
    try:
        async with ClientSession() as http, http.ws_connect(url+'/control',headers=headers) as ws:
            assert (await ws.receive_json())['type']=='panel'
            await ws.send_json(dict(type='start',vision=True,device_check=True))
            async with asyncio.timeout(20):
                while True:
                    e=await ws.receive_json()
                    if e['type']=='ready':result['ready_at']=time.monotonic();result['run_id']=e['run_id']
                    if e['type']=='capabilities' and e.get('depth')=='receiving':
                        result['saw_depth']=True
                    if e['type']=='session_error':
                        result.update(stage=e['stage'],error_type=e['error_type'],where=e['where'])
                    if e['type']=='device_check_complete':
                        result.update(mic_bytes=e['mic_bytes'],depth=e['depth'])
                    if e['type'] in ('stopped','error'):
                        result.update(terminal=e['type'],injected=injected)
                        break
        result['seconds_after_ready']=round(time.monotonic()-result.pop('ready_at'),3)
    finally:
        await runner.cleanup()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--inject-removal',action='store_true')
    parser.add_argument('--expect',choices=('parse-error','stable'))
    args=parser.parse_args()
    async def probe(folder):
        result=await run(folder,args.runtime,args.inject_removal)
        args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf8')
        print(json.dumps(result,ensure_ascii=False))
        if args.expect=='parse-error':
            assert result['terminal']=='error' and result['error_type']=='JSONDecodeError' and result['stage']=='设备占用和耳机连接检查'
        if args.expect=='stable':
            # 旧录像在8秒检查结束之前自然播完，结束时深度应按自身时限失效。
            assert result['terminal']=='stopped' and result['mic_bytes']>0 and result['saw_depth']
    check_media.main(probe,log_name='controlled_graph_case.log')
