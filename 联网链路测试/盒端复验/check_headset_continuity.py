"""从虚拟耳机的监听端读取实际波形，按已存云端发送时序检查断音与取消。"""
import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

import check_media

ARCHIVE = Path('/home/mylin/Desktop/Eyes/cloud_image_trial/数据/qwen_rt_20261118_194729_b37e0')
LIVE = Path('/home/mylin/Desktop/A_Eyes_Online')
RATE = 24000


def cloud_packets():
    replies = [json.loads(s) for s in (ARCHIVE / 'server_events.jsonl').read_text().splitlines()]
    audio = [r for r in replies if r.get('event', {}).get('type') == 'response.audio.delta']
    first = audio[0]
    return [(r['received_mono'] - first['received_mono'], r['event']['pcm_bytes']) for r in audio
            if r['event']['response_id'] == first['event']['response_id']]


def compare(reference, actual):
    # 用完整波形作互相关，对齐声卡启动延迟。再逐10毫秒核对真正收到的声音。
    ref = np.frombuffer(reference, dtype='<i2').astype(float)
    got = np.frombuffer(actual, dtype='<i2').astype(float)
    if not got.size or np.max(np.abs(got)) < 20:
        raise RuntimeError('监听端没有采到测试音')
    n = 1 << (len(ref) + len(got) - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(got, n) * np.fft.rfft(ref, n).conj(), n)
    lag = int(np.argmax(corr))
    if lag > n // 2:
        lag -= n
    y = np.zeros(len(ref))
    i = max(0, -lag)
    count = min(len(ref)-i, len(got)-max(0,lag))
    if count > 0:
        y[i:i+count] = got[max(0,lag):max(0,lag)+count]
    size = RATE//100
    # 每窗计算能量。测试音持续非零，可直接定位缺失的整段。
    nwin = len(ref)//size
    energy = np.sqrt(np.mean(y[:nwin*size].reshape(-1,size)**2, axis=1))
    active = energy > 250
    holes = np.flatnonzero(np.diff(np.r_[False, ~active, False])).reshape(-1,2)
    longest = max((int(b-a)*10 for a,b in holes), default=0)
    fidelity = np.dot(ref,y) / max(1, np.linalg.norm(ref)*np.linalg.norm(y))
    return dict(reference_ms=round(len(ref)*1000/RATE), captured_ms=round(len(got)*1000/RATE),
                offset_ms=round(lag*1000/RATE,1), active_windows=int(active.sum()), windows=nwin,
                active_percent=round(100*float(active.mean()),2), max_hole_ms=longest,
                waveform_correlation=round(float(fidelity),4))


async def run(args):
    sys.path.insert(0, str(args.runtime))
    from media import Media, Player, command
    graph=json.loads(await command('pw-dump','-N'))
    props=lambda i: (i.get('info') or {}).get('props') or {}
    nodes={props(i).get('node.name'):str(props(i)['object.serial']) for i in graph if i.get('type','').endswith(':Node')}
    if 'eyes-test-sink' not in nodes or any(n not in ('eyes-test-sink','eyes-test-source','Dummy-Driver') for n in nodes):
        raise RuntimeError('要求独立虚拟音频环境')
    target=nodes['eyes-test-sink']
    local_media = None
    microphone = None
    if args.session_start:
        # 私有声卡没有真实蓝牙控制器。模拟计数器直到切换后增长，媒体收发仍走产品代码。
        local_media = Media()
        attempts = []
        count = 100
        async def route(*, reopen=False):
            attempts.append(reopen)
            return {'Audio/Source': nodes['eyes-test-source'], 'Audio/Sink': target}
        async def transport():
            nonlocal count
            if attempts[-1]:
                count += 8
            return True, count
        try:
            with patch('media.resolve_audio', route), patch('media.voice_transport', transport):
                await local_media.start(False)
            assert attempts == [False, True] and local_media.transport['profile_reopened']
            microphone = local_media.chunks()
            assert len(await asyncio.wait_for(anext(microphone),3)) == 3200
            assert local_media.warm_output is None
        except BaseException:
            local_media.close()
            raise
    packet_times=cloud_packets()
    t=np.arange(sum(b for _,b in packet_times)//2)/RATE
    ref=(5500*np.sin(2*np.pi*(220*t+32*t*t)) + 1200*np.sin(2*np.pi*775*t)).astype('<i2').tobytes()
    player=Player(target)
    rec=await asyncio.create_subprocess_exec('pw-record','--target',target,'--rate',str(RATE),'--channels','1','--format','s16',
        '-P','{ stream.capture.sink=true node.dont-fallback=true node.dont-reconnect=true }','-',
        stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.DEVNULL)
    output=asyncio.create_task(rec.stdout.read())
    try:
        await asyncio.sleep(.35)
        start=time.monotonic()
        offset=0
        for when,size in packet_times:
            await asyncio.sleep(max(0,start+when-time.monotonic()))
            player.push('continuity', ref[offset:offset+size])
            offset+=size
        player.finish('continuity')
        async with asyncio.timeout(10):
            while not player.poll():
                await asyncio.sleep(.01)
        await asyncio.sleep(.35)
    finally:
        player.clear()
        if microphone is not None:
            await microphone.aclose()
        if local_media is not None:
            local_media.close()
        if rec.returncode is None:
            rec.terminate()
        await rec.wait()
    stats=compare(ref,await output)
    stats.update(mode='physical media off; captured at private PipeWire output monitor', packets=len(packet_times),
                 min_packet_bytes=min(s for _,s in packet_times), max_packet_bytes=max(s for _,s in packet_times))
    if args.session_start:
        stats['normal_media_start_with_simulated_radio'] = local_media.transport
    path=check_media.WORK/'results'/('continuity_'+args.label+'.json')
    path.write_text(json.dumps(stats,indent=2),encoding='utf8')
    print(json.dumps(stats),flush=True)
    if args.check and (stats['active_percent']<99 or stats['max_hole_ms']>20 or stats['waveform_correlation']<.94):
        raise RuntimeError('耳机监听端的连续性未达此次回归门槛')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--runtime',type=Path,default=LIVE)
    parser.add_argument('--label',required=True)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--session-start', action='store_true')
    args=parser.parse_args()
    assert re.fullmatch(r'[a-z0-9_]+',args.label)
    config=check_media.CONF.replace('core.daemon = true',
        'default.clock.rate = 48000 default.clock.quantum = 256 default.clock.min-quantum = 256 default.clock.max-quantum = 256 core.daemon = true')
    check_media.main(lambda folder:run(args),config,'continuity_'+args.label+'_driver.log')
