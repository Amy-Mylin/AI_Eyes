"""A_Eyes正常入口、真实模型、文件语音结果和静音输出的整路验证。"""
import asyncio
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

APP=Path('/home/mylin/Desktop/A_Eyes')
BOX=Path('/home/mylin/Desktop/Eyes/experience_stage1')
TESTS=Path('/home/mylin/Desktop/Eyes/foundation_tests')
sys.path.insert(0,str(APP))
from app import Application


def prepare_data():
    folder=TESTS/'long_rgbd'
    if folder.exists():return folder
    folder.mkdir()
    source=BOX/'results/stage1_20261117_150548_6bf9'
    rows=[json.loads(x) for x in (source/'events.jsonl').read_text().splitlines()]
    cal=next(row['value'] for row in rows if row.get('kind')=='calibration')
    (folder/'calibration.json').write_text(json.dumps(cal))
    meta=[dict(kind='source',depthScaleM=cal['depth_scale_m'],depthIntrinsics=cal['depth'],colorIntrinsics=cal['color'])]
    with ZipFile(folder/'depth.zip','x',ZIP_DEFLATED) as depth,ZipFile(folder/'rgb.zip','x',ZIP_DEFLATED) as rgb:
        for row in rows:
            if row.get('kind')!='observation' or not 700<=row['seq']<1900:continue
            seq=row['seq'];original=row['source']
            meta.append(dict(kind='observation',seq=seq,observedNs=original['observed_ns'],
                original=dict(depthFrame=original['depth_frame'],colorFrame=original['color_frame'])))
            depth.write(source/f'{seq:06}.png',f'{seq:06}.png')
            rgb.write(source/f'{seq:06}.jpg',f'{seq:06}.jpg')
    (folder/'events.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in meta))
    return folder


async def main():
    data=prepare_data()
    decode=json.loads((TESTS/'audio_decode_result.json').read_text())
    decoded={row['case']:row for row in decode['cases']}
    run=Application(replay_dir=data)
    task=asyncio.create_task(run.start())
    exchanges=[]

    async def wait(predicate,timeout=35):
        until=time.monotonic()+timeout
        while time.monotonic()<until:
            if task.done():raise RuntimeError('应用提前退出：'+str(run.state))
            if predicate():return
            await asyncio.sleep(.03)
        raise TimeoutError('等待对话状态超时：'+str(run.state))

    async def send(case, *, text=None):
        utterance=decoded[case]['utterances'][0] if text is None else dict(text=text,keyword_hit=False,own_speech=False)
        ready=json.loads((run.run_dir/'voice_ready.json').read_text())
        now=time.monotonic_ns()//1_000_000
        request=dict(request_id=f'file-{len(exchanges)}',session_id=run.session,clock_id=ready['clock_id'],
            deadline_mono_ms=now+1000,data=dict(action='speech_utterance',source_kind='final_asr_file_replay',
                final_transcript=utterance['text'],keyword_hit=utterance['keyword_hit'],own_speech=utterance['own_speech']))
        reader,writer=await asyncio.open_unix_connection(ready['socket'])
        writer.write((json.dumps(request)+'\n').encode());await writer.drain()
        response=json.loads(await reader.readline());writer.close();await writer.wait_closed()
        exchanges.append(dict(input=utterance,response=response))
        return response

    try:
        await wait(lambda:getattr(run,'voice',None) and run.voice.dialogue.status()=='waiting')
        assert not (await send('road'))['data']['accepted']
        assert (await send('short'))['data']['accepted']
        await wait(lambda:run.voice.dialogue.status()=='listening')
        assert (await send('look'))['data']['accepted']
        await wait(lambda:run.voice.dialogue.status()=='listening')
        assert (await send('look',text='你叫什么名字'))['data']['accepted']
        await wait(lambda:run.voice.dialogue.status()=='listening')
        assert (await send('double'))['data']['accepted']
        await wait(lambda:run.voice.dialogue.status()=='listening')
        assert (await send('combined'))['data']['accepted']
        await wait(lambda:run.voice.dialogue.status()=='listening')
        await send('look',text='结束')
        await asyncio.wait_for(task,15)
    finally:
        if not task.done():
            run.stop_requested=True
            await task
    rows=[json.loads(line) for line in (run.run_dir/'events.jsonl').read_text().splitlines()]
    completed={row['message']['data']['source_event_id'] for row in rows if row.get('kind')=='playback'
               and row['message'].get('data',{}).get('state')=='completed'}
    speeches=[row['message']['data']['text'] for row in rows if row.get('kind')=='guidance'
              and not row['message']['data'].get('refresh') and row['message']['data']['event_id'] in completed]
    result=dict(run=str(run.run_dir),app_source=str(APP),phase=run.state['phase'],
        exchanges=exchanges,completed_speeches=speeches,mode='real_KWS_ASR_file_results_real_Qwen_Nuo_PCM_timed_null_sink',
        identity_question_input='text_injection',camera_opened=False,microphone_opened=False,physical_audio=False)
    (TESTS/'path_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))
    assert run.state['phase']=='ended'
    assert speeches.count('你好，欢迎使用智能眼镜。')==1
    assert speeches.count('我在。')==2
    assert any('小鹿' in text for text in speeches)
    assert sum('椅' in text for text in speeches)>=2


if __name__=='__main__':asyncio.run(main())
