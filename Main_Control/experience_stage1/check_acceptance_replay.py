"""使用正常AcceptanceRun入口，以文件相机和静音出口检查整轮及软件追问。"""
import asyncio
import json
from pathlib import Path
import time

from acceptance_runtime import AcceptanceRun,BOX


async def main():
    run=AcceptanceRun(replay_dir=BOX/'data')
    task=asyncio.create_task(run.start())
    asked=False
    try:
        async with asyncio.timeout(75):
            while not task.done():
                if (not asked and run.state.get('completed_count',0)>=1 and
                        getattr(run,'namer',None) and run.namer.result):
                    run.commands.put_nowait('query');asked=True
                await asyncio.sleep(.02)
            await task
    finally:
        if not task.done():
            run.stop_requested=True
            await task
    records=[json.loads(x) for x in (run.run_dir/'events.jsonl').read_text().splitlines()]
    completed=[x['message']['data'] for x in records if x.get('kind')=='playback'
               and x['message']['data'].get('state')=='completed']
    requests=[x for x in records if x.get('kind')=='guidance' and not x['message']['data'].get('refresh')]
    result=dict(state=run.state,query_simulated=asked,completed=completed,
                first_requests=requests,run=str(run.run_dir),camera_opened=False,microphone_opened=False,
                physical_audio=False)
    (BOX/'results/acceptance_replay_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))
    if run.state.get('phase')!='ended' or not completed:
        raise RuntimeError('正常入口回放未通过，请查看本轮日志')


if __name__=='__main__':asyncio.run(main())
