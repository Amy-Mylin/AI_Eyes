"""在独立盒端进程回放现场转写与对应的两次深度结果，输出接计时静音设备。"""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace


async def verify(runtime, prompts, log):
    sys.path.insert(0, str(runtime))
    import server  # 加载正式运行依赖
    from config import MODEL
    from conversation import Conversation, obstruction_reason
    from intent import classify
    from local_speech import Utterance
    from media import Player
    from voice_prompts import load_prompts

    records = [json.loads(line) for line in log.read_text().splitlines()]
    words = [e['text'] for e in records if e['type'] == 'user_text'][:3]
    assert words == ['前方挡住了吗', '前方挡住了吗', '为什么无法确认']
    facts = [{k:v for k,v in e.items() if k not in ('type','mono','turn','id')}
             for e in records if e['type'] == 'obstruction_result'][:2]
    it = iter(facts)
    events = []
    async def note(event):
        events.append(event)
    c = Conversation(SimpleNamespace(obstruction=lambda:next(it)), note, fixture=True)
    c.prompts = load_prompts(prompts, MODEL)
    c.player = Player(None, muted=True)
    try:
        for i, text in enumerate(words, 1):
            c.turn = i
            await c.handle_turn(Utterance(text,b'',time.monotonic(),500))
            async with asyncio.timeout(10):
                while not (receipt := c.player.poll()):
                    await asyncio.sleep(.03)
            assert receipt['bytes'] == receipt['rendered_bytes'] > 0
            c.active_id = c.local_id = None
        routes = [e['route'] for e in events if e['type']=='intent_selected']
        assert routes == ['local_obstruction','local_obstruction','explain_obstruction']
        e = next(e for e in events if e['type']=='obstruction_explanation')
        assert e['source_turn']==2 and e['depth_seq']==facts[1]['depth_seq'] and e['prompt']=='reason_no_near'
        assert not c.query and c.last_unknown is None
        for text in ('为什么天空是蓝色的','现在前面能走吗','再看看','不要解释','“为什么无法确认”是什么意思'):
            assert classify(text,obstruction_context=True).intent != 'explain_obstruction'
        assert classify(words[-1]).intent == 'cloud_chat'
        assert obstruction_reason({'reason':'深度已过期或时间无效',**{'geometry':facts[1]['geometry']}})=='reason_stale'
        assert obstruction_reason({'reason':'相机未开启'})=='reason_no_depth'
        assert obstruction_reason({'valid_fraction':.9,'geometry':{'central_near_pixels':100}})=='reason_unstable'
        return dict(routes=routes, source_turn=e['source_turn'], depth_seq=e['depth_seq'],
                    answer=[x['text'] for x in events if x['type']=='answer'][-1],
                    rendered_bytes=receipt['rendered_bytes'], cloud_calls=0, physical_devices_opened=False)
    finally:
        c.player.clear()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('runtime','prompts','log','report'):
        ap.add_argument('--'+name,required=True,type=Path)
    args=ap.parse_args()
    result=asyncio.run(verify(args.runtime,args.prompts,args.log))
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,ensure_ascii=False))
