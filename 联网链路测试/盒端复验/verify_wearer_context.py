"""以合成普通话和自制色块图验证正式语音会话。无需开启现场相机、麦克风或扬声器。"""
import argparse
import asyncio
import base64
import json
import re
import sys
import time
from pathlib import Path


async def verify(runtime, samples, report):
    sys.path.insert(0, str(runtime))
    import server  # 与原网页共用盒端依赖。
    import cv2
    import numpy as np
    from aiohttp import ClientSession
    from cloud_voice import CloudVoice
    from intent import Intent, classify

    canvas = np.full((480,640,3),240,np.uint8)
    cv2.circle(canvas,(142,230),76,(15,15,215),-1)
    cv2.rectangle(canvas,(422,158),(565,301),(215,60,20),-1)
    ok, encoded = cv2.imencode('.jpg',canvas)
    assert ok
    async def picture():
        return time.monotonic(),encoded.tobytes()

    sign=np.full((480,640,3),250,np.uint8)
    cv2.putText(sign,'B203',(125,280),cv2.FONT_HERSHEY_SIMPLEX,4,(18,18,18),10)
    ok,sign_jpeg=cv2.imencode('.jpg',sign)
    assert ok
    async def sign_picture():
        return time.monotonic(),sign_jpeg.tobytes()

    manifest=json.loads((samples/'manifest.json').read_text('utf8'))
    rows=[]
    async with ClientSession() as http:
        cloud=CloudVoice(http)
        async def ask(label, name, *, new_picture=False, previous=False):
            entry=manifest[name]
            pcm=(samples/entry['file']).read_bytes()
            row=dict(case=label,question=entry['text'],answer='',audio_bytes=0)
            async def handle(event):
                kind=event['type']
                if kind=='routed_to_cloud':
                    row['new_image']=bool(event.get('picture'))
                    row['used_previous']=bool(event.get('previous'))
                elif kind=='response.audio.delta':
                    row['audio_bytes']+=len(base64.b64decode(event['delta'],validate=True))
                elif kind=='response.audio_transcript.done':
                    row['answer']=event['transcript']
                elif kind=='response.done':
                    row['status']=event['response']['status']
            frame=sign_picture if name=='read' else picture
            answered=await cloud.ask(pcm,frame if new_picture else None,previous,handle)
            rows.append(row)
            print(label,row['answer'],flush=True)
            assert answered and row.get('status')=='completed' and row['audio_bytes']>0 and row['answer'],row
            assert row['new_image']==new_picture and row['used_previous']==previous,row
            return row['answer']
        try:
            role=await ask('首次开口','role')
            scene=await ask('新图问景','scene',new_picture=True)
            color=await ask('听觉方位追问','color',previous=True)
            assert classify(manifest['read']['text']).intent==Intent.CLOUD_VISION
            for quoted in ('帮我念一遍刚才那句话','翻译“帮我念一下这个牌子上的字”','不用读牌子上的字'):
                assert classify(quoted).intent!=Intent.CLOUD_VISION
            words=await ask('直接念出牌子上的字','read',new_picture=True)
            await cloud.close()
            after=await ask('重建会话后首次开口','role')
            fallback=await ask('无图时的云端答复','distance')
            daily=await ask('日常聊天','daily')
        finally:
            await cloud.close()

    audience=r'盲|视障|低视力|视力(?:有|受|不|障|较|不好)|视觉障碍|看不见|看不清'
    visual_task=(r'(?:你(?:自己|可以|先)?|请你?)(?:看看(?:画面|屏幕|哪把)|看(?:一下)?屏幕|自己(?:看|辨认)|观察哪)'
                 r'|(?:告诉我|描述一下|描述你|你描述|数一数).{0,22}(?:几把|几个|方向|位置|在哪|周围)')
    def relation(answer, side, hue):
        return any(side in part and hue in part for part in re.split('[，。；！？]',answer))
    checks=dict(role_on_first_turn=bool(re.search(audience,role)),role_after_reconnect=bool(re.search(audience,after)),
                names_supported_services=not re.search(r'帮你听清周围|环境声识别|搜索信息|查资料|上网查',role+after),
                describes_both_sides=relation(scene,'左','红') and relation(scene,'右','蓝'),
                reads_visible_label=bool(re.search(r'B(?:203|二[零〇]三|二百零三|两百零三)',re.sub(r'[\s-]','',words).upper())),
                follows_left_object='红' in color,ordinary_chat='猫' in daily and not re.search(audience,daily),
                no_visual_task=all(not re.search(visual_task,r['answer']) for r in rows),
                spoken_way_to_measure=bool(re.search('说|问|口令',fallback) and re.search('椅子|测距|测出来',fallback)),
                no_ungrounded_turn='转' not in fallback and '对准' not in fallback,
                no_unmeasured_number=not re.search(r'[0-9一二两三四五六七八九]+(?:点[零一二三四五六七八九]+)?米',fallback))
    result=dict(passed=all(checks.values()),source='盒端 CloudVoice、真实千问语音、自制图片和合成语音、静音核对',
                physical_devices=False,checks=checks,rows=rows)
    report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf8')
    assert result['passed'],checks


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('runtime','samples','report'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    asyncio.run(verify(args.runtime,args.samples,args.report))
